"""Checks before (and right after the smoke run of) an AS3 run. CPU only: loads a tokenizer, never a model.

ready  model files, main-run receipts, state counts against configs/as3_expected.json, token-by-token reconstruction of every
       source prefix, token match of every inserted text, live retrieval against the documents stored in the sources, the
       retriever's GPU shards, package versions and free GPU memory. Everything is checked before the verdict, so one report
       lists every problem. Exit code 1 means: do not start.
repro  after a smoke or full run: share of continuations identical to the main run, per reproduction arm.
"""
import argparse
import functools
import importlib.metadata
import importlib.util
import json
import os
import subprocess
from pathlib import Path

from .as3 import REPRO_ARMS
from .as2 import REPRO_MIN, reproduced
from .backends import TokenizerMixin
from .common import ROOT, file_hash, git_output, load_json, local_path, write_json
from .pcr import rank_key, source_rows
from .placebo import ARM_GROUPS, CONTROL_ARMS, SAMPLED_ARMS, arm_spec
from .replay import validate_prefix, visible_signature

EXPECTED = ROOT / "configs" / "as3_expected.json"
SHARDS = 4


class TokenizerOnly(TokenizerMixin):
    """The agent's tokenizer behind the generator interface used by validate_prefix; encoding is cached."""

    def __init__(self, checkpoint):
        from transformers import AutoTokenizer
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        self._encode = functools.lru_cache(maxsize=100000)(lambda text: tuple(self.tokenizer.encode(text, add_special_tokens=False)))

    def encode(self, text):
        return list(self._encode(text))


def check_receipts(d, problems):
    """The main run and its sources are the finished, unmodified ones."""
    m = load_json(d / "pcr" / "run_manifest.json")
    if m.get("status") != "completed":
        problems.append("主实验运行状态不是 completed：{}".format(m.get("status")))
    if file_hash(d / "pcr" / "states.jsonl") != m.get("states_sha256"):
        problems.append("主实验 states.jsonl 的哈希与运行清单不符")
    h1_plan = d / "pcr_plan" / "plan.json"
    if h1_plan.is_file():
        if load_json(h1_plan)["sources_sha256"] != file_hash(d / "sources" / "sources.jsonl"):
            problems.append("源轨迹 sources.jsonl 的哈希与主实验计划不符")
    else:
        problems.append("缺主实验计划 pcr_plan/plan.json，无法核对源轨迹")


def check_plan(label, kind, plan, problems, expected=None):
    e = expected or load_json(EXPECTED)
    want, got = e["agents"][label], plan["selected_from"]
    have = {"degraded": got["available"]["degraded"], "stable": got["available"]["stable"], "states": sum(got["available"].values())}
    for k in ("states", "degraded", "stable"):
        if have[k] != want[k]:
            problems.append("主实验状态数 {} 应为 {}，实为 {}".format(k, want[k], have[k]))
    chosen = {"degraded": have["degraded"], "stable": min(e["stable_sample"], have["stable"]), "clean_wrong": e["wrong_sample"]}
    if got["selected"] != chosen:
        problems.append("抽样结果应为 {}，实为 {}".format(chosen, got["selected"]))
    if plan["protocol"]["arm_group"] != kind:
        problems.append("计划里的臂组是 {}，不是 {}".format(plan["protocol"]["arm_group"], kind))
    return have


def check_tokens(plan, sources, tok, arms, problems):
    """Rebuild every source prefix token by token and every inserted text, with this tokenizer."""
    agent, retrieval = plan["protocol"]["agent"], plan["protocol"]["retrieval"]
    bad, texts, longest, leaks = [], 0, 0, {}
    for s in plan["states"]:
        src, turn = sources[s["sample_id"]], s["target_turn"]
        try:
            prefix = validate_prefix(src, turn, agent, retrieval, tok)
            for arm in arms:
                _, _, instruction, _, meta = arm_spec(arm, prefix, src, turn, tok.encode, None)
                texts += 1
                if "matched_tokens" in meta and len(tok.encode(instruction)) != meta["matched_tokens"]:
                    raise ValueError("{} 的插入文字与提示不等长".format(arm))
                if meta.get("leaks_answer"):
                    leaks[arm] = leaks.get(arm, 0) + 1
                longest = max(longest, len(prefix["prefix_token_ids"]) + len(tok.encode(prefix["observation_text"])) + len(tok.encode(instruction)))
        except ValueError as exc:
            bad.append("{} 第 {} 轮：{}".format(s["sample_id"], turn, exc))
    if bad:
        problems.append("{} 个状态的前缀或插入文字不能逐 token 复现；前三个：{}".format(len(bad), bad[:3]))
    return {"states": len(plan["states"]), "failed": len(bad), "texts_checked": texts, "longest_input": longest,
            "context_limit": agent["max_context_tokens"], "filler_contains_answer": leaks}


def check_retrieval(plan, sources, retriever, problems, count=40):
    """Ask the live service for queries the sources already asked; the visible documents must be the stored ones."""
    top, visible = plan["protocol"]["retrieval"]["candidate_top_k"], plan["protocol"]["retrieval"]["visible_top_k"]
    asked = {}
    for s in sorted(plan["states"], key=lambda s: rank_key("as3-check", "{}|{}".format(s["sample_id"], s["target_turn"]))):
        p = sources[s["sample_id"]]["prefixes"][s["target_turn"] - 1]
        asked.setdefault(p["search_query"], p["visible_documents"])
        if len(asked) == count:
            break
    drift = 0
    try:
        for q, docs in asked.items():
            drift += visible_signature(retriever.search(q, top)[:visible]) != visible_signature(docs)
    except (OSError, ValueError) as exc:
        problems.append("检索服务不可用：{}".format(exc))
        return {"queries": len(asked), "error": str(exc)}
    if drift:
        problems.append("检索结果与源轨迹不一致：{} / {} 个查询。检索服务不是当时的四卡部署，先恢复再跑".format(drift, len(asked)))
    return {"queries": len(asked), "drift": drift}


def deployment():
    spec = importlib.util.spec_from_file_location("report_retrieval_deployment", ROOT / "scripts" / "report_retrieval_deployment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.find_retrievers()


def check_deployment(found, gpu_count, problems, notes):
    if not found:
        notes.append("本机没有找到检索进程（可能在别的容器里）；请人工确认它是四卡 --faiss_gpu 部署")
    for r in found:
        shards = r["visible_count"] if r["visible_count"] is not None else gpu_count
        if not r["faiss_gpu_flag"] or shards != SHARDS:
            problems.append("检索进程 {}：--faiss_gpu={}，可见显卡 {}；应为 True 和 {}".format(r["pid"], r["faiss_gpu_flag"], shards, SHARDS))
    return [{k: r[k] for k in ("faiss_gpu_flag", "visible_count")} for r in found]


def gpu_memory():
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return {a: (int(b), int(c)) for a, b, c in ([x.strip() for x in line.split(",")] for line in text.strip().splitlines())}


def check_gpus(memory, gpus, fraction, problems, notes):
    if memory is None:
        notes.append("没有 nvidia-smi，未核对显存")
        return
    for g in gpus:
        if g not in memory:
            problems.append("没有 GPU {}".format(g))
        elif memory[g][0] < fraction * memory[g][1]:
            problems.append("GPU {} 空闲 {} MiB，不够 vLLM 要的 {:.0f} MiB（{} × 总量）；有别的进程占用".format(g, memory[g][0], fraction * memory[g][1], fraction))


def check_packages(d, problems):
    """vLLM, transformers and torch must be the versions of the main run, or greedy replays need not match."""
    out = {}
    path = d / "pcr" / "workers" / "worker_0" / "run_manifest.json"
    old = load_json(path).get("packages", {}) if path.is_file() else {}
    for name in ("torch", "transformers", "vllm"):
        try:
            now = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            now = None
        out[name] = {"main_run": old.get(name), "now": now}
        if old.get(name) and now != old[name]:
            problems.append("{} 版本 {} 与主实验的 {} 不同".format(name, now, old[name]))
    return out


def ready(args):
    d, problems, notes = args.u1_root / args.label, [], []
    local = load_json(args.local)
    checkpoint = local_path(local["agent_checkpoint"])
    report = {"label": args.label, "kind": args.kind, "commit": git_output("rev-parse", "HEAD"),
              "dirty_files": git_output("status", "--porcelain", "--untracked-files=no").splitlines()}
    touched = [x for x in report["dirty_files"] if x[3:].startswith(("work2/", "configs/as3", "scripts/run_as3"))]
    if touched:
        problems.append("本实验用到的文件有未提交的改动：{}".format(touched[:5]))
    elif report["dirty_files"]:
        notes.append("仓库里有与本实验无关的未提交改动 {} 个".format(len(report["dirty_files"])))
    check_receipts(d, problems)
    plan = load_json(d / (args.kind + "_plan") / "plan.json")
    if plan["sources_sha256"] != file_hash(d / "sources" / "sources.jsonl"):
        problems.append("源轨迹在冻结计划之后变过")
    report["counts"] = check_plan(args.label, args.kind, plan, problems)
    report["packages"] = check_packages(d, problems)
    sources = {r["sample_id"]: r for r in source_rows(d / "sources" / "sources.jsonl")}
    if not (checkpoint / "config.json").is_file():
        problems.append("模型目录里没有 config.json：检查 {}".format(args.local.name))
    else:
        arms = [a for a in ARM_GROUPS[args.kind] if a not in CONTROL_ARMS + SAMPLED_ARMS]
        if args.kind == "as3s":                                # sampled arms insert the main run's texts
            arms += ["perm_2", "perm1_review", "perm1_neutral", "perm1_reflect", "perm1_neutral_reflect"]
        report["tokens"] = check_tokens(plan, sources, TokenizerOnly(checkpoint), arms, problems)
    if not args.no_service:
        from .retrieval import SearchR1Retriever
        report["retrieval"] = check_retrieval(plan, sources, SearchR1Retriever(local["retrieval_url"], 120), problems, args.queries)
        memory = gpu_memory()
        report["deployment"] = check_deployment(deployment(), len(memory) if memory else None, problems, notes)
        check_gpus(memory, args.gpus.split(","), args.gpu_memory_utilization, problems, notes)
    else:
        notes.append("按参数跳过了检索服务和显存检查")
    report.update(problems=problems, notes=notes, ok=not problems)
    return report


def repro(args):
    arms = REPRO_ARMS[args.kind]
    run_dir = args.u1_root / args.label / (args.kind + ("_smoke" if args.smoke else ""))
    if args.smoke:                                             # a smoke run holds few states: compare those it has
        states = sum(1 for line in (run_dir / "states.jsonl").open(encoding="utf-8") if line.strip())
    else:
        states = load_json(run_dir / "run_manifest.json")["recorded_states"]
    share = reproduced(args.u1_root / args.label / "pcr", run_dir, arms)
    # One state may differ in a smoke run (the finished runs reproduced at 99.4% or better); a full run must reach 99%.
    bound = (states - 1.5) / states if args.smoke else REPRO_MIN
    low = {a: v for a, v in share.items() if v is None or v < bound}
    return {"label": args.label, "kind": args.kind, "smoke": args.smoke, "states": states, "identical_share": share, "bound": bound,
            "problems": ["复现率低于门槛：{}".format(low)] if low else [], "notes": [], "ok": not low}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("ready", "repro"))
    p.add_argument("--label", required=True); p.add_argument("--kind", choices=("as3", "as3s"), required=True)
    p.add_argument("--u1-root", type=Path, default=Path("outputs/u1")); p.add_argument("--local", type=Path)
    p.add_argument("--gpus", default="0,1,2,3"); p.add_argument("--gpu-memory-utilization", type=float, default=.75)
    p.add_argument("--queries", type=int, default=40); p.add_argument("--no-service", action="store_true")
    p.add_argument("--smoke", action="store_true"); p.add_argument("--output", type=Path)
    a = p.parse_args()
    try:
        report = ready(a) if a.command == "ready" else repro(a)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        report = {"label": a.label, "kind": a.kind, "ok": False, "problems": ["{}: {}".format(type(exc).__name__, exc)], "notes": []}
    if a.output:
        write_json(a.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("[{}] {}".format(a.label, "通过" if report["ok"] else "不通过，不要启动。问题：\n- " + "\n- ".join(report["problems"])))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
