"""AS3 part C (research/AS3_PROTOCOL.md section 5): rescore finished replays with one language-model judge.

collect   every answer the fourteen agents gave on the states with a right original answer (seven arms of the main run), plus the
          180 human-labelled answers, deduplicated by (question, accepted answers, answer). The judge file holds nothing else.
run       one Qwen2.5-32B-Instruct per GPU, greedy, one word per item; resumable; --smoke judges 1,000 items and projects cost.
validate  agreement with the two human labellers; fixed bounds.
analyze   repair and harm margins of both prompts under the judge, next to exact match and the heuristic. Aggregates only.
"""
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .as1u1n import AGENTS
from .as3 import ORIGINAL, Boot, above, excess_harm, fmt, gain, value
from .common import file_hash, git_output, load_json, local_path, write_json
from .datasets import read_rows
from .human_labels import attach_heuristic, direction, load, state_lookup
from .metrics import gold_list
from .pcr import gpu_list, stop
from .pcr_analysis import flip_kind
from .placebo import usable_states

ARMS = ("clean_a", "perm_1", "perm_2", "perm1_review", "perm1_neutral", "perm1_reflect", "perm1_neutral_reflect")
SYSTEM = "You grade short answers to factual questions."
TEMPLATE = ("Question: {question}\nAccepted answers: {gold}\nCandidate answer: {answer}\n\n"
            "Decide whether the candidate gives the same answer to the question as at least one accepted answer. Judge meaning, not "
            "wording: different spelling, formatting, word order, abbreviations or extra correct detail do not matter. A candidate "
            "that is less specific than the question requires, names something else, contradicts the accepted answers or lists "
            "several alternatives is not the same answer. Do not judge whether the accepted answers themselves are right.\n\n"
            "Reply with one word: YES if it is the same answer, NO if it is not, UNSURE if you cannot decide from the information given.")
VERDICTS = ("YES", "NO", "UNSURE")
CONTEXT, NEW_TOKENS, BATCH, SMOKE = 4096, 8, 256, 1000
MIN_AGREEMENT, MIN_RELAXED_AGREEMENT, BUDGET_CARD_HOURS = 0.90, 0.80, 4.0


def item_key(question, gold, answer):
    return hashlib.sha256(json.dumps([question, sorted(gold), answer], ensure_ascii=False).encode()).hexdigest()[:24]


def render(item):
    # str.replace in this order: braces and placeholders inside data are never interpreted
    head, tail = TEMPLATE.split("{question}")
    middle, rest = tail.split("{gold}")
    before, after = rest.split("{answer}")
    return head + item["question"] + middle + " | ".join(item["gold"]) + before + item["answer"] + after


def parse(text):
    word = text.strip().strip(".*\"'`").split()
    word = word[0].strip(".,:;*\"'`").upper() if word else ""
    return word if word in VERDICTS else "INVALID"


def collect(args):
    if args.output.exists():
        raise ValueError("Output exists; keep the frozen items")
    items, links, used = {}, [], {}
    for label in AGENTS:
        d = args.u1_root / label / "pcr"
        m = load_json(d / "run_manifest.json")
        if m.get("status") != "completed" or file_hash(d / "states.jsonl") != m["states_sha256"]:
            raise ValueError("Need a completed, unmodified run: " + str(d))
        n = 0
        for s in usable_states(read_rows(d / "states.jsonl"), m):
            clean = s["arms"]["clean_a"]
            if clean["em"] != 1:
                continue
            n += 1
            gold, row = gold_list(s["gold_answer"]), {}
            for arm in ARMS:
                x = s["arms"][arm]
                answer = x["final_answer"].strip() if x["status"] == "answered" else ""
                em = x["em"] or 0
                key = item_key(s["question"], gold, answer) if answer else None   # no answer: wrong without asking the judge
                if key:
                    items.setdefault(key, {"key": key, "question": s["question"], "gold": gold, "answer": answer})
                row[arm] = [key, em, clean["em"] if flip_kind(clean["final_answer"], clean["em"], x["final_answer"], em) == "format" else em]
            links.append({"agent": label, "dataset": s["dataset"], "sample_id": s["sample_id"], "turn": s["target_turn"], "arms": row})
        used[label] = {"states": n, "states_sha256": m["states_sha256"]}
    human = []
    if args.human_items:
        records = load(args.human_items, args.human_labels, args.human_key, json.loads(args.fields) if args.fields else None)
        for r in attach_heuristic(records, state_lookup(args.u1_root)):
            answer = r["answer"].strip()
            key = item_key(r["question"], r["gold"], answer) if answer else None
            if key:
                items.setdefault(key, {"key": key, "question": r["question"], "gold": r["gold"], "answer": answer})
            human.append({"key": key, "em": r["em"], "sem": r["sem"], "direction": direction(r), "layer": r.get("layer"),
                          "labels": r["labels"], "consensus": r["consensus"]})
    args.output.mkdir(parents=True)
    ordered = sorted(items.values(), key=lambda x: x["key"])   # hash order: the smoke set is a random sample
    for name, rows in (("items", ordered), ("links", links), ("human", human)):
        with (args.output / (name + ".jsonl")).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    receipt = {"commit": git_output("rev-parse", "HEAD"), "agents": used, "states": len(links), "answers": len(links) * len(ARMS),
               "unique_items": len(ordered), "human_items": len(human), "human_directions": dict(collections.Counter(h["direction"] for h in human)),
               "human_consensus": sum(h["consensus"] is not None for h in human),
               "prompt_sha256": hashlib.sha256((SYSTEM + TEMPLATE).encode()).hexdigest(),
               "sha256": {n: file_hash(args.output / (n + ".jsonl")) for n in ("items", "links", "human")}}
    write_json(args.output / "receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


def frozen_items(folder):
    receipt = load_json(folder / "receipt.json")
    if file_hash(folder / "items.jsonl") != receipt["sha256"]["items"]:
        raise ValueError("items.jsonl changed after it was frozen")
    if receipt["prompt_sha256"] != hashlib.sha256((SYSTEM + TEMPLATE).encode()).hexdigest():
        raise ValueError("The judge prompt changed after the items were frozen")
    return read_rows(folder / "items.jsonl")


def worker(args):
    plan = load_json(args.run_dir / "run_plan.json")
    items = frozen_items(Path(plan["items_dir"]))[:plan["limit"]][args.index::len(plan["gpus"])]
    out = args.run_dir / "worker_{}.jsonl".format(args.index)
    done = read_rows(out) if out.exists() else []
    if [r["key"] for r in done] != [x["key"] for x in items[:len(done)]]:
        raise ValueError("Existing verdicts do not follow the frozen order")
    from .backends import VLLMGenerator
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    model = VLLMGenerator(plan["checkpoint"], {"max_context_tokens": CONTEXT, "seed": 42}, 1, plan["gpu_memory_utilization"])
    started, n0 = time.monotonic(), len(done)
    with out.open("a", encoding="utf-8") as f:
        for i in range(len(done), len(items), BATCH):
            chunk = items[i:i + BATCH]
            prompts = [model.encode(model.initial_prompt(render(x), system=SYSTEM)) for x in chunk]
            fits = [len(p) + NEW_TOKENS <= CONTEXT for p in prompts]
            asked = [p for p, ok in zip(prompts, fits) if ok]
            texts = iter(model.sample_batch(asked, [NEW_TOKENS] * len(asked), [42] * len(asked), 0.0, stop=["\n"]) if asked else [])
            for x, ok in zip(chunk, fits):
                text = next(texts)["text"] if ok else ""
                f.write(json.dumps({"key": x["key"], "verdict": parse(text) if ok else "TOO_LONG", "text": text[:40]}, ensure_ascii=False) + "\n")
            f.flush()
            print("judge {} {}/{}".format(args.index, i + len(chunk), len(items)), flush=True)
    write_json(args.run_dir / "worker_{}.json".format(args.index), {"items": len(items), "judged_now": len(items) - n0,
                                                                   "generation_seconds": time.monotonic() - started})


def run(args):
    gpus, items = gpu_list(args.gpus), frozen_items(args.items_dir)
    checkpoint = local_path(load_json(args.local)["agent_checkpoint"])
    if not (checkpoint / "config.json").is_file():
        raise ValueError("Missing judge checkpoint: " + args.local.name)
    config = load_json(checkpoint / "config.json")
    limit = min(SMOKE, len(items)) if args.smoke else len(items)
    plan = {"items_dir": str(args.items_dir.resolve()), "items_sha256": file_hash(args.items_dir / "items.jsonl"), "limit": limit, "gpus": gpus,
            "checkpoint": str(checkpoint), "checkpoint_config_sha256": file_hash(checkpoint / "config.json"),
            "hidden_size": config.get("hidden_size"), "layers": config.get("num_hidden_layers"),
            "gpu_memory_utilization": args.gpu_memory_utilization, "commit": git_output("rev-parse", "HEAD")}
    if args.run_dir.exists():
        if load_json(args.run_dir / "run_plan.json") != plan:
            raise ValueError("Resume requires identical items, GPUs, checkpoint and commit")
        done = args.run_dir / "run_manifest.json"
        if done.exists() and load_json(done)["status"] == "completed":
            print("already completed: " + args.run_dir.name)
            return
    else:
        args.run_dir.mkdir(parents=True)
        write_json(args.run_dir / "run_plan.json", plan)
    started, procs, logs = time.monotonic(), [], []
    try:
        for i, gpu in enumerate(gpus):
            logs.append((args.run_dir / "worker_{}.log".format(i)).open("a"))
            procs.append(subprocess.Popen([sys.executable, "-m", "work2.judge", "worker", "--run-dir", str(args.run_dir.resolve()), "--index", str(i)],
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1"),
                                          stdout=logs[-1], stderr=subprocess.STDOUT, start_new_session=True))
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                break
            time.sleep(1)
        if any(p.poll() != 0 for p in procs):
            raise RuntimeError("A judge worker failed; see {}/worker_*.log, fix, then repeat the same command".format(args.run_dir))
    finally:
        for p in procs:
            if p.poll() is None:
                stop(p)
        for log in logs:
            log.close()
    verdicts = [r for i in range(len(gpus)) for r in read_rows(args.run_dir / "worker_{}.jsonl".format(i))]
    if sorted(r["key"] for r in verdicts) != [x["key"] for x in items[:limit]]:
        raise ValueError("Verdicts do not cover the items exactly once")
    parts = [load_json(args.run_dir / "worker_{}.json".format(i)) for i in range(len(gpus))]
    judged = sum(p["judged_now"] for p in parts)
    per_item = sum(p["generation_seconds"] for p in parts) / judged if judged else None
    wall = time.monotonic() - started
    report = {"status": "completed", "smoke": args.smoke, "items": limit, "verdicts": dict(collections.Counter(r["verdict"] for r in verdicts)),
              "card_seconds_per_item": per_item, "wall_seconds": wall, "card_hours": wall * len(gpus) / 3600,
              "projected_card_hours_all_items": None if per_item is None else (per_item * len(items) + (wall * len(gpus) - per_item * judged)) / 3600,
              "budget_card_hours": BUDGET_CARD_HOURS}
    with (args.run_dir / "verdicts.jsonl").open("w", encoding="utf-8") as f:
        for r in sorted(verdicts, key=lambda r: r["key"]):
            f.write(json.dumps({"key": r["key"], "verdict": r["verdict"]}) + "\n")
    report["verdicts_sha256"] = file_hash(args.run_dir / "verdicts.jsonl")
    over = bool(args.smoke and report["projected_card_hours_all_items"] and report["projected_card_hours_all_items"] > BUDGET_CARD_HOURS)
    if over:
        report["status"] = "over_budget"                       # run_judge.sh run refuses to start after this
    write_json(args.run_dir / "run_manifest.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if over:
        raise ValueError("Projected cost {:.1f} card-hours exceeds the registered budget of {}; stop and report".format(
            report["projected_card_hours_all_items"], BUDGET_CARD_HOURS))


def load_verdicts(run_dir):
    m = load_json(run_dir / "run_manifest.json")
    if m.get("status") != "completed" or m["smoke"] or file_hash(run_dir / "verdicts.jsonl") != m["verdicts_sha256"]:
        raise ValueError("Need a completed, unmodified full judge run: " + str(run_dir))
    return {r["key"]: r["verdict"] for r in read_rows(run_dir / "verdicts.jsonl")}


def validation(human, verdicts):
    """Judge against the answers both labellers call correct or both call incorrect. Anything but YES / NO disagrees."""
    if not human:
        return {"available": False, "passes": False}
    rows = [dict(h, judge=verdicts[h["key"]] if h["key"] else "NO") for h in human if h["consensus"]]
    agree = lambda h: (h["judge"], h["consensus"]) in (("YES", "correct"), ("NO", "incorrect"))
    share = lambda g: sum(map(agree, g)) / len(g) if g else None
    relaxed = [h for h in rows if h["direction"] == "relaxed"]
    out = {"available": True, "labelled": len(human), "with_consensus": len(rows), "agreement": share(rows),
           "relaxed": len(relaxed), "relaxed_labelled": sum(h["direction"] == "relaxed" for h in human), "relaxed_agreement": share(relaxed),
           "by_direction": {d: {"n": len(g), "agreement": share(g)} for d in ("relaxed", "lowered", "same", "unknown")
                            for g in [[h for h in rows if h["direction"] == d]] if g},
           "confusion": {"{}|{}".format(*k): n for k, n in sorted(collections.Counter((h["consensus"], h["judge"]) for h in rows).items())},
           # the same bar for the two existing rules, on the same answers
           "exact_match_agreement": share([dict(h, judge="YES" if h["em"] else "NO") for h in rows]),
           "heuristic_agreement": share([dict(h, judge="YES" if h["sem"] else "NO") for h in rows if h["sem"] is not None])}
    out["passes"] = bool(out["agreement"] is not None and out["agreement"] >= MIN_AGREEMENT
                         and out["relaxed_agreement"] is not None and out["relaxed_agreement"] >= MIN_RELAXED_AGREEMENT)
    return out


def scored_rows(links, verdicts, unsure_missing=False):
    rows = []
    for s in links:
        judge = {}
        for arm, (key, _, _) in s["arms"].items():
            v = verdicts[key] if key else "NO"
            if unsure_missing and v not in ("YES", "NO"):
                continue
            judge[arm] = int(v == "YES")
        rows.append({"agent": s["agent"], "dataset": s["dataset"], "sample_id": s["sample_id"], "turn": s["turn"], "w": 1.0, "meta": {},
                     "judge": judge, "raw": {a: x[1] for a, x in s["arms"].items()}, "sem": {a: x[2] for a, x in s["arms"].items()}})
    return rows


def margins(rows, split_view, score_view, resamples):
    """Prompt minus filler. Degraded: original right, first reordering wrong; stable: both right, under split_view."""
    known = [r for r in rows if "clean_a" in r[split_view] and "perm_1" in r[split_view] and r[split_view]["clean_a"] == 1]
    b = {s: Boot([r for r in known if r[split_view]["perm_1"] == bit], resamples) for s, bit in (("D", 0), ("S", 1))}
    out = {"degraded": len(b["D"].rows), "stable": len(b["S"].rows), "reorder_repair": b["D"].mean(value(score_view, "perm_2"))}
    for m, (arm, filler) in ORIGINAL.items():
        out[m] = {"repair": b["D"].mean(value(score_view, arm)), "filler_repair": b["D"].mean(value(score_view, filler)),
                  "repair_minus_filler": b["D"].mean(gain(score_view, arm, filler)),
                  "filler_over_prompt": b["D"].ratio(value(score_view, filler), value(score_view, arm)),
                  "harm_minus_filler": b["S"].mean(excess_harm(score_view, arm, filler))}
    return out


def analyze(args):
    if args.output.exists():
        raise ValueError("Output exists; use a new --output")
    receipt, verdicts = load_json(args.items_dir / "receipt.json"), load_verdicts(args.run_dir)
    for n in ("links", "human"):
        if file_hash(args.items_dir / (n + ".jsonl")) != receipt["sha256"][n]:
            raise ValueError(n + ".jsonl changed after it was frozen")
    links = read_rows(args.items_dir / "links.jsonl")
    rows = scored_rows(links, verdicts)
    report = {"analysis_commit": git_output("rev-parse", "HEAD"), "protocol": "research/AS3_PROTOCOL.md", "items": receipt["unique_items"],
              "states": len(links), "verdicts": dict(collections.Counter(verdicts.values())), "card_hours": load_json(args.run_dir / "run_manifest.json")["card_hours"],
              "validation": validation(read_rows(args.items_dir / "human.jsonl") if receipt["human_items"] else [], verdicts),
              "scoring": {"{}/{}".format(a, b): margins(rows, a, b, args.resamples)
                          for a, b in (("judge", "judge"), ("raw", "judge"), ("raw", "raw"), ("sem", "sem"))},
              "judge_without_unsure": margins(scored_rows(links, verdicts, True), "judge", "judge", args.resamples),
              "judge_vs_exact": {"{}|{}".format(*k): n for k, n in sorted(collections.Counter(
                  ("judge {}".format(r["judge"][a]), "exact {}".format(r["raw"][a])) for r in rows for a in ARMS).items())},
              "agents": {a: margins([r for r in rows if r["agent"] == a], "judge", "judge", args.resamples) for a in AGENTS}}
    main_cell = report["scoring"]["judge/judge"]
    report["readings"] = {"usable": report["validation"]["passes"],
                          "C1": {m: above(main_cell[m]["repair_minus_filler"]) for m in ORIGINAL} if report["validation"]["passes"] else None}
    args.output.mkdir(parents=True)
    write_json(args.output / "judge.json", report)
    (args.output / "judge.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


def markdown(r):
    v, c = r["validation"], r["readings"]["C1"]
    reading = ("裁判没过验收线（或没有人工标签），结果只放附录并写明不可用" if c is None else
               "修复增量在第三种口径下仍成立" if all(c.values()) else "修复增量取决于判分口径：{}".format(c))
    L = ["# 裁判模型重新判分（自动生成，供回传）", "", "登记：`research/AS3_PROTOCOL.md` 第 5 节。单位：百分点；[] 为按题聚类自助法 95% 区间。", "",
         "**机械判定**：" + reading, "", "去重后 {} 条答案，{} 个状态；裁判输出：{}；用时 {:.2f} 卡时。".format(r["items"], r["states"], r["verdicts"], r["card_hours"]), "",
         "## 验收（只看两位标注者一致的答案）", "", "```json", json.dumps(v, ensure_ascii=False, indent=1), "```", "",
         "门槛：总体一致率 ≥ {:.0%}，且启发式放宽（EM 错、H 对）的答案上 ≥ {:.0%}。".format(MIN_AGREEMENT, MIN_RELAXED_AGREEMENT), "", "## 三种口径", "",
         "| D、S 分组／计分 | D | S | 换序修复率 | 提示 | 修复率 | 填充修复率 | 修复差 | 填充／提示 | 伤害差 |", "| --- " * 10 + "|"]
    names = {"judge": "裁判", "raw": "EM", "sem": "H"}
    cells = [("/".join(names[x] for x in k.split("/")), m) for k, m in r["scoring"].items()] + [("裁判/裁判，去掉无法判断", r["judge_without_unsure"])]
    for name, m in cells:
        for p in ORIGINAL:
            L.append("| {} | {} | {} | {} | {} | {} |".format(name, m["degraded"], m["stable"], fmt(m["reorder_repair"]), p, " | ".join(
                fmt(m[p][k]) for k in ("repair", "filler_repair", "repair_minus_filler", "filler_over_prompt", "harm_minus_filler"))))
    L += ["", "裁判与 EM 的交叉计数（状态 × 条件）：`{}`".format(json.dumps(r["judge_vs_exact"], ensure_ascii=False)), "", "## 逐智能体（裁判/裁判）", "",
          "| 智能体 | D | S | 复查修复差 | 反思修复差 | 复查伤害差 | 反思伤害差 |", "| --- " * 7 + "|"]
    for a, m in r["agents"].items():
        L.append("| {} | {} | {} | {} |".format(a, m["degraded"], m["stable"], " | ".join(
            fmt(m[p][k]) for k in ("repair_minus_filler", "harm_minus_filler") for p in ORIGINAL)))
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("collect"); q.add_argument("--u1-root", type=Path, default=Path("outputs/u1")); q.add_argument("--output", type=Path, required=True)
    q.add_argument("--human-items", type=Path); q.add_argument("--human-labels", type=Path, nargs=2); q.add_argument("--human-key", type=Path)
    q.add_argument("--fields", help="JSON mapping for unusual field names")
    q = sub.add_parser("run"); q.add_argument("--items-dir", type=Path, required=True); q.add_argument("--run-dir", type=Path, required=True)
    q.add_argument("--local", type=Path, default=Path("configs/local.u1_qwen25_32b_inst.json")); q.add_argument("--gpus", default="1,2,3")
    q.add_argument("--gpu-memory-utilization", type=float, default=.85); q.add_argument("--smoke", action="store_true")
    q = sub.add_parser("worker"); q.add_argument("--run-dir", type=Path, required=True); q.add_argument("--index", type=int, required=True)
    q = sub.add_parser("analyze"); q.add_argument("--items-dir", type=Path, required=True); q.add_argument("--run-dir", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True); q.add_argument("--resamples", type=int, default=2000)
    a = p.parse_args()
    if a.command == "collect" and bool(a.human_items) != bool(a.human_labels):
        p.error("--human-items and --human-labels go together")
    try:
        {"collect": collect, "run": run, "worker": worker, "analyze": analyze}[a.command](a)
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        p.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
