"""独立的稳定组协议填充 (A) 与第三顺序 (B)。默认不调用检索或推理。"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re

from . import as2, as3_check, pcr, placebo, supplement_observations as observations
from .common import ROOT, digest, file_hash, git_output, load_json, local_path, write_json
from .datasets import read_rows
from .metrics import answer_scores
from .replay import (AuditedRetriever, continuation_signature, PROMPT_VARIANT_OF,
                     token_hash, validate_prefix, visible_signature)
from .selective import sha

VERSION = "paired_protocol_v2"
LABELS = load_json(as3_check.EXPECTED)["agents"]
SMOKE = ("v03_3b_ppo", "zs_llama32_3b", "stepsearch_7b", "research_7b")
METHODS = ("review", "reflect")
CONTROLS = placebo.CONTROL_ARMS
H1_REPEAT = ("perm_1", "perm1_review", "perm1_reflect")
REUSE = {"as2": "perm1_fill_protocol", "as3": "perm1_rfill_protocol"}
HASHES = {
    "all": "a53bab15c915cca8e61a7b6da956869e89cdb0779b1207f442b4678788d01663",
    "A": "e34f27854f74695dbc90f2e0c849419c48bc422776bfbf3fcf84cc582d7d6a69",
    "old": "89c29abdd20e6a091cc9a07158c646377626fe43642d1c86371e4f6eee277d02",
    "extension": "abeada50c7cd128081d6f8a06299fc09059d3f5a8df1bdf4006fb887bbc962fa",
    "repeat": "2fe3b6f1953aef6050227091c74a65351f69956f40d4cee617814470b9f92c09",
    "smoke_A": "b44044d84f487891c2cc2e0c916ca8f789fdb5ebde3b9fb401724523c2611dab",
    "B": "d38cf432d717638a43423d3fc4fa777723956d06124b98859b14d908f731abc2",
    "smoke_B": "edd7443d2310ecb67be91500bf72215cfbeb8ad0ab6d9b60548d2245319e3cd7",
    "orders_B": "d16ded62d7ba448e3cf626b41bfb8bbe8f97c1de93f0f137868e576be8caed4d",
}
H1_RECEIPT = "bdc3f9e114c5586af145937d94e8e56a6beff28a8190b2f9ae1f5480b325c153"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def variant(label):
    if label.startswith("research_"):
        return "research"
    if label.startswith("zs_"):
        return "official"
    return "stepsearch" if label == "stepsearch_7b" else "bounded"


def key(label, row):
    return label, row["dataset"], row["sample_id"], row["target_turn"]


def rank(k):
    return pcr.rank_key(20261022, f"{k[2]}|{k[3]}")


def fingerprint(keys, orders=False):
    h = hashlib.sha256()
    for a, d, q, t in sorted(keys):
        line = f"{a}\t{d}\t{q}\t{t}"
        if orders:
            for order in placebo.permutations_for(q, t, 5 if variant(a) == "research" else 3)[:2]:
                line += "\t" + ",".join(map(str, order))
        h.update((line + "\n").encode())
    return h.hexdigest()


def add(panel, k, y0, em, sem):
    require(k not in panel and k[0] in LABELS and type(k[3]) is int and k[3] in (1, 2),
            f"重复或无效状态 {k}")
    require(all(x in (0, 1) for x in (y0, em, sem)), "缺分组分数")
    panel[k] = ("S" if em else "D", "S" if sem else "D") if y0 else ("W", "W")


def select(panel):
    groups = defaultdict(set)
    groups["all"].update(panel)
    for label, expected in LABELS.items():
        keys = [k for k in panel if k[0] == label]
        stable = sorted((k for k in keys if panel[k][0] == "S"), key=rank)
        degraded = [k for k in keys if panel[k][0] == "D"]
        require(len(keys) == expected["states"] and len(stable) == expected["stable"]
                and len(degraded) == expected["degraded"] and all(panel[k][1] == "S" for k in stable),
                f"{label} 原分组不符")
        groups["A"].update(stable)
        groups["old"].update(stable[:100])
        groups["extension"].update(stable[100:])
        groups["repeat"].update(stable[100:200])
        groups["B"].update(degraded + stable[:100])
        if label in SMOKE:
            for dataset in pcr.DATASET_ORDER:
                for mode, pool in (("A", stable[100:]), ("B", sorted(degraded + stable[:100], key=rank))):
                    first = [k for k in pool if k[1] == dataset][:2]
                    require(len(first) == 2, "冒烟分层不全")
                    groups["smoke_" + mode].update(first)
    groups["orders_B"] = groups["B"]
    for g, expected in HASHES.items():
        require(fingerprint(groups[g], g == "orders_B") == expected, f"{g} 键集或排列不符")
    require(Counter(panel[k][1] for k in groups["B"]) == {"D": 1396, "S": 1638}, "H 分组不符")
    require(sha([[*k, *panel[k]] for k in sorted(panel)]) ==
            "97254ced47a04c9acae31888dadf43c0f7b1afe541ac04dc799749cca3c33c93", "原分组键有变")
    return groups


def check_scores(path):
    """导出的计分表只可预检选择与预算，不能授权复用。"""
    for style in {variant(a) for a in LABELS}:
        main = pcr.load_protocol(ROOT / "configs" / f"pcr_u1_{style}.json")
        for kind in REUSE:
            other = pcr.load_protocol(ROOT / "configs" / f"{kind}_{style}.json")
            require(other["arm_group"] == kind and main["arm_group"] == "h1" and
                    all(main[k] == other[k] for k in ("seed", "target_turns", "retrieval", "agent")),
                    "历史配置分歧")
    panel = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(line for line in stream if not line.startswith("#")):
            require(all(re.fullmatch("[01]{6}", r[v]) for v in ("raw", "sem")), "缺六臂")
            add(panel, (r["agent"], r["dataset"], r["sample_id"], int(r["turn"])),
                int(r["y0"]), int(r["raw"][0]), int(r["sem"][0]))
    groups = select(panel)
    return {g: {"states": len(keys), "sha256": fingerprint(keys, g == "orders_B")}
            for g, keys in groups.items()}


def pairs(mode):
    base = "perm1_" if mode == "A" else "perm2_"
    return ((base+"review", base+"fill_protocol"), (base+"reflect", base+"rfill_protocol"))


def schedule(mode, reused, repeat=False, smoke=False):
    """只重做缺项。抽查的旧提示另记，不替换原值。"""
    if mode == "A":
        require(set(reused) <= set(REUSE.values()), "A 的来源不合法")
        missing = tuple(f for _, f in pairs(mode) if smoke or f not in reused)
        check = H1_REPEAT if repeat or smoke else ()
        return list(CONTROLS + check + missing) if missing or check else []
    require(mode == "B" and set(reused) <= {"perm_2"}, "B 的来源不合法")
    empty = () if not smoke and "perm_2" in reused else ("perm_2",)
    return list(CONTROLS + empty + tuple(a for pair in pairs(mode) for a in pair))


def inputs(src, turn, mode, protocol, tok):
    """以 H1 原始 token、文档和模板为准。分开编码观测与插入文本。"""
    agent, retrieval = protocol["agent"], protocol["retrieval"]
    prefix = validate_prefix(src, turn, agent, retrieval, tok)
    style = PROMPT_VARIANT_OF[src["prompt_version"]]
    require(agent.get("prompt_variant", "bounded") == style, "源模板不匹配")
    visible = prefix["visible_documents"]
    p1, p2 = placebo.permutations_for(src["sample_id"], turn, len(visible))[:2]
    orders = [list(range(len(visible))), p1, p2]
    specs, rendered, tokens = {}, {}, {}
    for arm in CONTROLS + ("perm_1", "perm_2") + tuple(a for pair in pairs(mode) for a in pair):
        docs, fmt, text, extra, meta = placebo.arm_spec(arm, prefix, src, turn, tok.encode, None)
        order = orders[0] if arm in CONTROLS else (
            p2 if arm == "perm_2" or arm.startswith("perm2_") else p1)
        require(extra == 0 and fmt == "canonical" and docs == [visible[i] for i in order]
                and meta.get("order", []) == ([] if arm in CONTROLS else order), f"{arm} 排列或预算错误")
        require(text == meta.get("instruction", "") and "inside_text" not in meta,
                f"{arm} 插入文本或位置不符")
        if arm in CONTROLS + ("perm_1", "perm_2"):
            require(not text, "基线必须无插入")
        else:
            require(meta["base_observation"] == ("perm_1" if mode == "A" else "perm_2"),
                    f"{arm} 错误观测来源")
        obs = placebo.render(docs, fmt, style)
        rendered[arm] = obs.encode("utf-8")
        tokens[arm] = prefix["prefix_token_ids"] + tok.encode(obs)
        ids = tokens[arm] + (tok.encode(text) if text else [])
        specs[arm] = dict(metadata=meta, observation_sha256=digest(obs.encode()),
                          post_observation_input_tokens=len(ids), input_sha256=token_hash(ids),
                          document_ids=[d["document_id"] for d in docs], visible_sha256=visible_signature(docs))
    identity = observations.classify(prefix, orders, style, [rendered[a] for a in observations.BASES],
                                     [tokens[a] for a in observations.BASES], tok.encode)
    require(rendered["clean_b"] == rendered["clean_a"] == prefix["observation_text"].encode("utf-8")
            and tokens["clean_b"] == tokens["clean_a"], "原样控制输入不一致")
    name = "perm_1" if mode == "A" else "perm_2"
    base = specs[name]
    for prompt, filler in pairs(mode):
        expected = specs[prompt]["metadata"]["instruction_tokens"]
        for arm in (prompt, filler):
            item = specs[arm]
            meta = item["metadata"]
            text = meta["instruction"]
            require(text.endswith(placebo.PROTOCOL_SENTENCE + "\n\n")
                    and len(tok.encode(text)) == meta["instruction_tokens"] == meta["matched_tokens"] == expected
                    and item["observation_sha256"] == base["observation_sha256"]
                    and rendered[arm] == rendered[name] and tokens[arm] == tokens[name]
                    and item["post_observation_input_tokens"] == base["post_observation_input_tokens"] + expected,
                    f"{arm} 位置、协议句或 token 长度不符")
        fm = specs[filler]["metadata"]
        require(fm["leaks_answer"] == placebo.contains_answer({"contents": fm["instruction"]}, src["gold_answer"]),
                "别名标记不符")
    return dict(prefix_sha256=prefix["prefix_token_sha256"], source_sha256=sha(src),
                candidates_sha256=sha(prefix["candidate_documents"]), specs=specs, identity=identity,
                control=continuation_signature(dict(src, target_turn=turn)))


def verify_arm(arm, result, state):
    spec = state["input"]["specs"][arm]
    original = state["input"]["specs"]["clean_a"]["observation_sha256"]
    require(result and result["arm"] == arm and "sampling" not in result
            and result["observation_changed"] is (spec["observation_sha256"] != original)
            and all(result[k] == spec[k] for k in ("input_sha256", "visible_sha256") if k in result)
            and all(result[k] == spec[k] for k in ("metadata", "observation_sha256", "post_observation_input_tokens")),
            f"{arm} 臂、顺序、插入或观测不符")
    require(re.fullmatch("[0-9a-f]{64}", result["continuation_sha256"]) and
            result["status"] in ("answered", "context_limit", "generation_limit",
                                 "malformed_action", "search_budget_exhausted"), f"{arm} 终局无效")
    scores = (answer_scores(result["final_answer"], state["gold_answer"]) if result["status"] == "answered"
              else {"em": 0, "f1": 0.0})
    require(all(result[k] == v for k, v in scores.items()), f"{arm} 计分不符")
    require(result["search_calls"] == state["target_turn"] + result["search_calls_after_target"]
            and 0 <= result["search_calls_after_target"] <= state["remaining_searches"]
            and result["generated_tokens_after_target"] >= 0 and result["model_input_tokens"] >= 0,
            f"{arm} 用量不符")


def verify_state(row, state, arms):
    require(len(arms) == len(set(arms)), "重复臂")
    require(all(row[k] == state[k] for k in ("sample_id", "dataset", "target_turn", "gold_answer",
                                           "source_em", "source_final_answer", "target_query")), "状态或源不符")
    require(set(row["arms"]) == set(arms), "缺臂或额外臂")
    for arm in arms:
        verify_arm(arm, row["arms"][arm], state)
    if not arms:
        require(row["controls_exact"] is True and not row.get("control_mismatch"), "复用行控制无效")
    else:
        bad = {a for a in CONTROLS if row["arms"][a]["continuation_sha256"] != state["input"]["control"]}
        require(row["controls_exact"] is (not bad) and set(row.get("control_mismatch", {}).get("arms", {})) == bad,
                "原样控制回执不符")


def reference(row, state, arms):
    # 验收完整旧运行中的所需臂，其他历史臂不进入新计分。
    selected = {a: row["arms"][a] for a in CONTROLS + arms}
    verify_state(dict(row, arms=selected), state, selected)
    require(row["controls_exact"], "历史控制不一致")
    return selected


def make_state(label, src, turn, mode, protocol, tok, h1, group, old, repeat, smoke, overlap=False):
    state = dict(agent=label, sample_id=src["sample_id"], dataset=src["dataset"], target_turn=turn,
                 gold_answer=src["gold_answer"], source_em=src["em"], source_final_answer=src["final_answer"],
                 target_query=src["prefixes"][turn-1]["search_query"],
                 remaining_searches=protocol["agent"]["max_search_turns"]-turn,
                 input=inputs(src, turn, mode, protocol, tok), group=list(group), repeat=repeat, smoke=smoke,
                 overlap=overlap)
    require(group[0] == "S" or (mode == "B" and group[0] == "D"), "状态不属目标组")
    # A 也核历史第三序，仅用于无追加输入诊断，不新增生成、复用或重复抽查。
    main = reference(h1, state, H1_REPEAT + ("perm_2",) if mode == "A" else ("perm_1", "perm_2"))
    state["h1_same_input"] = observations.differences(state["input"]["identity"], main)
    if mode == "A":
        del main["perm_2"]
    require(main["clean_a"]["em"] == src["em"] == 1 and
            ("S" if main["perm_1"]["em"] else "D") == group[0], "H1 原组改变")
    origins = {a: "h1" for a in main}
    if mode == "A":
        for kind, row in old.items():
            fill = REUSE[kind]
            prompt = dict((f, t) for t, f in pairs(mode))[fill]
            checked = reference(row, state, ("perm_1", prompt, fill))
            require(all(checked[a]["continuation_sha256"] == main[a]["continuation_sha256"]
                        for a in ("perm_1", prompt)), "旧填充配套提示未复现")
            main[fill], origins[fill] = checked[fill], kind
        reused = set(main) & set(REUSE.values())
    else:
        if "perm_2" in old:
            require(old["perm_2"] == h1, "无文本来源不是本状态 H1")
        reused = set(old)
    new = schedule(mode, reused, repeat)
    targets = {a: origins[a] if a in reused else "new" for a in schedule(mode, ())[2:]}
    state.update(reference=main, origin=origins, targets=targets, reuse=sorted(reused),
                 new=new, trial=schedule(mode, (), smoke=True) if smoke else [])
    return state


def unique(rows, label):
    indexed = {key(label, r): r for r in rows}
    require(len(indexed) == len(rows), "旧记录重复键")
    return indexed


def current_assets(local):
    assets = {k: pcr.asset_identity(local_path(local[k]), k in ("agent_checkpoint", "retriever_model"))
              for k in ("agent_checkpoint", "retriever_model", "corpus_file", "index_file")}
    require(all(x.get("exists", True) and x.get("weight_files", True) for x in assets.values()),
            "模型、检索器、语料或索引缺失")
    return assets


def history(d, kind, protocol, local_sha, assets, h1_hash):
    """只接受有原始计划、来源、完整工人及合并回执的历史结果。"""
    folder = d / kind
    run = load_json(folder / "run_plan.json")
    path = d / (kind+"_plan") / "plan.json"
    plan = load_json(path)
    manifest = load_json(folder / "run_manifest.json")
    require(manifest["status"] == "completed" and manifest["retrieval_drift"] == 0
            and not run["smoke"] and run["backend"] == "vllm" and run["assets"] == assets
            and run["local_file_sha256"] == local_sha and run["plan_sha256"] == file_hash(path)
            and plan["sources_sha256"] == file_hash(d / "sources/sources.jsonl")
            and plan["protocol_sha256"] == sha(plan["protocol"]), f"{folder} 旧计划或环境不符")
    require(plan["protocol"]["arm_group"] == ("h1" if kind == "pcr" else kind)
            and all(plan["protocol"][k] == protocol[k] for k in ("agent", "retrieval", "target_turns", "seed"))
            and "sampling" not in plan["protocol"], "旧解码配置不一致")
    if kind != "pcr":
        require(plan["selected_from"]["h1_states_sha256"] == h1_hash, "旧选择不来自同一 H1")
    else:
        require(manifest["states_sha256"] == h1_hash, "H1 摘要有变")
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "vllm")}
    require(bool(run["gpus"]), "缺历史工作进程")
    for i in range(len(run["gpus"])):
        worker = load_json(folder / "workers" / f"worker_{i}" / "run_manifest.json")
        require(worker["status"] == "completed" and worker["packages"] == packages
                and not worker["retrieval_drift_this_session"], f"{folder} 工作进程或软件版本不符")
    path = folder / "states.jsonl"
    require(file_hash(path) == manifest["states_sha256"], "历史结果摘要不符")
    rows = read_rows(path)
    indexed = unique(rows, d.name)
    require(len(rows) == manifest["recorded_states"] == len(plan["states"])
            and set(indexed) == {key(d.name, r) for r in plan["states"]}, "历史计划覆盖不符")
    receipt = dict(commit=run["repository_commit"], run_sha256=sha(run), states_sha256=manifest["states_sha256"],
                   plan_sha256=run["plan_sha256"], packages=packages)
    return unique(placebo.usable_states(rows, manifest), d.name), receipt


def historical_panel(root):
    hashes, panel = {}, {}
    for label in LABELS:
        folder = root / label / "pcr"
        hashes[label] = load_json(folder / "run_manifest.json")["states_sha256"]
        for r in as2.run_rows(folder):
            add(panel, (label, r["dataset"], r["sample_id"], r["turn"]),
                r["y0"], r["raw"]["perm_1"], r["sem"]["perm_1"])
    lines = "".join(f"{a}\t{hashes[a]}\n" for a in sorted(hashes))
    require(digest(lines.encode()) == H1_RECEIPT, "14 份 H1 收集回执不符")
    return hashes, panel


def freeze_agent(args, label, panel, groups, h1_hash):
    d = args.root / label
    problems = []
    as3_check.check_receipts(d, problems)
    require(not problems, str(problems))
    local_pathname = args.configs / f"local.u1_{label}.json"
    local = load_json(local_pathname)
    local_sha = file_hash(local_pathname)
    assets = current_assets(local)
    protocol = pcr.load_protocol(ROOT / "configs" / f"pcr_u1_{variant(label)}.json")
    mode = args.mode
    require(set(args.reuse) <= (set(REUSE) if mode == "A" else {"perm_2"}), "复用来源与实验不符")
    runs, receipts = {}, {}
    for kind in ["pcr"] + [k for k in args.reuse if k in REUSE]:
        runs[kind], receipts[kind] = history(d, kind, protocol, local_sha, assets, h1_hash)
    src_path = d / "sources/sources.jsonl"
    sources = {s["sample_id"]: s for s in pcr.source_rows(src_path)}
    tok = as3_check.TokenizerOnly(local_path(local["agent_checkpoint"]))
    states = []
    for k in sorted(groups[mode]):
        agent, dataset, q, turn = k
        if agent != label:
            continue
        src = sources[q]
        require(src["dataset"] == dataset, "数据集不符")
        old = {}
        for kind in args.reuse:
            if kind == "perm_2":
                old[kind] = runs["pcr"][k]
            elif k in groups["old"] and k in runs[kind]:
                old[kind] = runs[kind][k]
        states.append(make_state(label, src, turn, mode, protocol, tok, runs["pcr"][k], panel[k],
                                 old, k in groups["repeat"], k in groups["smoke_"+mode], k in groups["old"]))
    gpus = ["1", "2", "3"] if "32b" in label else ["0", "1", "2", "3"]
    return dict(version=VERSION, label=label, mode=mode, protocol=protocol, receipts=receipts,
                sources_path=str(src_path.resolve()), sources_sha256=file_hash(src_path),
                local_file=str(local_pathname.resolve()), local_file_sha256=local_sha, assets=assets,
                gpus=gpus, memory=0.85 if "32b" in label else 0.75, states=states)


def prepare(args, *, diagnose=False):
    """首次冻结或只读重建全部计划。诊断不发布文件，也不进入 worker。"""
    if diagnose:
        original = load_json(args.out / "run_plan.json")
        require(original["version"] == VERSION and original["commit"] == git_output("rev-parse", "HEAD")
                and original["code"] == code_hash() and original["mode"] == args.mode
                and original["reuse"] == args.reuse, "只读诊断须使用同一版本、模式和复用策略")
    else:
        require(not args.out.exists() and args.root.resolve() not in args.out.resolve().parents,
                "必须使用历史目录之外的新目录")
    require(len(args.reuse) == len(set(args.reuse)), "重复复用来源")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    hashes, panel = historical_panel(args.root)
    groups = select(panel)
    index = dict(version=VERSION, mode=args.mode, commit=git_output("rev-parse", "HEAD"),
                 code=code_hash(), plans={}, reuse=args.reuse)
    diagnostics = []
    for label in LABELS:
        plan = freeze_agent(args, label, panel, groups, hashes[label])
        folder = args.out / label
        if diagnose:
            require(sha(load_json(folder / "plan.json")) == sha(plan), f"{label} 计划重建不符")
        else:
            folder.mkdir(parents=True)
            write_json(folder / "plan.json", plan)
        diagnostics.extend(observations.frozen_row(s) for s in plan["states"])
        index["plans"][label] = file_hash(folder / "plan.json")
        print(label, "状态", len(plan["states"]), "正式新增", dict(Counter(
            a for s in plan["states"] for a in s["new"])), "复用", dict(Counter(
                a for s in plan["states"] for a in s["reuse"])))
    index["observations"] = observations.report(diagnostics)
    if diagnose:
        require(index == original, "总计划或观测诊断与重建结果不符")
        print(json.dumps(index["observations"], ensure_ascii=False, indent=2))
        print("只读重建通过", sha(index))
        return
    write_json(args.out / "run_plan.json", index)
    print("冻结完成", sha(index))


def code_hash():
    return sha({str(p.relative_to(ROOT)): file_hash(p) for p in
                [*(ROOT / "work2").glob("*.py"), as3_check.EXPECTED, ROOT / "scripts/report_retrieval_deployment.py"]})


def load_plan(out, label, stage):
    index = load_json(out / "run_plan.json")
    path = out / label / "plan.json"
    require(index["version"] == VERSION and set(index["plans"]) == set(LABELS)
            and index["plans"][label] == file_hash(path) and index["code"] == code_hash()
            and index["commit"] == git_output("rev-parse", "HEAD"), "计划、程序或提交改变")
    plan = load_json(path)
    require(plan["version"] == VERSION and plan["mode"] == index["mode"]
            and plan["label"] == label and stage in ("smoke", "full"),
            "批次或智能体不符")
    require(observations.counts([observations.frozen_row(s) for s in plan["states"]]) ==
            index["observations"]["strata"]["agent/"+label], "标签观测诊断与计划不符")
    if stage == "full":
        gate = load_json(out / "smoke.json")
        require(gate["plan"] == sha(index) and gate["status"] == "completed"
                and gate["stage"] == "smoke" and set(gate["agents"]) == set(SMOKE), "缺同版冒烟验收")
    else:
        require(label in SMOKE, "非冒烟智能体")
    plan["states"] = [s for s in plan["states"] if stage == "full" or s["smoke"]]
    plan["question_ids"] = list(dict.fromkeys(s["sample_id"] for s in plan["states"]))
    plan["run_id"] = sha([sha(index), label, stage])
    plan["stage"] = stage
    return plan


def assigned(plan, worker):
    require(0 <= worker < len(plan["gpus"]), "未知分片")
    return pcr.worker_states(plan, plan, worker)


def required(state, stage):
    return state["trial" if stage == "smoke" else "new"]


def verify_record(record, state, plan, worker):
    require(record["version"] == VERSION and record["run_id"] == plan["run_id"]
            and record["worker"] == worker and record["state_sha256"] == sha(state), "断点异构或状态顺序不符")
    require(record["identity"] == state["input"]["identity"], "断点显示或输入分类有变")
    verify_state(record["row"], state, required(state, plan["stage"]))
    for arm, result in record["row"]["arms"].items():
        require("input_sha256" in result and "visible_sha256" in result, f"{arm} 缺实际输入或文档摘要")
    calls = record["calls"]
    require(all(c["matched_reference"] is True for c in calls), "检索漂移")
    require([c["query"] for c in calls] ==
            [q for arm in required(state, plan["stage"]) for q in record["row"]["arms"][arm]["post_target_queries"]],
            "检索审计遗漏或错序")


def check_calls(calls, signatures):
    for call in calls:
        q, sig = call["query"], call["visible_sha256"]
        require(signatures.setdefault(q, sig) == sig, "同查询跨分片或断点漂移")


def read_checkpoint(folder, plan, worker, states, complete=False):
    path = folder / "states.jsonl"
    m = load_json(folder / "run_manifest.json")
    require(m["run_id"] == plan["run_id"] and m["worker"] == worker
            and m["states_sha256"] == file_hash(path)
            and m["status"] in (("completed",) if complete else ("running", "completed")), "分片清单或文件摘要错误")
    rows = []
    with path.open("rb") as f:
        for line in f:
            require(line.endswith(b"\n") and len(rows) < len(states), "残行或超额记录")
            r = json.loads(line.decode("utf-8"))
            verify_record(r, states[len(rows)], plan, worker)
            rows.append(r)
    require(len(rows) == m["recorded"] and (m["status"] != "completed" or len(rows) == len(states)),
            "断点计数不符")
    return rows


def append_rows(folder, plan, worker, states, done, produce):
    """每一行连同检索审计一起提交。崩溃留下的未确认字节必须隔离。"""
    path = folder / "states.jsonl"
    h = hashlib.sha256(path.read_bytes() if done else b"")
    with path.open("ab" if done or path.exists() else "xb") as stream:
        for i in range(len(done), len(states)+1):
            if i > len(done):
                record = produce(states[i-1])
                verify_record(record, states[i-1], plan, worker)
                line = (json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n").encode()
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
                h.update(line)
            tmp = folder / "receipt.tmp"
            write_json(tmp, dict(run_id=plan["run_id"], worker=worker, recorded=i, states_sha256=h.hexdigest(),
                                 status="completed" if i == len(states) else "running"))
            tmp.replace(folder / "run_manifest.json")


def execute(plan, worker, states, folder, done, sources, gen, retriever):
    protocol = plan["protocol"]
    for old in done:
        check_calls(old["calls"], retriever.expected)

    def produce(s):
        src = sources[s["sample_id"]]
        arms = required(s, plan["stage"])
        require(inputs(src, s["target_turn"], plan["mode"], protocol, gen) == s["input"],
                "运行时前缀、分词或文档与冻结计划不符")
        start = len(retriever.calls)
        if arms:
            row = placebo.run_state(src, s["target_turn"], arms, gen, retriever, protocol["agent"],
                                    protocol["retrieval"], on_mismatch="record",
                                    expected_inputs=s["input"]["specs"])
        else:
            row = {k: s[k] for k in ("dataset", "sample_id", "target_turn", "gold_answer", "source_em",
                                      "source_final_answer", "target_query")}
            row.update(arms={}, controls_exact=True)
        return dict(version=VERSION, run_id=plan["run_id"], worker=worker, state_sha256=sha(s),
                    identity=s["input"]["identity"], row=row, calls=retriever.calls[start:])

    append_rows(folder, plan, worker, states, done, produce)


def worker_main(args):
    """仅在明确请求真实工作进程时导入后端。检查和合并均不会到达此处。"""
    import fcntl
    require(args.execute, "实际生成必须显式指定 --execute")
    plan = load_plan(args.out, args.label, args.stage)
    i = args.worker
    states = assigned(plan, i)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == plan["gpus"][i], "工作进程 GPU 绑定不符")
    folder = args.out / args.label / args.stage / "workers" / f"worker_{i}"
    folder.mkdir(parents=True, exist_ok=args.resume)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = []
        if args.resume and any(p.name != ".lock" for p in folder.iterdir()):
            done = read_checkpoint(folder, plan, i, states)
            if len(done) == len(states):
                require(load_json(folder / "run_manifest.json")["status"] == "completed", "未封口的断点")
                return
        if not states:
            append_rows(folder, plan, i, [], [], None)
            return
        require(file_hash(plan["local_file"]) == plan["local_file_sha256"]
                and file_hash(plan["sources_path"]) == plan["sources_sha256"], "本地配置或源已变化")
        local = load_json(plan["local_file"])
        packages = plan["receipts"]["pcr"]["packages"]
        require(current_assets(local) == plan["assets"]
                and all(importlib.metadata.version(k) == v for k, v in packages.items()), "资产或软件版本有变")
        sources = {s["sample_id"]: s for s in pcr.source_rows(plan["sources_path"])}
        problems, notes = [], []
        found = as3_check.deployment()
        memory = as3_check.gpu_memory()
        as3_check.check_deployment(found, len(memory or {}), problems, notes)
        as3_check.check_gpus(memory, [plan["gpus"][i]], plan["memory"], problems, notes)
        require(found and memory and not problems, f"未确认四分片检索部署或显存不足 {problems}")
        from .retrieval import SearchR1Retriever
        from .backends import VLLMGenerator
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        service = SearchR1Retriever(local["retrieval_url"])
        result = as3_check.check_retrieval(plan, sources, service, problems)
        require(not problems and result["queries"] == min(40, len({s["target_query"] for s in plan["states"]})),
                "实际检索抽查失败")
        retriever = AuditedRetriever(service, plan["protocol"]["retrieval"]["visible_top_k"])
        for src in sources.values():
            for p in src["prefixes"]:
                retriever.seed(p["search_query"], p["visible_documents"])
        gen = VLLMGenerator(local_path(local["agent_checkpoint"]), plan["protocol"]["agent"], 1, plan["memory"])
        execute(plan, i, states, folder, done, sources, gen, retriever)


def merge_agent(out, plan):
    smoke = plan["stage"] == "smoke"
    rows, queries, diffs, repeated = {}, {}, Counter(), Counter()
    mismatched = 0
    for i in range(len(plan["gpus"])):
        states = assigned(plan, i)
        folder = out / plan["label"] / plan["stage"] / "workers" / f"worker_{i}"
        records = read_checkpoint(folder, plan, i, states, complete=True)
        for s, rec in zip(states, records):
            check_calls(rec["calls"], queries)
            row = rec["row"]
            k = key(plan["label"], row)
            require(k not in rows, "重复合并键")
            mismatched += int(not row["controls_exact"])
            ref, new = s["reference"], row["arms"]
            for a in sorted(set(new) & set(ref)):
                repeated[a] += 1
                diffs[a] += int(new[a]["continuation_sha256"] != ref[a]["continuation_sha256"])
            # 保留 H1 分组、原提示与原控制。重复臂只核复现。B 缺 N 时才使用新 N。
            merged = dict(ref)
            for a, origin in s["targets"].items():
                require(smoke or ((a in new) != (a in s["reuse"])), "目标臂必须有唯一来源")
                merged[a] = ref[a] if not smoke and origin != "new" else new[a]
            derived = as2.derive(dict(row, arms=merged))
            audit = observations.frozen_row(s)
            audit["same_input"].update(effective=observations.differences(audit["identity"], merged),
                                       replay=observations.differences(audit["identity"], new))
            rows[k] = dict(audit, sample_id=k[2],
                           raw=derived["raw"], sem=derived["sem"], valid=row["controls_exact"],
                           old=s["reuse"] if not smoke else [],
                           leaks={f: merged[f]["metadata"]["leaks_answer"] for _, f in pairs(plan["mode"])})
    require(len(rows) == len(plan["states"]) and rows, "合并状态不齐")
    require(mismatched <= (1 if smoke else placebo.CONTROL_MISMATCH_MAX*len(rows)), "控制失配超限")
    for a, n in repeated.items():
        if a not in CONTROLS or smoke:
            require(diffs[a] <= 1 if smoke else (n-diffs[a])/n >= as2.REPRO_MIN, f"{a} 复现率不足")
    return rows, dict(count=len(rows), mismatches=mismatched, repeated=dict(repeated), differences=dict(diffs),
                      queries=len(queries), observations=observations.counts(list(rows.values())))


def contrasts(rows, mode, view, group, weighted=False, resamples=2000):
    from .as3 import Boot
    subset = [dict(r, w=(LABELS[r["agent"]]["stable"]/100
                         if weighted and r["group"][0] == "S" else 1.0)) for r in rows
              if r["group"][int(mode == "B" and view == "sem")] == group]
    boot = Boot(subset, resamples=resamples, seed=42)
    sign = 1 if group == "D" else -1
    report = {"target": len(subset), "invalid": sum(not r["valid"] for r in subset)}

    def estimate(x, y, exclude):
        def usable(r):
            return r["valid"] and not any(r["leaks"][a] for a in exclude)

        def diff(r):
            return sign * (x(r[view])-y(r[view]))

        selected = [r for r in subset if usable(r)]
        if not selected:
            return {"n_states": 0, "estimate": None, "empty_draws": resamples}
        stat = boot.mean(lambda r: diff(r) if usable(r) else None)
        cells = sorted({c for c, r in zip(boot.cell, subset) if usable(r)})
        stat["empty_draws"] = int((boot.counts[:, cells].sum(axis=1) == 0).sum())
        den = sum(r["w"] for r in selected)
        stat.update(first=sum(x(r[view])*r["w"] for r in selected)/den,
                    second=sum(y(r[view])*r["w"] for r in selected)/den,
                    first_only=sum(x(r[view]) > y(r[view]) for r in selected),
                    second_only=sum(x(r[view]) < y(r[view]) for r in selected))
        if mode == "A" and not exclude:
            total = sum(diff(r) for r in selected)
            m = len(subset)-len(selected)
            stat["fixed_bounds"] = [(total-m)/len(subset), (total+m)/len(subset)]
        if len(exclude) == 2:
            for name in ("first_only", "second_only"):
                del stat[name]
        if mode == "A" and exclude and stat["ci95"]:
            low, high = stat["ci95"]
            stat.update(positive=low > 0, below_one_point=high < 0.01,
                        within_one_point=low > -0.01 and high < 0.01)
        return stat

    for method, (t, f) in zip(METHODS, pairs(mode)):
        tests = {"T-F": (t, f)}
        if mode == "B":
            tests.update({"N-O": ("perm_2", "perm_1"), "F-N": (f, "perm_2"), "T-N": (t, "perm_2")})
        block = {"alias_hits": sum(r["leaks"][f] for r in subset)}
        for suffix, exclude in (("all", []), ("no_alias", [f])):
            block[suffix] = {name: estimate(lambda v: v[a], lambda v: v[b], exclude)
                             for name, (a, b) in tests.items()}
        if mode == "B":
            ci = [block["no_alias"][pair].get("ci95") for pair in ("T-N", "T-F")]
            block["both_positive"] = all(x[0] > 0 for x in ci) if all(ci) else None
        report[method] = block
    if mode == "A":
        (t, f), (u, g) = pairs(mode)
        report["reflect_minus_review"] = estimate(lambda v: v[u]-v[g], lambda v: v[t]-v[f], [f, g])
    return report


def estimates(rows, mode):
    result = {}
    for view in ("raw", "sem"):
        for group in ("S",) if mode == "A" else ("D", "S"):
            for weighted in ([False, True] if mode == "B" and group == "S" else [False]):
                name = f"{view}_{group}_" + ("weighted" if weighted else "equal")
                result[name] = contrasts(rows, mode, view, group, weighted)
    return result


def merge(out, stage, *, destination=None):
    """队列可先写入独立暂存目录，验收后再发布到同一计划下。"""
    destination = out if destination is None else destination
    index = load_json(out / "run_plan.json")
    mode = index["mode"]
    summary = dict(version=VERSION, plan=sha(index), stage=stage, agents={})
    rows = {}
    for label in SMOKE if stage == "smoke" else LABELS:
        plan = load_plan(out, label, stage)
        part, summary["agents"][label] = merge_agent(out, plan)
        rows.update(part)
    require(fingerprint(rows) == HASHES["smoke_"+mode if stage == "smoke" else mode], "最终键集不符")
    summary["observations"] = observations.report(rows.values())
    if stage == "full":
        summary["reused"] = dict(Counter(a for s in rows.values() for a in s["old"]))
        summary["estimates"] = estimates(rows.values(), mode)
        distinct = [r for r in rows.values() if r["identity"]["distinct"]]
        summary["distinct_estimates"] = estimates(distinct, mode)
        for label, report in summary["agents"].items():
            for field, data in (("estimates", rows.values()), ("distinct_estimates", distinct)):
                report[field] = {g: contrasts([r for r in data if r["agent"] == label],
                                              mode, "raw", g, resamples=0)
                                 for g in (("S",) if mode == "A" else ("D", "S"))}
        with (destination / "outcomes.jsonl").open("x", encoding="utf-8") as stream:
            for k in sorted(rows):
                stream.write(json.dumps(rows[k], ensure_ascii=False, allow_nan=False)+"\n")
        summary["outcomes_sha256"] = file_hash(destination / "outcomes.jsonl")
    summary["status"] = "completed"
    path = destination / (stage+".json")
    require(not path.exists(), "已验收，禁止覆盖")
    write_json(path, summary)
    print(stage, len(rows), file_hash(path))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check").add_argument("--scores", type=Path, required=True)
    prep = commands.add_parser("prepare")
    diagnose = commands.add_parser("diagnose", help="只读重建计划和观测诊断")
    for command in (prep, diagnose):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--configs", type=Path, default=ROOT / "configs")
        command.add_argument("--mode", choices=["A", "B"], required=True)
        command.add_argument("--reuse", nargs="+", choices=["as2", "as3", "perm_2"], default=[])
    worker = commands.add_parser("worker")
    worker.add_argument("--label", choices=LABELS, required=True)
    worker.add_argument("--worker", type=int, required=True)
    worker.add_argument("--execute", action="store_true")
    worker.add_argument("--resume", action="store_true")
    join = commands.add_parser("merge")
    for command in (prep, diagnose, worker, join):
        command.add_argument("--out", type=Path, required=True)
    for command in (worker, join):
        command.add_argument("--stage", choices=["smoke", "full"], required=True)
    args = parser.parse_args()
    try:
        if args.action == "check":
            print(json.dumps(check_scores(args.scores), indent=2))
        elif args.action in ("prepare", "diagnose"):
            prepare(args, diagnose=args.action == "diagnose")
        elif args.action == "worker":
            worker_main(args)
        else:
            merge(args.out, args.stage)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
