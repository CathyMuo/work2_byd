"""只读 U1N 自然失败原件。输出无逐题标识的事后配对核验，不触发推理。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from .as1u1n import AGENTS, NATURAL
from .common import file_hash, git_output, load_json
from .datasets import read_rows
from .paper_h1 import agent_rows
from .paper_robust import boot
from .placebo import ARM_GROUPS
from .selective import sha

B = 2000
ARMS = ("perm_1", "review", "reflect", "neutral", "neutral_reflect")
FILES = ("u1n/run_manifest.json", "u1n/states.jsonl", "u1n/run_plan.json",
         "u1n_plan/plan.json", "sources/sources.jsonl")
DISPLAY = {"review": "4.95", "reflect": "5.83", "perm_1": "5.41",
           "review-perm_1": "-0.46", "reflect-perm_1": "0.42",
           "review-neutral": "0.62", "reflect-neutral_reflect": "1.31",
           "neutral/review": "87.46", "neutral_reflect/reflect": "77.48"}


def key(row):
    return row["dataset"], row["sample_id"], row["target_turn"]


def valid(x):
    return type(x) in (int, float, bool) and x in (0, 1)


def inspect_agent(folder, audit):
    paths = [folder / name for name in FILES]
    receipt, states, run, plan, src = paths
    hashes = {name: file_hash(path) for name, path in zip(FILES, paths) if path.is_file()}
    audit.update(sha256=hashes, missing=[name for name in FILES if name not in hashes])
    issues = audit["issues"]
    if not receipt.is_file() or not states.is_file():
        return []
    m = load_json(receipt)
    if m.get("status") != "completed" or m.get("smoke") or m.get("states_sha256") != hashes[FILES[1]]:
        issues.append("run_or_hash")
        return []
    raw = read_rows(states)
    keys = Counter(map(key, raw))
    excluded = [r for r in raw if not r.get("controls_exact", True)]
    audit.update(recorded=len(raw), duplicates=len(raw)-len(keys), excluded=len(excluded))
    if len(keys) != len(raw):
        issues.append("duplicate_state")
    if (m.get("smoke") is not False or m.get("recorded_states") != len(raw) or m.get("planned_states") != len(raw)
            or m.get("retrieval_drift") != 0 or len(excluded) != m.get("control_mismatch_states", 0)):
        issues.append("coverage_receipt")
    if run.is_file() and plan.is_file():
        rp, p = load_json(run), load_json(plan)
        protocol = p["protocol"]
        planned = Counter(map(key, p["states"]))
        audit.update(planned=sum(planned.values()), absent=sum((planned-keys).values()),
                     unexpected=sum((keys-planned).values()))
        if planned != keys or len(planned) != len(p["states"]):
            issues.append("plan_keys")
        if (rp["plan_sha256"] != hashes[FILES[3]] or rp["smoke"] is not False
                or rp["question_ids"] != p["question_ids"] or sha(protocol) != p["protocol_sha256"]
                or protocol["arm_group"] != "natural" or protocol["target_turns"] != [1, 2]):
            issues.append("wrong_plan")
        if src.is_file() and hashes[FILES[4]] != p["sources_sha256"]:
            issues.append("source_hash")
    bad = Counter()
    for r in raw:
        if type(r.get("controls_exact")) is not bool:
            bad["controls_receipt"] += 1
        if not r.get("controls_exact", True):
            continue
        a = r["arms"]
        if set(a) != set(ARM_GROUPS["natural"]):
            bad["arm_set"] += 1
        for name in ARM_GROUPS["natural"]:
            if not valid((a.get(name) or {}).get("em")):
                bad[name] += 1
        left, right = a.get("clean_a") or {}, a.get("clean_b") or {}
        if (not left.get("continuation_sha256") or left["continuation_sha256"] != right.get("continuation_sha256")
                or left.get("em") != right.get("em")):
            bad["clean_pair"] += 1
    audit["invalid"] = dict(bad)
    del raw, excluded
    if issues or bad:
        if bad:
            issues.append("arm_or_clean")
        return []
    # 复用历史验收、E0 排除和 derive。标签取 clean_a，而非另一份源轨迹的 source_em。
    rows = agent_rows(folder / "u1n")
    if any(not valid(r["y0"]) or r["y0"] != r["raw"]["clean_a"] or
           r["y0"] != r["sem"]["clean_a"] for r in rows):
        issues.append("clean_label")
        return []
    if any(file_hash(folder / name) != h for name, h in hashes.items()):
        issues.append("changed_during_read")
        return []
    audit["usable"] = len(rows)
    return rows


def pair(group, a, b, sign, resamples):
    cells = Counter((int(r["raw"][a]), int(r["raw"][b])) for r in group)
    out = {"n": len(group), "both_correct": cells[1, 1], "prompt_only": cells[1, 0],
           "control_only": cells[0, 1], "both_wrong": cells[0, 0],
           "delta_pp": sign * 100 * (cells[1, 0]-cells[0, 1])/len(group) if group else None}
    if group and resamples:
        ci = boot(group, lambda r: sign*(int(r["raw"][a])-int(r["raw"][b])), resamples, seed=42)
        out.update(question_clusters=ci["n_questions"], paired_ci95_pp=[100*v for v in ci["ci95"]])
    return out


def summarize(rows, resamples=0):
    wrong = [r for r in rows if r["y0"] == 0]
    right = [r for r in rows if r["y0"] == 1]
    out = {"states": len(rows), "wrong": len(wrong), "right": len(right),
           "raw_rescued": {a: sum(r["raw"][a] for r in wrong) for a in ARMS},
           "heuristic_rescued_diagnostic": {a: sum(r["sem"][a] for r in wrong) for a in ARMS}}
    for label, group, sign in (("repair", wrong, 1), ("excess_harm", right, -1), ("net", rows, 1)):
        out[label] = {a+"-"+b: pair(group, a, b, sign, resamples)
                      for a, filler in NATURAL.values() for b in (filler, "perm_1")}
    return out


def display_checks(out):
    n, counts = out["wrong"], out["raw_rescued"]
    values = {a: 100*counts[a]/n if n else None for a in ("review", "reflect", "perm_1")}
    values.update({k: v["delta_pp"] for k, v in out["repair"].items()})
    for a, filler in NATURAL.values():
        values[filler+"/"+a] = 100*counts[filler]/counts[a] if counts[a] else None
    return {k: {"reference": ref, "computed": values[k],
                "matches": values[k] is not None and format(values[k], ".2f") == ref}
            for k, ref in DISPLAY.items()}


def analyze(root):
    pool, agents, seen = [], {}, set()
    for label in AGENTS:
        audit = agents[label] = {"issues": [], "usable": 0}
        try:
            rows = inspect_agent(root / label, audit)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
            audit["issues"].append(type(exc).__name__)
            continue
        if rows:
            fingerprint = audit["sha256"][FILES[1]]
            if fingerprint in seen:
                audit["issues"].append("duplicate_file_across_agents")
                audit["usable"] = 0
                continue
            seen.add(fingerprint)
            audit["counts"] = summarize(rows)
            pool.extend(rows)
    pooled = summarize(pool, B)
    checks = display_checks(pooled)
    coverage = sum(bool(v["usable"]) for v in agents.values())
    complete = coverage == len(AGENTS) and all(not v["issues"] and not v["missing"] for v in agents.values())
    matched = (pooled["wrong"], pooled["right"]) == (11428, 6064) and all(v["matches"] for v in checks.values())
    return {"schema": "u1n_pairs_v1", "analysis_commit": git_output("rev-parse", "HEAD"),
            "script_sha256": file_hash(Path(__file__)), "view": "clean_a.em -> raw.em",
            "bootstrap": {"unit": "dataset/sample_id", "strata": "dataset", "seed": 42, "draws": B},
            "agents": agents, "agents_read": coverage, "pooled": pooled, "display_checks": checks,
            "full_receipts": complete, "matches_reference": matched,
            "status": "review_required" if complete and matched else "diagnostic_only"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--u1-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root, dest = args.u1_root.resolve(), args.output.resolve()
    if dest == root or root in dest.parents or dest.exists():
        p.error("请在旧 U1 根目录之外指定全新的输出目录")
    result = analyze(root)
    dest.mkdir(parents=True, exist_ok=False)
    tmp = dest / ".partial"
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    os.replace(tmp, dest / "u1n_pairs.json")
    print(result["status"], result["agents_read"], result["pooled"]["wrong"], result["pooled"]["right"])
    return 0 if result["status"] == "review_required" else 2


if __name__ == "__main__":
    raise SystemExit(main())
