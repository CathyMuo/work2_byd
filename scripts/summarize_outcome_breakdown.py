"""Read-only CPU summaries of finished runs: outcome types, human labels, sampling under exact match, costs, ReSeek gate.

Run from the repository root:  python scripts/summarize_outcome_breakdown.py [--human-items F --human-labels F1 F2 --human-key F]
Writes new files only, under outputs/paper/outcome_breakdown/: collected.md, breakdown.json, policy_outcomes.csv and
matched_outcomes.csv. They hold counts, estimates, public question ids and outcomes, no question, answer or generated text.
--export-texts writes the answers of the borderline states to a separate file for human annotation; it is off by default.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from work2 import as2                                           # noqa: E402
from work2.as1u1n import AGENTS                                 # noqa: E402
from work2.as3 import Boot, combine, fmt                        # noqa: E402
from work2.common import file_hash, git_output, load_json, write_json  # noqa: E402
from work2.datasets import read_rows                            # noqa: E402
from work2.human_labels import attach_heuristic, direction, load, state_lookup  # noqa: E402
from work2.paper_h1 import agent_rows                           # noqa: E402
from work2.pcr_analysis import flip_kind                        # noqa: E402
from work2.placebo import usable_states                         # noqa: E402
from work2.review_cpu import POLICY_ARMS, policy_rows           # noqa: E402

TYPES = ("correct", "valid_wrong", "no_answer", "format_error", "truncated")
TYPE_NAMES = {"correct": "答对", "valid_wrong": "有效但错", "no_answer": "无答案", "format_error": "格式错", "truncated": "截断"}
ARMS = ("clean_a", "perm_1", "perm_2", "perm1_review", "perm1_neutral", "perm1_reflect", "perm1_neutral_reflect")
PAIRS = {"review": ("perm1_review", "perm1_neutral"), "reflect": ("perm1_reflect", "perm1_neutral_reflect")}
NATURAL = {"review": ("review", "neutral"), "reflect": ("reflect", "neutral_reflect")}
SAMPLED = {"review": ("s_perm1_review", "s_perm1_neutral"), "reflect": ("s_perm1_reflect", "s_perm1_neutral_reflect")}
MATCHED = (("v01_l3b_ppo", "v01_q3b_ppo"), ("v01_l3b_grpo", "v01_q3b_grpo"), ("v01_l3b_it_ppo", "v01_q3b_it_ppo"))
MATCHED_ARMS = ("perm_1",) + PAIRS["review"] + PAIRS["reflect"]


def outcome_type(x):
    """correct / valid but wrong / no answer (nothing usable was given) / malformed action / cut off by a length limit."""
    if (x["em"] or 0) == 1:
        return "correct"
    if x["status"] == "answered":
        return "valid_wrong" if x["final_answer"].strip() else "no_answer"
    return {"malformed_action": "format_error", "generation_limit": "truncated", "context_limit": "truncated"}.get(x["status"], "no_answer")


def compact(run_dir, label, arms):
    """Per usable state only what the tables need; the texts are dropped here."""
    m = load_json(run_dir / "run_manifest.json")
    if m.get("status") != "completed" or file_hash(run_dir / "states.jsonl") != m["states_sha256"]:
        raise ValueError("需要已完成且未改动的运行：" + label)
    out = []
    for s in usable_states(read_rows(run_dir / "states.jsonl"), m):
        clean = s["arms"]["clean_a"]
        r = {"agent": label, "dataset": s["dataset"], "sample_id": s["sample_id"], "turn": s["target_turn"], "w": 1.0, "meta": {}, "y0": clean["em"]}
        for k in ("raw", "sem", "type", "tokens", "searches", "answered", "blank"):
            r[k] = {}
        for a in arms:
            x = s["arms"][a]
            em = x["em"] or 0
            r["raw"][a] = em
            r["sem"][a] = clean["em"] if flip_kind(clean["final_answer"], clean["em"], x["final_answer"], em) == "format" else em
            r["type"][a] = outcome_type(x)
            r["tokens"][a], r["searches"][a] = x["generated_tokens_after_target"], x["search_calls_after_target"]
            r["answered"][a] = int(x["status"] == "answered")
            r["blank"][a] = int(x["status"] == "answered" and not x["final_answer"].strip())
        r["set"] = "W" if clean["em"] == 0 else "D" if r["raw"]["perm_1"] == 0 else "S"
        out.append(r)
    return out


def main_rows(root, cache={}):
    if root not in cache:
        cache[root] = [r for a in AGENTS if (root / "outputs/u1" / a / "pcr/states.jsonl").is_file()
                       for r in compact(root / "outputs/u1" / a / "pcr", a, ARMS)]
        if not cache[root]:
            raise ValueError("outputs/u1 下没有主实验结果")
    return cache[root]


def natural_rows(root, cache={}):
    arms = ("clean_a", "perm_1") + NATURAL["review"] + NATURAL["reflect"]
    if root not in cache:
        cache[root] = [r for a in AGENTS if (root / "outputs/u1" / a / "u1n/states.jsonl").is_file()
                       for r in compact(root / "outputs/u1" / a / "u1n", a, arms)]
        if not cache[root]:
            raise ValueError("outputs/u1 下没有自然失败实验结果")
    return cache[root]


def is_type(arm, name):
    return lambda r: float(r["type"][arm] == name)


def get(key, arm):
    return lambda r: float(r[key][arm])


def minus(f, g):
    return combine([(1, f), (-1, g)])


def part2(root, B):
    """Outcome types by agent, by D / S / W and by arm; prompt minus filler for every type."""
    rows = main_rows(root)
    counts = lambda g: {a: {t: n for t, n in ((t, sum(r["type"][a] == t for r in g)) for t in TYPES) if n} for a in ARMS}
    sets = {s: [r for r in rows if r["set"] == s] for s in "DSW"}
    data = {"states": {s: len(g) for s, g in sets.items()}, "pooled_counts": {s: counts(g) for s, g in sets.items()},
            "agent_counts": {a: {s: dict(states=sum(r["agent"] == a for r in g), **counts([r for r in g if r["agent"] == a])) for s, g in sets.items()}
                             for a in AGENTS}, "prompt_minus_filler": {}}
    out = ["EM 口径分组：D {}，S {}，原序答错 W {}。每格是条数。".format(*[len(sets[s]) for s in "DSW"]), ""]
    for s, g in sets.items():
        out += ["### {} 合并".format(s), "", "| 条件 | " + " | ".join(TYPE_NAMES[t] for t in TYPES) + " |", "| --- " * (len(TYPES) + 1) + "|"]
        out += ["| {} | {} |".format(a, " | ".join(str(data["pooled_counts"][s][a].get(t, 0)) for t in TYPES)) for a in ARMS]
        b, diff = Boot(g, B), {}
        out += ["", "提示减填充（百分点，按题自助 95% 区间；五类之和为零）：", "", "| 提示 | " + " | ".join(TYPE_NAMES[t] for t in TYPES) + " |",
                "| --- " * (len(TYPES) + 1) + "|"]
        for m, (arm, filler) in PAIRS.items():
            diff[m] = {t: b.mean(minus(is_type(arm, t), is_type(filler, t))) for t in TYPES}
            out.append("| {} | {} |".format(m, " | ".join(fmt(diff[m][t]) for t in TYPES)))
        data["prompt_minus_filler"][s] = diff
        out.append("")
    out += ["### S 上逐智能体：提示减填充（百分点，点估计）", "", "| 智能体 | S | 提示 | " + " | ".join(TYPE_NAMES[t] for t in TYPES) + " |", "| --- " * (len(TYPES) + 3) + "|"]
    for a in AGENTS:
        c = data["agent_counts"][a]["S"]
        for m, (arm, filler) in PAIRS.items():
            if c["states"]:
                out.append("| {} | {} | {} | {} |".format(a, c["states"], m, " | ".join(
                    "{:+.2f}".format(100 * (c[arm].get(t, 0) - c[filler].get(t, 0)) / c["states"]) for t in TYPES)))
    return out + ["", "逐智能体、逐集合、逐条件的条数在 breakdown.json 的 part2.agent_counts。"], data


def part3(root, B, records):
    """Human labels by direction: how many answers each labeller, and both together, call right."""
    if records is None:
        return ["没有给 --human-items / --human-labels，跳过。"], None
    data = {"labelled": len(records), "by_direction": {}}
    for d in ("lowered", "relaxed", "same", "unknown"):
        g = [r for r in records if direction(r) == d]
        if g:
            data["by_direction"][d] = {
                "answers": len(g), "exact_match_right": sum(r["em"] for r in g),
                "labeller_1": dict(collections.Counter(str(r["labels"][0]) for r in g)), "labeller_2": dict(collections.Counter(str(r["labels"][1]) for r in g)),
                "both": dict(collections.Counter("一致判{}".format({"correct": "对", "incorrect": "错"}[r["consensus"]]) if r["consensus"] else "不一致或无法判断" for r in g))}
    names = {"lowered": "EM 对、H 错（降级）", "relaxed": "EM 错、H 对（放宽）", "same": "两口径一致", "unknown": "H 无法确定"}
    out = ["共 {} 条带标签的答案，每条只计一次；同一人重复保存取最后一次。".format(len(records)), "",
           "| 方向 | 答案数 | EM 对 | 标注者 1 | 标注者 2 | 两人合起来 |", "| --- | --- | --- | --- | --- | --- |"]
    out += ["| {} | {} | {} | {} | {} | {} |".format(names[d], x["answers"], x["exact_match_right"], *[json.dumps(x[k], ensure_ascii=False)
            for k in ("labeller_1", "labeller_2", "both")]) for d, x in data["by_direction"].items()]
    return out, data


def part4(root, B):
    """The finished sampling run under both scoring rules, with and without the small GRPO agent. Same sets as its own report."""
    per = {a: [dict(r, w=1.0, agent=a) for r in as2.run_rows(root / "outputs/u1" / a / "as2s")] for a in as2.SAMPLED_AGENTS
           if (root / "outputs/u1" / a / "as2s/states.jsonl").is_file()}
    if not per:
        raise ValueError("没有 as2s 运行")
    data, out = {}, ["| 智能体集合 | 口径 | D | S | 提示 | 修复率 | 填充修复率 | 修复差 | 伤害差 |", "| --- " * 9 + "|"]
    for name, keep in (("四个", lambda a: True), ("去掉 v03_7b_grpo", lambda a: a != "v03_7b_grpo")):
        rows = [r for a, g in per.items() if keep(a) for r in g]
        for v in ("raw", "sem"):
            deg, st, _ = as2.split(rows, v)
            bd, bs, y = Boot(deg, B), Boot(st, B), lambda a, v=v: (lambda r: r[v][a])
            for m, (arm, filler) in SAMPLED.items():
                x = {"D": len(deg), "S": len(st), "repair": bd.mean(y(arm)), "filler_repair": bd.mean(y(filler)),
                     "repair_minus_filler": bd.mean(minus(y(arm), y(filler))), "harm_minus_filler": bs.mean(minus(y(filler), y(arm)))}
                data["{}|{}|{}".format(name, v, m)] = x
                out.append("| {} | {} | {} | {} | {} | {} |".format(name, v, len(deg), len(st), m, " | ".join(
                    fmt(x[k]) for k in ("repair", "filler_repair", "repair_minus_filler", "harm_minus_filler"))))
    return out, data


def part5(root, B):
    """Share of continuations that end with an answer action, and answer actions whose \\boxed{} is empty (ReSearch only)."""
    rows, data = main_rows(root), {"answered": {}, "blank_answers": {}}
    out = ["作答率（以答案动作结束的比例，%），按 D／S／W：", "", "| 智能体 | " + " | ".join(ARMS) + " |", "| --- " * (len(ARMS) + 1) + "|"]
    for a in ("合并",) + AGENTS:
        cells = []
        for arm in ARMS:
            parts = []
            for s in "DSW":
                g = [r for r in rows if r["set"] == s and a in ("合并", r["agent"])]
                n = sum(r["answered"][arm] for r in g)
                data["answered"].setdefault(a, {}).setdefault(arm, {})[s] = [n, len(g)]
                parts.append("{:.1f}".format(100 * n / len(g)) if g else "NA")
            cells.append("/".join(parts))
        out.append("| {} | {} |".format(a, " | ".join(cells)))
    out += ["", "有答案动作但抽不出答案（`\\boxed{}` 为空或没有）的条数／有答案动作的条数：", "", "| 智能体 | " + " | ".join(ARMS) + " |", "| --- " * (len(ARMS) + 1) + "|"]
    for a in AGENTS:
        g = [r for r in rows if r["agent"] == a]
        x = {arm: [sum(r["blank"][arm] for r in g), sum(r["answered"][arm] for r in g)] for arm in ARMS}
        data["blank_answers"][a] = x
        if a.startswith("research") or any(v[0] for v in x.values()):
            out.append("| {} | {} |".format(a, " | ".join("{}/{}".format(*x[arm]) for arm in ARMS)))
    return out, data


def part6(root, B):
    """Natural failures: rescue rates and the filler / prompt ratio, under exact match and the heuristic."""
    rows = natural_rows(root)
    wrong = [r for r in rows if r["y0"] == 0]
    b, data = Boot(wrong, B), {"states": len(rows), "wrong": len(wrong), "pooled": {}, "agents_exact_match": {}}
    out = ["状态 {}，其中原答案错 {}。".format(len(rows), len(wrong)), "", "| 口径 | 提示 | 救回率 | 填充救回率 | 换序救回率 | 提示 − 填充 | 填充／提示 |", "| --- " * 7 + "|"]
    for v in ("raw", "sem"):
        for m, (arm, filler) in NATURAL.items():
            x = {"rescue": b.mean(get(v, arm)), "filler_rescue": b.mean(get(v, filler)), "reorder_rescue": b.mean(get(v, "perm_1")),
                 "rescue_minus_filler": b.mean(minus(get(v, arm), get(v, filler))), "filler_over_prompt": b.ratio(get(v, filler), get(v, arm))}
            data["pooled"][v + "|" + m] = x
            out.append("| {} | {} | {} |".format(v, m, " | ".join(fmt(x[k]) for k in x)))
    for a in AGENTS:
        g = [r for r in wrong if r["agent"] == a]
        data["agents_exact_match"][a] = {"wrong": len(g), "rescued": {arm: sum(r["raw"][arm] for r in g) for arm in ("perm_1",) + NATURAL["review"] + NATURAL["reflect"]}}
    return out, data


def part7(root, B):
    """Generated tokens and searches after the branching point, relative to the original order and to the filler."""
    data, out = {}, ["每条续写在分叉点之后的生成 token 数与检索次数（均值，附 95% 区间；不是百分点）。", "",
                     "| 实验 | 状态 | 条件 | token | 比原样多 | 检索次数 | 比原样多 |", "| --- " * 7 + "|"]
    plain = lambda e, k: "NA" if not e else "{0:.{3}f} [{1:.{3}f}, {2:.{3}f}]".format(e["estimate"], *e["ci95"], k)
    for name, rows, arms, pairs in (("主实验", main_rows(root), ARMS, PAIRS),
                                    ("自然失败", natural_rows(root), ("clean_a", "perm_1") + NATURAL["review"] + NATURAL["reflect"], NATURAL)):
        for s in (("全部", "D", "S") if name == "主实验" else ("全部",)):
            b = Boot([r for r in rows if s in ("全部", r["set"])], B)
            for a in arms:
                x = {k: b.mean(get(k, a)) for k in ("tokens", "searches")}
                x.update({k + "_over_original": b.mean(minus(get(k, a), get(k, "clean_a"))) for k in ("tokens", "searches")})
                data["{}|{}|{}".format(name, s, a)] = x
                out.append("| {} | {} | {} | {} | {} | {} | {} |".format(name, s, a, plain(x["tokens"], 1), plain(x["tokens_over_original"], 1),
                                                                          plain(x["searches"], 3), plain(x["searches_over_original"], 3)))
            for m, (arm, filler) in pairs.items():
                data["{}|{}|{}−填充".format(name, s, m)] = x = {k: b.mean(minus(get(k, arm), get(k, filler))) for k in ("tokens", "searches")}
                out.append("| {} | {} | {} 减填充 | {} | | {} | |".format(name, s, m, plain(x["tokens"], 1), plain(x["searches"], 3)))
    return out, data


def part8(root, B):
    """ReSeek after its first search: always answering Yes against its own judgment, paired by question."""
    files = sorted((root / "outputs/u2").glob("reseek*/records.jsonl"))
    if not files:
        raise ValueError("没有 outputs/u2/reseek*/records.jsonl")
    out, data = [], {}
    mean = lambda v: sum(v) / len(v)
    for path in files:
        rows, absent = [], 0
        for rec in read_rows(path):
            s = next((s for s in rec["states"] if s["t"] == 1), None)
            if s is None:
                continue
            arms, row = s["arms"], {"dataset": rec["dataset"], "sample_id": rec["sample_id"], "w": 1.0}
            absent += sum(j not in ("Yes", "No") for j in s["stage_a_judge"])
            # the k sampled judgments pick, draw by draw, the forced branch grown from the same text; "nat" is the branch run as is
            pick = [{"Yes": "force_yes", "No": "force_no"}.get(j, "nat") for j in s["stage_a_judge"]]
            for key, f in (("em", lambda x: x or 0), ("extra_searches", float), ("status", lambda x: float(x in ("malformed_action", "generation_limit")))):
                row[key] = {"all_yes": mean([f(x) for x in arms["force_yes"][key]]), "own_branch": mean([f(x) for x in arms["nat"][key]]),
                            "own_judgment": mean([f(arms[a][key][i]) for i, a in enumerate(pick)])}
            rows.append(row)
        b, x = Boot(rows, B), {"questions": len(rows), "draws_without_judgment": absent}
        for key in ("em", "extra_searches", "status"):
            x[key] = {k: b.mean(get(key, k)) for k in ("all_yes", "own_judgment", "own_branch")}
            x[key].update({"all_yes_minus_" + k: b.mean(minus(get(key, "all_yes"), get(key, k))) for k in ("own_judgment", "own_branch")})
        data[path.parent.name] = x
        cell = lambda e: "NA" if not e else "{:.4f} [{:.4f}, {:.4f}]".format(e["estimate"], *e["ci95"])
        out += ["{}：{} 题，没有判断的采样 {} 次。单位是比例和次数。".format(path.parent.name, len(rows), absent), "",
                "| 量 | 全改 Yes | 自身判断（逐次对应强制分支） | 自身判断（原样分支） | 全改 Yes − 自身判断 | 全改 Yes − 原样分支 |", "| --- " * 6 + "|"]
        out += ["| {} | {} |".format(n, " | ".join(cell(x[key][k]) for k in ("all_yes", "own_judgment", "own_branch", "all_yes_minus_own_judgment", "all_yes_minus_own_branch")))
                for key, n in (("em", "最终 EM"), ("extra_searches", "之后的检索次数"), ("status", "格式失败率"))] + [""]
    return out, data


def borderline(root):
    """States wrong under exact match but stable under the heuristic after reordering, and other answers the heuristic relaxes in D."""
    rows = main_rows(root)
    deg = [r for r in rows if r["set"] == "D"]
    return [r for r in deg if r["sem"]["perm_1"] == 1], deg


def part9(root, B):
    edge, deg = borderline(root)
    relaxed = {a: sum(r["raw"][a] == 0 and r["sem"][a] == 1 for r in deg) for a in ARMS[1:]}
    data = {"borderline_states": len(edge), "borderline_questions": len({(r["dataset"], r["sample_id"]) for r in edge}),
            "borderline_by_agent": dict(collections.Counter(r["agent"] for r in edge)), "relaxed_answers_in_D": relaxed,
            "net_repairs": {m: {"D": sum(r["raw"][a] - r["raw"][f] for r in deg), "borderline": sum(r["raw"][a] - r["raw"][f] for r in edge)}
                            for m, (a, f) in PAIRS.items()}}
    return ["D 里换序后 EM 判错、H 仍判对的边界状态：{} 个，{} 道题。".format(data["borderline_states"], data["borderline_questions"]), "",
            "D 上各条件被 H 放宽（EM 错、H 对）的答案数：`{}`".format(json.dumps(relaxed)), "",
            "EM 净修复（提示 − 填充，状态数）：`{}`".format(json.dumps(data["net_repairs"])), "",
            "答案原文没有写进本文件；人工标注要用时另用 --export-texts 导出。"], data


def export_texts(root, path):
    """Unique (question, accepted answers, answer) triples of D that the heuristic relaxes, plus 100 undisputed answers, no arm or agent."""
    from work2.pcr import rank_key
    disputed, plain = {}, {}
    for a in AGENTS:
        d = root / "outputs/u1" / a / "pcr"
        for s in usable_states(read_rows(d / "states.jsonl"), load_json(d / "run_manifest.json")):
            clean = s["arms"]["clean_a"]
            if clean["em"] != 1 or s["arms"]["perm_1"]["em"] == 1:
                continue
            for arm in ARMS[1:]:
                x = s["arms"][arm]
                if x["status"] != "answered" or not x["final_answer"].strip():
                    continue
                key = (s["question"], json.dumps(s["gold_answer"], ensure_ascii=False), x["final_answer"].strip())
                kind = flip_kind(clean["final_answer"], clean["em"], x["final_answer"], x["em"])
                (disputed if kind == "format" else plain)[key] = 1
    extra = sorted((k for k in plain if k not in disputed), key=lambda k: rank_key(20261223, "|".join(k)))[:100]
    rows = sorted(list(disputed) + extra, key=lambda k: rank_key("order", "|".join(k)))
    with path.open("x", encoding="utf-8") as f:
        for i, (q, g, a) in enumerate(rows, 1):
            f.write(json.dumps({"item_id": "B{:04d}".format(i), "question": q, "gold": json.loads(g), "answer": a}, ensure_ascii=False) + "\n")
    return len(disputed), len(extra)


def bits(values, arms):
    return "".join("x" if a not in values else str(int(values[a])) for a in arms)


def part10(root, B, folder):
    """Smallest anonymous inputs for recomputing the once-per-question policy and the matched-recipe comparison."""
    out, data = [], {}
    rows = [r for a in AGENTS if (root / "outputs/u1" / a / "u1n/states.jsonl").is_file() for r in policy_rows(root / "outputs/u1", a)[0]]
    with (folder / "policy_outcomes.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("# arms in order: {}; tokens and searches are counted after the first search\n".format(" ".join(POLICY_ARMS)))
        w = csv.writer(f)
        w.writerow(["agent", "dataset", "sample_id", "searched", "raw", "sem", "tokens", "searches"])
        for r in rows:
            w.writerow([r["agent"], r["dataset"], r["sample_id"], int(r["searched"]), bits(r["raw"], POLICY_ARMS), bits(r["sem"], POLICY_ARMS),
                        " ".join(str(r["tokens"][a]) for a in POLICY_ARMS), " ".join(str(r["searches"][a]) for a in POLICY_ARMS)])
    data["policy_rows"] = len(rows)
    out.append("policy_outcomes.csv：{} 行（智能体 × 题），其中从未检索 {} 行。".format(len(rows), sum(not r["searched"] for r in rows)))
    n, missing = collections.Counter(), []
    with (folder / "matched_outcomes.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("# pool: pcr = frozen questions, pcr_e = new questions; arms in order: {}\n".format(" ".join(MATCHED_ARMS)))
        w = csv.writer(f)
        w.writerow(["pool", "agent", "dataset", "sample_id", "turn", "y0", "raw", "sem"])
        for a in [x for pair in MATCHED for x in pair]:
            for pool in ("pcr", "pcr_e"):
                d = root / "outputs/u1" / a / pool
                if not (d / "states.jsonl").is_file():
                    missing.append(a + "/" + pool)
                    continue
                for r in agent_rows(d):
                    w.writerow([pool, a, r["dataset"], r["sample_id"], r["turn"], int(r["y0"]), bits(r["raw"], MATCHED_ARMS), bits(r["sem"], MATCHED_ARMS)])
                    n[a + "/" + pool] += 1
    data.update(matched_rows=dict(n), matched_missing=missing)
    out.append("matched_outcomes.csv：{} 行；各运行：`{}`；缺：{}。".format(sum(n.values()), json.dumps(n), "、".join(missing) or "无"))
    for name in ("policy_outcomes.csv", "matched_outcomes.csv"):
        out.append("{} 的 sha256：`{}`".format(name, file_hash(folder / name)))
    return out, data


def build(root, folder, records, resamples):
    parts = [("析 2 输出类型", "part2", lambda: part2(root, resamples)), ("析 3 人工标签按方向计数", "part3", lambda: part3(root, resamples, records)),
             ("析 4 采样结果的两种口径", "part4", lambda: part4(root, resamples)), ("析 5 作答率与空答案", "part5", lambda: part5(root, resamples)),
             ("析 6 自然失败的救回率", "part6", lambda: part6(root, resamples)), ("析 7 生成 token 与检索次数", "part7", lambda: part7(root, resamples)),
             ("析 8 ReSeek 首轮：全改 Yes 对自身判断", "part8", lambda: part8(root, resamples)), ("析 9 边界状态", "part9", lambda: part9(root, resamples)),
             ("析 10 供重算的逐题结果", "part10", lambda: part10(root, resamples, folder))]
    out = ["# 已有结果的再分析（脚本自动生成，供回传）", "", "分析提交：`{}`。自助法 {} 次、种子 42，按题聚类、按数据集分层。未特别说明时单位为百分点。".format(
        git_output("rev-parse", "HEAD"), resamples)]
    data, failed = {"analysis_commit": git_output("rev-parse", "HEAD"), "resamples": resamples}, []
    for title, key, fn in parts:
        out += ["", "## " + title, ""]
        try:
            text, data[key] = fn()
            out += text
        except Exception as error:  # report and continue with the other parts
            failed.append(key)
            out.append("抽取失败：{}: {}".format(type(error).__name__, str(error).replace(str(root), ".")))
        print(title, "失败" if key in failed else "完成", flush=True)
    data["failed"] = failed
    return "\n".join(out) + "\n", data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path, help="default: outputs/paper/outcome_breakdown")
    p.add_argument("--human-items", type=Path); p.add_argument("--human-labels", type=Path, nargs=2); p.add_argument("--human-key", type=Path)
    p.add_argument("--fields", help="JSON mapping for unusual field names in the label files")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--export-texts", type=Path, help="write the answers for human annotation to this new file, and nothing else")
    a = p.parse_args()
    root = a.root.resolve()
    if a.export_texts:
        print("有争议 {} 条，无争议 {} 条".format(*export_texts(root, a.export_texts)))
        return 0
    folder = a.output or root / "outputs/paper/outcome_breakdown"
    if folder.exists():
        p.error("输出目录已存在，换一个 --output：" + folder.name)
    records = None
    if a.human_items:
        if not a.human_labels:
            p.error("--human-items 要和 --human-labels 一起给")
        records = attach_heuristic(load(a.human_items, a.human_labels, a.human_key, json.loads(a.fields) if a.fields else None), state_lookup(root / "outputs/u1"))
    folder.mkdir(parents=True)
    text, data = build(root, folder, records, a.resamples)
    (folder / "collected.md").write_text(text, encoding="utf-8")
    write_json(folder / "breakdown.json", data)
    print("written:", folder.name, "失败的部分：", data["failed"] or "无")
    return 1 if data["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
