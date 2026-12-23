"""AS3 analysis (research/AS3_PROTOCOL.md): part A (reflection fillers, protocol sentence, wording) and part B (sampling).

Part A runs live in outputs/u1/<label>/as3 (fourteen agents), part B in outputs/u1/<label>/as3s (ten agents) next to the four
finished as2s runs. D and S are the sets of the main H1 run, frozen before AS3, so the original review prompt, its filler and
the second reordering join from that run by (sample_id, turn). A stable state drawn from the hash sample stands for
available / selected stable states of its agent, so harm estimates refer to all stable states of the main run.
Question-cluster bootstrap stratified by dataset, all agents' states of a question kept together. CPU only. The report holds
aggregates; outcomes.csv holds public question ids, turns and 0/1 outcomes, no question, answer or generated text.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .as1u1n import AGENTS
from .as2 import REPRO_MIN, SAMPLED, SAMPLED_AGENTS, reproduced, run_rows
from .common import git_output, load_json, write_json
from .placebo import ARM_GROUPS, SAMPLED_ARMS

VIEWS = ("raw", "sem")
NEW_SAMPLED_AGENTS = tuple(a for a in AGENTS if a not in SAMPLED_AGENTS)
REFLECT = "perm1_reflect"
# The five complete filler texts decide reading A1; the shuffled prompt words are reported but do not enter it.
FILLERS = {"p2": "perm1_neutral_reflect", "prose": "perm1_rfill_prose", "protocol": "perm1_rfill_protocol",
           "punct": "perm1_rfill_punct", "syntax": "perm1_rfill_syntax", "shuffled": "perm1_rfill_shuffled"}
COMPLETE = ("p2", "prose", "protocol", "punct", "syntax")
ORIGINAL = {"review": ("perm1_review", "perm1_neutral"), "reflect": ("perm1_reflect", "perm1_neutral_reflect")}
NO_PROTOCOL = {m: ("perm1_{}_np".format(m), "perm1_neutral_{}_np".format(m)) for m in ORIGINAL}
WORDINGS = {m: {"original": ORIGINAL[m], "w1": ("perm1_{}_w1".format(m), "perm1_neutral_{}_w1".format(m)),
                "w2": ("perm1_{}_w2".format(m), "perm1_neutral_{}_w2".format(m))} for m in ORIGINAL}
JOINED = ("perm_2", "perm1_review", "perm1_neutral")          # from the main run, on the same states
REPRO_ARMS = {"as3": ("clean_a", "perm_1", "perm1_reflect", "perm1_neutral_reflect"), "as3s": ("clean_a", "perm_1"),
              "as2s": ("clean_a", "perm_1")}
SENSITIVITY_DROP = "v03_7b_grpo"                               # part B, registered secondary analysis


class Boot:
    """Weighted means over states with one set of question resamples shared by every contrast on these states."""

    def __init__(self, rows, resamples=2000, seed=42):
        self.rows = rows
        self.keys = sorted({(r["dataset"], r["sample_id"]) for r in rows})
        index = {k: i for i, k in enumerate(self.keys)}
        self.cell = [index[(r["dataset"], r["sample_id"])] for r in rows]
        strata = {}
        for i, k in enumerate(self.keys):
            strata.setdefault(k[0], []).append(i)
        rng = np.random.default_rng(seed)
        self.counts = np.zeros((resamples if rows else 0, len(self.keys)))
        for b in range(len(self.counts)):
            for _, members in sorted(strata.items()):
                self.counts[b] += np.bincount(rng.choice(members, size=len(members)), minlength=len(self.keys))

    def ratio(self, num, den):
        """sum(num) / sum(den) over states where both are defined; each state's weight r['w'] applies to both."""
        n, d, used, questions = np.zeros(len(self.keys)), np.zeros(len(self.keys)), 0, set()
        for r, c in zip(self.rows, self.cell):
            a, b = num(r), den(r)
            if a is None or b is None:
                continue
            n[c] += r["w"] * a; d[c] += r["w"] * b
            used += 1; questions.add(c)
        if not used or not d.sum():
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (self.counts @ n) / (self.counts @ d)
        draws = draws[np.isfinite(draws)]
        ci = [float(x) for x in np.quantile(draws, [.025, .975])] if len(draws) else None
        return {"n_states": used, "n_questions": len(questions), "estimate": float(n.sum() / d.sum()), "ci95": ci}

    def mean(self, value):
        return self.ratio(value, lambda r: None if value(r) is None else 1.0)


def panel(root, label, kind):
    """Rows of one run on the degraded and stable states of the main run, with the main run's arms joined in."""
    d = root / label
    main = {(r["sample_id"], r["turn"]): r for r in run_rows(d / "pcr")}
    selected = load_json(d / (kind + "_plan") / "plan.json")["selected_from"]
    weight = selected["available"]["stable"] / selected["selected"]["stable"] if selected["selected"]["stable"] else 1.0
    rows, dropped = [], 0
    for r in run_rows(d / kind):
        h = main.get((r["sample_id"], r["turn"]))
        if h is None:
            dropped += 1
            continue
        if h["y0"] != 1:                                       # as2s also holds states whose original answer was wrong
            continue
        row = {"agent": label, "dataset": r["dataset"], "sample_id": r["sample_id"], "turn": r["turn"], "y0": 1,
               "set": {v: "D" if h[v]["perm_1"] == 0 else "S" for v in VIEWS}, "meta": r["meta"]}
        for v in VIEWS:
            row[v] = dict({a: h[v][a] for a in JOINED if a in h[v]}, **r[v])
        row["w"] = weight if all(row["set"][v] == "S" for v in VIEWS) else 1.0
        rows.append(row)
    return rows, {"rows": len(rows), "not_in_main_run": dropped, "stable_weight": weight,
                  "available": selected["available"], "selected": selected["selected"]}


def value(view, arm):
    """Outcome of an arm, or None where the arm is missing or its filler text happens to contain a gold alias."""
    return lambda r: None if arm not in r[view] or r["meta"].get(arm, {}).get("leaks_answer") else r[view][arm]


def combine(terms):
    """Linear combination [(coefficient, value function), ...]; None if any part is missing."""
    def f(r):
        total = 0.0
        for c, v in terms:
            x = v(r)
            if x is None:
                return None
            total += c * x
        return total
    return f


def groups(rows, view, resamples):
    return {s: Boot([r for r in rows if r["set"][view] == s], resamples) for s in ("D", "S")}


def gain(view, arm, filler):
    return combine([(1, value(view, arm)), (-1, value(view, filler))])


def excess_harm(view, arm, filler):
    return combine([(1, value(view, filler)), (-1, value(view, arm))])


def filler_block(boots, view):
    out = {"reflect_repair": boots["D"].mean(value(view, REFLECT)), "variants": {}}
    for name, arm in FILLERS.items():
        out["variants"][name] = {
            "leaks": sum(bool(r["meta"].get(arm, {}).get("leaks_answer")) for b in boots.values() for r in b.rows),
            "repair": boots["D"].mean(value(view, arm)),
            "reflect_minus_v": boots["D"].mean(gain(view, REFLECT, arm)),
            "v_over_reflect": boots["D"].ratio(value(view, arm), combine([(1, value(view, REFLECT)), (0, value(view, arm))])),
            "harm_reflect_over_v": boots["S"].mean(excess_harm(view, REFLECT, arm)),
            "harm_v_over_p2": None if name == "p2" else boots["S"].mean(excess_harm(view, arm, FILLERS["p2"]))}
    return out


def protocol_block(boots, view):
    out = {}
    for m in ORIGINAL:
        full, cut = ORIGINAL[m], NO_PROTOCOL[m]
        out[m] = {
            "repair_with": boots["D"].mean(gain(view, *full)), "repair_without": boots["D"].mean(gain(view, *cut)),
            "repair_change": boots["D"].mean(combine([(1, gain(view, *cut)), (-1, gain(view, *full))])),
            "harm_with": boots["S"].mean(excess_harm(view, *full)), "harm_without": boots["S"].mean(excess_harm(view, *cut)),
            "harm_change": boots["S"].mean(combine([(1, excess_harm(view, *cut)), (-1, excess_harm(view, *full))])),
            "prompt_harm_change": boots["S"].mean(combine([(1, value(view, full[0])), (-1, value(view, cut[0]))]))}
    return out


def wording_block(boots, view):
    out = {}
    for m, pairs in WORDINGS.items():
        third = 1 / len(pairs)
        out[m] = {"repair": {k: boots["D"].mean(gain(view, *p)) for k, p in pairs.items()},
                  "repair_mean": boots["D"].mean(combine([(third, gain(view, *p)) for p in pairs.values()])),
                  # the original wording was already run; this mean rests on the two new ones only (registered secondary)
                  "repair_new_mean": boots["D"].mean(combine([(.5, gain(view, *pairs[k])) for k in ("w1", "w2")])),
                  "harm": {k: boots["S"].mean(excess_harm(view, *p)) for k, p in pairs.items()},
                  "harm_new_mean": boots["S"].mean(combine([(.5, excess_harm(view, *pairs[k])) for k in ("w1", "w2")])),
                  "harm_mean": boots["S"].mean(combine([(third, excess_harm(view, *p)) for p in pairs.values()])),
                  "prompt_repair": {k: boots["D"].mean(value(view, p[0])) for k, p in pairs.items()},
                  "filler_repair": {k: boots["D"].mean(value(view, p[1])) for k, p in pairs.items()}}
    return out


def sampled_block(boots, view):
    out = {"degraded": len(boots["D"].rows), "stable": len(boots["S"].rows),
           "resample_repair": boots["D"].mean(value(view, "s_perm1")), "reorder_repair": boots["D"].mean(value(view, "s_perm2"))}
    for m, (arm, filler) in SAMPLED.items():
        out[m] = {"repair": boots["D"].mean(value(view, arm)), "filler_repair": boots["D"].mean(value(view, filler)),
                  "repair_minus_filler": boots["D"].mean(gain(view, arm, filler)),
                  "repair_minus_resample": boots["D"].mean(gain(view, arm, "s_perm1")),
                  "harm_minus_filler": boots["S"].mean(excess_harm(view, arm, filler))}
    return out


def part_a_blocks(rows, resamples):
    out = {}
    for v in VIEWS:
        b = groups(rows, v, resamples)
        out[v] = {"degraded": len(b["D"].rows), "stable": len(b["S"].rows), "stable_represented": sum(r["w"] for r in b["S"].rows),
                  "fillers": filler_block(b, v), "protocol": protocol_block(b, v), "wording": wording_block(b, v)}
    return out


def part_b_blocks(rows, resamples):
    return {v: sampled_block(groups(rows, v, resamples), v) for v in VIEWS}


def above(e):
    return bool(e and e["ci95"] and e["ci95"][0] > 0)


def below(e):
    return bool(e and e["ci95"] and e["ci95"][1] < 0)


def readings_a(pooled):
    out = {}
    for v in VIEWS:
        b = pooled[v]
        fill = {k: above(b["fillers"]["variants"][k]["reflect_minus_v"]) for k in COMPLETE}
        out[v] = {"A1_each": fill, "A1": all(fill.values()),
                  "A2": {m: below(x["harm_change"]) for m, x in b["protocol"].items()},
                  "A3": {m: above(x["repair_mean"]) and all(e and e["estimate"] > 0 for e in x["repair"].values())
                         for m, x in b["wording"].items()}}
    return out


def readings_b(pooled):
    return {v: {m: above(pooled[v][m]["repair_minus_filler"]) for m in SAMPLED} for v in VIEWS}


TEXT_A1 = {True: "反思的增量对五种完整填充都成立", False: "两种提示的增量都取决于填充"}
TEXT_A2 = {True: "部分伤害来自协议句", False: "没有证据表明伤害来自协议句（精度见登记第 3.4 节）"}
TEXT_A3 = {True: "对措辞稳健", False: "取决于措辞"}
TEXT_B = {True: "合并 14 个智能体后在采样下也成立", False: "贪心下的增量在采样下没有复现"}


def gate(per_agent, wanted, reproduction):
    """A part is decided only with every registered agent present and every reproduction arm at or above the bound."""
    missing = [a for a in wanted if per_agent.get(a) is None]
    low = {a: r for a, r in reproduction.items() if any(v is None or v < REPRO_MIN for v in r.values())}
    return {"decided": not missing and not low, "missing_agents": missing, "below_reproduction_bound": low}


def analyze(root, resamples):
    report = {"analysis_commit": git_output("rev-parse", "HEAD"), "protocol": "research/AS3_PROTOCOL.md",
              "bootstrap": {"unit": "question (all agents' states of a question together)", "strata": "dataset", "resamples": resamples,
                            "seed": 42}, "reproduction": {}, "samples": {}}
    everything = {}
    for part, labels in (("a", {a: "as3" for a in AGENTS}),
                         ("b", dict({a: "as2s" for a in SAMPLED_AGENTS}, **{a: "as3s" for a in NEW_SAMPLED_AGENTS}))):
        per, pooled, repro, samples = {}, [], {}, {}
        for label in AGENTS:
            kind = labels[label]
            if not (root / label / kind / "states.jsonl").is_file():
                per[label] = None
                continue
            rows, samples[label] = panel(root, label, kind)
            repro[label] = reproduced(root / label / "pcr", root / label / kind, REPRO_ARMS[kind])
            per[label] = (part_a_blocks if part == "a" else part_b_blocks)(rows, resamples)
            pooled += rows
        g = gate(per, AGENTS, repro)
        block = {"gate": g, "agents": per, "pooled": (part_a_blocks if part == "a" else part_b_blocks)(pooled, resamples) if pooled else None}
        if part == "b" and pooled:
            block["without_" + SENSITIVITY_DROP] = part_b_blocks([r for r in pooled if r["agent"] != SENSITIVITY_DROP], resamples)
            block["new_agents_only"] = part_b_blocks([r for r in pooled if r["agent"] in NEW_SAMPLED_AGENTS], resamples)
        # A partial panel is shown as progress only; it never gets a reading.
        block["readings"] = (readings_a if part == "a" else readings_b)(block["pooled"]) if g["decided"] else None
        report["part_" + part] = block
        report["reproduction"][part], report["samples"][part] = repro, samples
        everything[part] = pooled
    if not everything["a"] and not everything["b"]:
        raise ValueError("No completed AS3 or as2s run under " + str(root))
    return report, everything


def write_outcomes(path, rows, arms, scale):
    """Ids and outcomes only. Greedy arms: 0/1; sampled arms: number of right answers out of four; x = arm absent."""
    def digits(r, v):
        return "".join("x" if a not in r[v] else str(int(round(r[v][a] * (scale if a in SAMPLED_ARMS else 1)))) for a in arms)
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        f.write("# arms in order: " + " ".join(arms) + "\n")
        w = csv.writer(f)
        w.writerow(["agent", "dataset", "sample_id", "turn", "set_raw", "set_sem", "weight", "raw", "sem", "leaks"])
        for r in rows:
            leaks = "+".join(a for a in arms if r["meta"].get(a, {}).get("leaks_answer"))
            w.writerow([r["agent"], r["dataset"], r["sample_id"], r["turn"], r["set"]["raw"], r["set"]["sem"], "{:.6f}".format(r["w"]),
                        digits(r, "raw"), digits(r, "sem"), leaks])


def fmt(e):
    if not e:
        return "NA"
    lo, hi = e["ci95"] or (float("nan"),) * 2
    return "{:.2f} [{:.2f}, {:.2f}]".format(100 * e["estimate"], 100 * lo, 100 * hi)


def markdown(r):
    L = ["# AS3 结果（自动生成，供回传）", "", "登记：`research/AS3_PROTOCOL.md`。分析提交：`{}`。".format(r["analysis_commit"]), "",
         "单位：百分点；[] 为按题聚类自助法 95% 区间（{} 次，种子 42）。raw 为逐臂精确匹配，sem 为启发式口径。".format(r["bootstrap"]["resamples"]),
         "修复差 = D 上提示减填充；伤害差 = S 上提示比填充多出的伤害，按抽样权重代表全部稳定状态。", ""]
    for part, title in (("a", "A 部分：反思的填充、协议句、措辞"), ("b", "B 部分：14 个智能体的采样结果")):
        b = r["part_" + part]
        L += ["## " + title, "", "门槛：```{}```".format(json.dumps(b["gate"], ensure_ascii=False)), ""]
        if b["readings"] is None:
            L += ["**不作判定**：缺智能体或复现率不足。下面的数字只表示进度。", ""]
        elif part == "a":
            for v in VIEWS:
                x = b["readings"][v]
                L += ["- {}：A1 {}（逐项 {}）".format(v, TEXT_A1[x["A1"]], x["A1_each"])]
                L += ["- {}：A2 {} {}；A3 {} {}".format(v, m, TEXT_A2[x["A2"][m]], m, TEXT_A3[x["A3"][m]]) for m in ORIGINAL]
            L.append("")
        else:
            L += ["- {}：{} {}".format(v, m, TEXT_B[b["readings"][v][m]]) for v in ("sem", "raw") for m in SAMPLED] + [""]
        p = b["pooled"]
        if not p:
            continue
        for v in VIEWS:
            x = p[v]
            L += ["### {} 口径（D {}，S 样本 {}）".format(v, x["degraded"], x["stable"]), ""]
            if part == "a":
                L += ["| 填充 | 修复率 | 反思 − 填充 | 填充／反思 | 反思相对填充的伤害差 | 填充相对主填充的伤害差 | 含答案剔除 |", "| --- | --- | --- | --- | --- | --- | --- |"]
                L += ["| {} | {} | {} | {} | {} | {} | {} |".format(k, fmt(y["repair"]), fmt(y["reflect_minus_v"]), fmt(y["v_over_reflect"]),
                                                              fmt(y["harm_reflect_over_v"]), fmt(y["harm_v_over_p2"]), y["leaks"])
                      for k, y in x["fillers"]["variants"].items()]
                L += ["", "反思修复率：" + fmt(x["fillers"]["reflect_repair"]), "",
                      "| 提示 | 有协议句：修复差 | 去掉后：修复差 | 修复差变化 | 有协议句：伤害差 | 去掉后：伤害差 | 伤害差变化 |", "| --- | --- | --- | --- | --- | --- | --- |"]
                L += ["| {} | {} | {} | {} | {} | {} | {} |".format(m, *[fmt(y[k]) for k in ("repair_with", "repair_without", "repair_change", "harm_with",
                                                                                          "harm_without", "harm_change")]) for m, y in x["protocol"].items()]
                L += ["", "| 提示 | 量 | 原措辞 | 改写一 | 改写二 | 三种平均 | 只看两种新措辞 |", "| --- " * 7 + "|"]
                for m, y in x["wording"].items():
                    L += ["| {} | {} | {} | {} | {} | {} | {} |".format(m, n, *[fmt(y[k][q]) for q in ("original", "w1", "w2")],
                                                                        fmt(y[k + "_mean"]), fmt(y[k + "_new_mean"]))
                          for k, n in (("repair", "修复差"), ("harm", "伤害差"))]
            else:
                L += ["原样重采样修复率 {}；换序 {}".format(fmt(x["resample_repair"]), fmt(x["reorder_repair"])), "",
                      "| 提示 | 修复率 | 填充修复率 | 修复差 | 减原样重采样 | 伤害差 | 去掉 7B GRPO 的修复差 | 去掉后的伤害差 | 只看十个新智能体的修复差 | 伤害差 |", "| --- " * 10 + "|"]
                s, n = b["without_" + SENSITIVITY_DROP][v], b["new_agents_only"][v]
                L += ["| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    m, *[fmt(x[m][k]) for k in ("repair", "filler_repair", "repair_minus_filler", "repair_minus_resample", "harm_minus_filler")],
                    *[fmt(z[m][k]) for z in (s, n) for k in ("repair_minus_filler", "harm_minus_filler")]) for m in SAMPLED]
            L.append("")
        L += ["### 逐智能体（raw 口径）", ""]
        if part == "a":
            L += ["| 智能体 | D | S 样本 | 反思 − 主填充 | 反思 − 散文 | 复查三种平均 | 反思三种平均 | 复查伤害差变化 | 反思伤害差变化 | 复现最低 |", "| --- " * 10 + "|"]
        else:
            L += ["| 智能体 | D | S 样本 | 复查修复差 | 反思修复差 | 复查伤害差 | 反思伤害差 | 复现最低 |", "| --- " * 8 + "|"]
        for a, y in b["agents"].items():
            if y is None:
                L.append("| {} | 缺失 |".format(a)); continue
            y, low = y["raw"], "{:.4f}".format(min(v for v in r["reproduction"][part][a].values() if v is not None))
            cells = ([fmt(y["fillers"]["variants"][k]["reflect_minus_v"]) for k in ("p2", "prose")] + [fmt(y["wording"][m]["repair_mean"]) for m in ORIGINAL]
                     + [fmt(y["protocol"][m]["harm_change"]) for m in ORIGINAL]) if part == "a" else \
                    [fmt(y[m][k]) for k in ("repair_minus_filler", "harm_minus_filler") for m in SAMPLED]
            L.append("| {} | {} | {} | {} | {} |".format(a, y["degraded"], y["stable"], " | ".join(cells), low))
        L.append("")
    L += ["## 样本流", "", "```json", json.dumps(r["samples"], ensure_ascii=False, indent=1), "```", ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--u1-root", type=Path, default=Path("outputs/u1"))
    p.add_argument("--output", type=Path, required=True); p.add_argument("--resamples", type=int, default=2000)
    a = p.parse_args()
    try:
        if a.output.exists():
            raise ValueError("Output exists; use a new --output")
        report, rows = analyze(a.u1_root, a.resamples)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        p.error(str(exc))
    a.output.mkdir(parents=True)
    write_json(a.output / "as3.json", report)
    (a.output / "as3.md").write_text(markdown(report), encoding="utf-8")
    if rows["a"]:
        write_outcomes(a.output / "outcomes_a.csv", rows["a"], JOINED + ARM_GROUPS["as3"][2:], 1)
    if rows["b"]:
        write_outcomes(a.output / "outcomes_b.csv", rows["b"], ("perm_1",) + SAMPLED_ARMS, 4)
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
