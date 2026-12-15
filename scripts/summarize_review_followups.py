"""Read-only CPU summaries of finished H1 / five-order / MR-Search runs.

Run from the repository root:  python scripts/summarize_review_followups.py
Writes one new file: outputs/paper/review_followups/collected.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESAMPLES, SEED = 2000, 42
FOUR = ("perm_2", "perm_3", "perm_4", "perm_5")


def _clusters(rows):
    keys = sorted({(r["dataset"], r["sample_id"]) for r in rows})
    index = {k: i for i, k in enumerate(keys)}
    strata = {}
    for i, k in enumerate(keys):
        strata.setdefault(k[0], []).append(i)
    return keys, index, strata


def _draws(strata, resamples, seed):
    rng = np.random.default_rng(seed)
    return [np.concatenate([rng.choice(v, size=len(v)) for _, v in sorted(strata.items())]) for _ in range(resamples)]


def boot_mean(rows, value, resamples=RESAMPLES, seed=SEED):
    """Mean of value(row); whole-question resampling stratified by dataset."""
    if not rows:
        return {"n_states": 0, "n_questions": 0, "estimate": None, "ci95": None}
    keys, index, strata = _clusters(rows)
    num, cnt = np.zeros(len(keys)), np.zeros(len(keys))
    for r in rows:
        i = index[(r["dataset"], r["sample_id"])]
        num[i] += value(r)
        cnt[i] += 1
    stats = [num[d].sum() / cnt[d].sum() for d in _draws(strata, resamples, seed)]
    return {"n_states": len(rows), "n_questions": len(keys), "estimate": float(num.sum() / cnt.sum()),
            "ci95": [float(x) for x in np.percentile(stats, [2.5, 97.5])]}


def boot_group_diff(rows, value, group, resamples=RESAMPLES, seed=SEED):
    """Mean of value over rows with group(row) True minus mean over the others, same question resampling."""
    a = [r for r in rows if group(r)]
    b = [r for r in rows if not group(r)]
    if not a or not b:
        return {"estimate": None, "ci95": None}
    keys, index, strata = _clusters(rows)
    sums = np.zeros((2, len(keys)))
    cnts = np.zeros((2, len(keys)))
    for r in rows:
        g, i = (0 if group(r) else 1), index[(r["dataset"], r["sample_id"])]
        sums[g, i] += value(r)
        cnts[g, i] += 1
    point = sums[0].sum() / cnts[0].sum() - sums[1].sum() / cnts[1].sum()
    stats = []
    for d in _draws(strata, resamples, seed):
        if cnts[0][d].sum() and cnts[1][d].sum():
            stats.append(sums[0][d].sum() / cnts[0][d].sum() - sums[1][d].sum() / cnts[1][d].sum())
    return {"estimate": float(point), "ci95": [float(x) for x in np.percentile(stats, [2.5, 97.5])]}


def js(obj):
    return ["```json", json.dumps(obj, ensure_ascii=False, indent=1), "```"]


def redraw_table(joined, view):
    """joined: rows with five-order outcomes ('o') and prompt arms ('p'), degraded under `view` only."""
    one = lambda f: (lambda r: f(r))
    out = {"退化状态数": len(joined)}
    out["P1（perm_2，论文所用）修复率"] = boot_mean(joined, one(lambda r: r["o"]["perm_2"]))
    out["另四种顺序的均值（不放回，perm_2–perm_5）"] = boot_mean(joined, one(lambda r: sum(r["o"][a] for a in FOUR) / 4))
    out["允许重复抽到原失败顺序的均值（perm_1–perm_5，perm_1 恒为 0）"] = boot_mean(joined, one(lambda r: sum(r["o"][a] for a in ("perm_1",) + FOUR) / 5))
    out["四次换序都失败的比例"] = boot_mean(joined, one(lambda r: float(all(r["o"][a] == 0 for a in FOUR))))
    for name, (arm, filler) in {"review": ("perm1_review", "perm1_neutral"), "reflect": ("perm1_reflect", "perm1_neutral_reflect")}.items():
        have = [r for r in joined if arm in r["p"] and filler in r["p"]]
        out[name] = {
            "提示修复率": boot_mean(have, one(lambda r, a=arm: r["p"][a])),
            "提示 − P1": boot_mean(have, one(lambda r, a=arm: r["p"][a] - r["o"]["perm_2"])),
            "提示 − 另四种均值": boot_mean(have, one(lambda r, a=arm: r["p"][a] - sum(r["o"][x] for x in FOUR) / 4)),
            "提示 − 允许重复的均值": boot_mean(have, one(lambda r, a=arm: r["p"][a] - sum(r["o"][x] for x in ("perm_1",) + FOUR) / 5))}
        never = [r for r in have if all(r["o"][a] == 0 for a in FOUR)]
        out[name]["四次换序都失败的状态上"] = {
            "提示修复率": boot_mean(never, one(lambda r, a=arm: r["p"][a])),
            "填充修复率": boot_mean(never, one(lambda r, f=filler: r["p"][f])),
            "提示 − 填充": boot_mean(never, one(lambda r, a=arm, f=filler: r["p"][a] - r["p"][f]))}
    return out


def redraw_part(root):
    from work2 import as2
    from work2.paper_h1 import agent_rows
    out = []
    for view in ("sem", "raw"):
        joined, labels = [], []
        from work2.as1u1n import AGENTS
        for label in AGENTS:
            base = root / "outputs/u1" / label
            if not (base / "as2l/states.jsonl").is_file():
                continue
            five = {(r["sample_id"], r["turn"]): r for r in as2.run_rows(base / "as2l")}
            pcr = {(r["sample_id"], r["turn"]): r for r in agent_rows(base / "pcr")}
            labels.append(label)
            for key, f in five.items():
                p = pcr.get(key)
                if f["y0"] == 1 and f[view]["perm_1"] == 0 and p and all(a in f[view] for a in FOUR):
                    joined.append({"dataset": f["dataset"], "sample_id": f["sample_id"], "agent": label,
                                   "o": {a: f[view][a] for a in ("perm_1",) + FOUR}, "p": p[view]})
        out += ["### {} 口径（有五顺序记录的智能体：{}）".format(view, "、".join(labels) or "无")]
        out += js(redraw_table(joined, view)) if joined else ["无可用状态"]
    return out


def reflect_strata_part(root):
    from work2.as1u1n import AGENTS
    from work2.review_cpu import METHODS, h1_rows
    rows = h1_rows(root / "outputs/u1", AGENTS)
    deg = [dict(r, stratum="H 仍退化" if r["sem"]["perm_1"] == 0 else "边界（EM 退化而 H 稳定）")
           for r in rows if r["y0"] == 1 and r["raw"]["perm_1"] == 0]
    out = ["逐臂 EM 口径；退化状态 {} 个（其中边界 {}）。".format(len(deg), sum(r["stratum"].startswith("边界") for r in deg))]
    for name, (arm, filler) in METHODS.items():
        net = lambda r, a=arm, f=filler: r["raw"][a] - r["raw"][f]
        table = {}
        for st in sorted({r["stratum"] for r in deg}):
            sub = [r for r in deg if r["stratum"] == st]
            cells = {"都修复": 0, "仅提示": 0, "仅填充": 0, "都未修复": 0}
            for r in sub:
                m, o = r["raw"][arm], r["raw"][filler]
                cells["都修复" if m == 1 and o == 1 else "仅提示" if m == 1 else "仅填充" if o == 1 else "都未修复"] += 1
            table[st] = {"四格": cells, "净增例数（仅提示−仅填充）": cells["仅提示"] - cells["仅填充"], "提示−填充": boot_mean(sub, net)}
        table["两层之差（边界−H 仍退化）"] = boot_group_diff(deg, net, lambda r: r["stratum"].startswith("边界"))
        out += ["", "### " + name] + js(table)
        by_agent, by_type = {}, {}
        for r in deg:
            if r["stratum"].startswith("边界"):
                for key, bucket in ((r["agent"], by_agent), (r["answer_type"], by_type)):
                    bucket.setdefault(key, [0, 0])
                    bucket[key][0] += 1
                    bucket[key][1] += int(net(r))
        out += ["边界层按智能体（状态数, 净增例数）：" + json.dumps(by_agent, ensure_ascii=False),
                "边界层按答案类型（状态数, 净增例数）：" + json.dumps(by_type, ensure_ascii=False)]
    per_agent = {}
    for label in AGENTS:
        sub = [r for r in rows if r["agent"] == label and r["y0"] == 1 and r["raw"]["perm_1"] == 0]
        per_agent[label] = {"D": len(sub)}
        for name, (arm, filler) in METHODS.items():
            per_agent[label][name + " 内容效应（提示−填充）"] = boot_mean(sub, lambda r, a=arm, f=filler: r["raw"][a] - r["raw"][f])
    out += ["", "### 逐智能体 EM 内容效应（供按训练配方等权汇总）"] + js(per_agent)
    return out


def mrsearch_part(root):
    from work2.u2_analysis import analyze
    dirs = sorted(p for p in (root / "outputs/u2").glob("mr*_v03_*") if (p / "run_manifest.json").is_file())
    if not dirs:
        return ["未找到 outputs/u2/mr*_v03_*"]
    out = []
    for d in dirs:
        r = analyze(d, RESAMPLES)
        keep = {"fidelity": {k: r["fidelity"][k] for k in ("questions", "ep1_format_fail", "ep2_answered_rate", "passes")}, "sets": {}}
        for name in ("all", "S_right", "S_wrong"):
            s = r["sets"][name]
            keep["sets"][name] = {k: s.get(k) for k in ("n_questions", "reflect_minus_reask", "reflect_minus_neutral", "reflect_minus_fresh")}
            keep["sets"][name]["net_vs_episode1"] = s["net_vs_episode1"]
        out += ["### " + d.name + "（" + str(r.get("protocol")) + "）"] + js(keep)
    return out


def build(root):
    parts = [("E1 换序基线与四次换序都失败的状态", redraw_part), ("E2 EM 下两层退化状态的提示净增", reflect_strata_part),
             ("E3 MR-Search 门槛与相对再问一次的配对区间", mrsearch_part)]
    out = ["# 复审二后续汇总（脚本自动生成）"]
    for title, fn in parts:
        out += ["", "## " + title, ""]
        try:
            out += fn(root)
        except Exception as error:  # report and continue with the other parts
            out.append("抽取失败：{}: {}".format(type(error).__name__, str(error).replace(str(root), ".")))
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    root = Path(parser.parse_args().root).resolve()
    target = root / "outputs/paper/review_followups/collected.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build(root), encoding="utf-8")
    print("written:", target.relative_to(root).as_posix())


if __name__ == "__main__":
    main()
