"""Read-only CPU summaries of finished H1 / AS2 / ReSeek runs.

Run from the repository root:  python scripts/summarize_strata_fourway.py
Writes one new file: outputs/paper/strata_fourway/collected.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESAMPLES, SEED = 2000, 42
PER_AGENT = ("v03_3b_grpo", "v03_7b_grpo")


def stratum(row):
    """Stable under the semantic view: 'double' if also stable under raw EM, else 'transferred' (EM-degraded)."""
    if row["y0"] != 1 or row["sem"].get("perm_1") != 1:
        return None
    return "double" if row["raw"].get("perm_1") == 1 else "transferred"


def weighted(rows, value, weight, resamples=RESAMPLES, seed=SEED):
    """Weighted mean with a question-cluster bootstrap stratified by dataset."""
    cells = {}
    for r in rows:
        c = cells.setdefault((r["dataset"], r["sample_id"]), [0.0, 0.0])
        w = weight(r)
        c[0] += w * value(r)
        c[1] += w
    if not cells:
        return {"n_states": 0, "n_questions": 0, "estimate": None, "ci95": None}
    keys = sorted(cells)
    num, den = np.array([cells[k][0] for k in keys]), np.array([cells[k][1] for k in keys])
    strata = {}
    for i, k in enumerate(keys):
        strata.setdefault(k[0], []).append(i)
    rng, draws = np.random.default_rng(seed), []
    for _ in range(resamples):
        idx = np.concatenate([rng.choice(v, size=len(v)) for _, v in sorted(strata.items())])
        draws.append(num[idx].sum() / den[idx].sum())
    return {"n_states": len(rows), "n_questions": len(keys), "estimate": float(num.sum() / den.sum()),
            "ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


def quantities(variants, graded):
    """name -> (arms needed, state value, arm whose answer-leak flag excludes the state)."""
    def diff(a, b):
        return (a, b), lambda r: r["sem"][a] - r["sem"][b]

    out = {"review 相对 P2 的额外损害": diff("perm1_neutral", "perm1_review") + (None,)}
    for name, arm in variants.items():
        out["对照 {} 相对 P2 的额外损害".format(name)] = diff("perm1_neutral", arm) + (arm,)
    out["观测块内部：review 额外损害"] = diff("perm1_neutral_inobs", "perm1_review_inobs") + (None,)
    inside = lambda r: r["sem"]["perm1_neutral_inobs"] - r["sem"]["perm1_review_inobs"]
    after = lambda r: r["sem"]["perm1_neutral"] - r["sem"]["perm1_review"]
    four = ("perm1_neutral_inobs", "perm1_review_inobs", "perm1_neutral", "perm1_review")
    out["观测块之后（同一批状态）：review 额外损害"] = (four, after, None)
    out["额外损害：内部减之后"] = (four, lambda r: inside(r) - after(r), None)
    out["review 臂：之后减内部的损害"] = diff("perm1_review_inobs", "perm1_review") + (None,)
    out["填充臂：之后减内部的损害"] = diff("perm1_neutral_inobs", "perm1_neutral") + (None,)
    for name, (arm, filler) in graded.items():
        out["分级对照 {} 相对其填充的额外损害".format(name)] = diff(filler, arm) + (None,)
    return out


def eligible(rows, arms, leak_arm):
    return [r for r in rows if all(a in r["sem"] for a in arms)
            and not (leak_arm and r["meta"].get(leak_arm, {}).get("leaks_answer"))]


def strata_table(rows, weights, variants, graded):
    """rows: semantic-stable states with r['agent'] and r['stratum']; weights: agent -> weight of a double-stable state."""
    w = lambda r: weights[r["agent"]] if r["stratum"] == "double" else 1.0
    one = lambda r: 1.0
    out = {}
    for name, (arms, value, leak_arm) in quantities(variants, graded).items():
        have = eligible(rows, arms, leak_arm)
        out[name] = {"现用混合样本（不加权）": weighted(have, value, one),
                     "双稳定层": weighted([r for r in have if r["stratum"] == "double"], value, one),
                     "转入层": weighted([r for r in have if r["stratum"] == "transferred"], value, one),
                     "按全部 S 重加权": weighted(have, value, w)}
    return out


def strata_part(root):
    from work2 import as2
    from work2.as1u1n import AGENTS
    rows, weights, counts = [], {}, []
    for label in AGENTS:
        base = root / "outputs/u1" / label
        if not (base / "as2/states.jsonl").is_file():
            counts.append("| {} | 缺 as2 运行 | | | | |".format(label))
            continue
        sel = json.loads((base / "as2_plan/plan.json").read_text(encoding="utf-8"))["selected_from"]
        available, selected = sel["available"]["stable"], sel["selected"]["stable"]
        weights[label] = available / selected if selected else 1.0
        stable = [dict(r, agent=label, stratum=stratum(r)) for r in as2.run_rows(base / "as2") if stratum(r)]
        n = {k: sum(r["stratum"] == k for r in stable) for k in ("double", "transferred")}
        counts.append("| {} | {} | {} | {} | {} | {:.4f} |".format(label, available, selected, n["double"], n["transferred"], weights[label]))
        rows += stable
    total = sum(weights[r["agent"]] if r["stratum"] == "double" else 1.0 for r in rows)
    out = ["口径：启发式（sem）。单位为比例（不是百分点）。", "",
           "| 智能体 | 双稳定层总数 available | 计划抽取 selected | 实得双稳定 | 实得转入 | 双稳定状态权重 |",
           "| --- | --- | --- | --- | --- | --- |"] + counts
    out += ["", "样本状态数：{}；加权后总数：{:.1f}".format(len(rows), total), ""]
    out += ["### 合并（全部智能体）", "```json", json.dumps(strata_table(rows, weights, as2.VARIANTS, as2.GRADED), ensure_ascii=False, indent=1), "```"]
    for label in PER_AGENT:
        sub = [r for r in rows if r["agent"] == label]
        if not sub:
            continue
        full = strata_table(sub, weights, as2.VARIANTS, as2.GRADED)
        keep = {k: v for k, v in full.items() if "内部" in k or "之后" in k}
        out += ["", "### " + label + "（插入位置）", "```json", json.dumps(keep, ensure_ascii=False, indent=1), "```"]
    return out


def fourway_part(root):
    from work2.as1u1n import AGENTS
    from work2.review_cpu import fourway, h1_rows
    rows = h1_rows(root / "outputs/u1", AGENTS)
    out = ["states：{}；智能体数：{}".format(len(rows), len({r["agent"] for r in rows}))]
    for view in ("raw", "sem"):
        out += ["", "### {} 口径".format(view), "```json", json.dumps(fourway(rows, RESAMPLES, view), ensure_ascii=False, indent=1), "```"]
    return out


def forced_search_part(root):
    """Share of draws in which each ReSeek arm issued at least one further search."""
    files = sorted((root / "outputs/u2").glob("reseek*/records.jsonl"))
    if not files:
        return ["未找到 outputs/u2/reseek*/records.jsonl"]
    out = []
    for path in files:
        groups = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                for state in json.loads(line)["states"]:
                    for arm, data in state["arms"].items():
                        g = groups.setdefault((str(state["source_judge"]), arm), [0, 0])
                        g[0] += len(data["extra_searches"])
                        g[1] += sum(x > 0 for x in data["extra_searches"])
        out += ["来源：" + path.relative_to(root).as_posix(), "",
                "| 源轨迹判断 | 分支 | 续写次数 | 之后又检索的次数 | 比例 |", "| --- | --- | --- | --- | --- |"]
        for (judge, arm), (n, searched) in sorted(groups.items()):
            out.append("| {} | {} | {} | {} | {:.4f} |".format(judge, arm, n, searched, searched / n if n else 0))
    return out


def build(root):
    parts = [("C1 稳定状态样本分层与重加权", strata_part), ("C2 提示与对照的逐例四格（两种口径）", fourway_part),
             ("C3 ReSeek 各分支之后是否又检索", forced_search_part)]
    out = ["# 分层与四格汇总（脚本自动生成）"]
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
    target = root / "outputs/paper/strata_fourway/collected.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build(root), encoding="utf-8")
    print("written:", target.relative_to(root).as_posix())


if __name__ == "__main__":
    main()
