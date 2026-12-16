"""Read-only export of per-state binary outcomes of the main panel, for independent recomputation at home.

Run from the repository root:  python scripts/export_state_outcomes.py
Writes (new files only) outputs/paper/state_outcomes/outcomes.csv and summary.md.
The CSV holds ids and 0/1 outcomes only: no question, answer or generated text.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ARMS = ("perm_1", "perm_2", "perm1_review", "perm1_neutral", "perm1_reflect", "perm1_neutral_reflect")
HEADER = ["agent", "dataset", "sample_id", "turn", "y0", "raw", "sem"]


def bits(values, arms=ARMS):
    """One character per arm in `arms` order: 0/1, or x when the arm is absent. Outcomes are 0/1 in these greedy runs."""
    out = []
    for a in arms:
        v = values.get(a)
        out.append("x" if v is None else str(int(round(v))) if v in (0, 1, 0.0, 1.0) else "?")
    return "".join(out)


def export_rows(rows):
    return [[r["agent"], r["dataset"], r["sample_id"], r["turn"], int(r["y0"]), bits(r["raw"]), bits(r["sem"])] for r in rows]


def read_back(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def headline(rows):
    """Point estimates from the exported file alone (no intervals): the same quantities the paper's main panel reports."""
    out = {}
    for view in ("raw", "sem"):
        idx = lambda arm: ARMS.index(arm)
        val = lambda r, arm: r[view][idx(arm)]
        used = [r for r in rows if "x" not in r[view] and "?" not in r[view]]
        deg = [r for r in used if r["y0"] == "1" and val(r, "perm_1") == "0"]
        stab = [r for r in used if r["y0"] == "1" and val(r, "perm_1") == "1"]
        rate = lambda g, arm: (sum(val(r, arm) == "1" for r in g) / len(g)) if g else None
        out[view] = {"states_with_all_arms": len(used), "degraded": len(deg), "stable": len(stab),
                     "P1_repair": rate(deg, "perm_2"), "review_repair": rate(deg, "perm1_review"), "review_filler_repair": rate(deg, "perm1_neutral"),
                     "reflect_repair": rate(deg, "perm1_reflect"), "reflect_filler_repair": rate(deg, "perm1_neutral_reflect")}
    return out


def build(root):
    from work2.as1u1n import AGENTS
    from work2.review_cpu import h1_rows
    rows = h1_rows(root / "outputs/u1", AGENTS)
    return export_rows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    root = Path(parser.parse_args().root).resolve()
    out_dir = root / "outputs/paper/state_outcomes"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = build(root)
    path = out_dir / "outcomes.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("# arm order in raw and sem: " + " ".join(ARMS) + "; 1 = correct, 0 = wrong, x = arm absent\n")
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(table)
    back = read_back(path)
    per_agent = {}
    for r in back:
        per_agent[r["agent"]] = per_agent.get(r["agent"], 0) + 1
    h = headline(back)
    lines = ["# 逐状态结果导出（脚本自动生成）", "", "文件：outputs/paper/state_outcomes/outcomes.csv", "行数：{}".format(len(back)),
             "sha256：{}".format(hashlib.sha256(path.read_bytes()).hexdigest()), "", "| 智能体 | 行数 |", "| --- | --- |"]
    lines += ["| {} | {} |".format(a, n) for a, n in per_agent.items()]
    lines += ["", "## 由导出文件重算的点估计（比例）", "", "```json", __import__("json").dumps(h, ensure_ascii=False, indent=1), "```"]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written:", path.relative_to(root).as_posix(), "rows", len(back))


if __name__ == "__main__":
    main()
