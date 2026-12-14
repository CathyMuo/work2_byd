"""Read-only collection of values that the paper tables need a recorded source for.

Run from the repository root:  python scripts/collect_paper_provenance.py
Reads finished outputs only. Writes one new file: outputs/paper/provenance/collected.md
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

PUBLIC_BASE, FACTORY_COMMIT = "37bb169", "0f74626"
U2_FILES = ["work2/u2.py", "work2/u2_analysis.py"]
# label -> literal strings to look for in existing markdown reports (hints only, not answers)
SEARCHES = {
    "B1 32B per-agent": [r"10\.2", r"-12\.3", r"-5\.6", r"0\.102\b"],
    "B2 14B GRPO validity": [r"\b0\.484\b", r"\b48\.4\b"],
    "B3 reproduction control": [r"1401", r"1,401", r"0\.17", r"0\.29"],
    "B4 ReSearch-32B natural": [r"1425", r"1,425", r"1429", r"1,429"],
    "B6 ledger": [r"7\.9", r"13\.8", r"7/7", r"3/7"],
}


def rel(path, root):
    return path.relative_to(root).as_posix()


def fillers(root):
    path = root / "outputs/paper/as2/as2.json"
    if not path.is_file():
        return ["未找到 " + rel(path, root)]
    report = json.loads(path.read_text(encoding="utf-8"))
    block = report.get("filler", {})
    out = ["来源：" + rel(path, root), "analysis_commit：{}".format(report.get("analysis_commit")),
           "labels：{}".format(report.get("labels")), "resamples：{}".format(report.get("bootstrap", {}).get("resamples"))]
    pooled = block.get("pooled")
    if not pooled:
        return out + ["该文件没有 filler.pooled"]
    for view in ("sem", "raw"):
        out += ["", "### filler.pooled." + view, "```json", json.dumps(pooled.get(view), ensure_ascii=False, indent=1), "```"]
    return out


def judge_shares(root):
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
                record = json.loads(line)
                em = record["source"]["em"]
                for state in record["states"]:
                    key = (state["source_judge"], int(em))
                    g = groups.setdefault(key, {"states": 0, "draws": 0, "Yes": 0, "No": 0, "absent": 0})
                    g["states"] += 1
                    for value in state["stage_a_judge"]:
                        g["draws"] += 1
                        g[value] = g.get(value, 0) + 1
        out += ["来源：" + rel(path, root), "", "| 源轨迹判断 | 源轨迹最终 EM | 状态数 | 采样次数 | 采样为 Yes | 采样为 No | 无判断 |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for (judge, em), g in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
            out.append("| {} | {} | {} | {} | {} | {} | {} |".format(judge, em, g["states"], g["draws"], g["Yes"], g["No"], g["absent"]))
    return out


def git(root, *args):
    done = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout.strip()


def factory_commit(root):
    code, _ = git(root, "cat-file", "-e", FACTORY_COMMIT + "^{commit}")
    if code:
        return ["本仓库没有提交 {}。请在当时运行 U2 的那份工作副本里执行本脚本，或注明该提交已不可得。".format(FACTORY_COMMIT)]
    _, head = git(root, "show", "-s", "--format=%h %ad %s", "--date=iso", FACTORY_COMMIT)
    _, stat = git(root, "diff", "--stat", PUBLIC_BASE, FACTORY_COMMIT, "--", *U2_FILES)
    _, diff = git(root, "diff", PUBLIC_BASE, FACTORY_COMMIT, "--", *U2_FILES)
    out = ["提交：" + head, "", "相对 {} 的改动（只看 {}）：".format(PUBLIC_BASE, "、".join(U2_FILES))]
    if not diff:
        return out + ["两个文件没有差异。"]
    return out + ["```", stat, "```", "```diff", diff, "```"]


def candidates(root, limit=12):
    reports = sorted(p for p in (root / "outputs").rglob("*.md") if "provenance" not in p.parts)
    out = ["扫描到 {} 个 outputs 下的 md 报告。下面只是线索行，同一数字可能属于别的实验，须看上下文确认。".format(len(reports))]
    for name, patterns in SEARCHES.items():
        regex, hits = re.compile("|".join(patterns)), []
        for path in reports:
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    hits.append("{}:{}: {}".format(rel(path, root), number, line.strip()[:200]))
        out += ["", "### " + name, "```"] + (hits[:limit] or ["无匹配"]) + (["（共 {} 行，只列前 {}）".format(len(hits), limit)] if len(hits) > limit else []) + ["```"]
    return out


def build(root):
    parts = [("A1 填充变体逐行状态数", fillers), ("A2 ReSeek 重采样判断分布", judge_shares),
             ("A3 厂内运行提交 " + FACTORY_COMMIT, factory_commit), ("线索行（供 B 节摘录）", candidates)]
    out = ["# 来源核对：脚本自动抽取部分"]
    for title, fn in parts:
        out += ["", "## " + title, ""]
        try:
            out += fn(root)
        except Exception as error:  # report and continue with the other parts
            out.append("抽取失败：{}: {}".format(type(error).__name__, error))
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    root = Path(parser.parse_args().root).resolve()
    target = root / "outputs/paper/provenance/collected.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build(root), encoding="utf-8")
    print("written:", rel(target, root))


if __name__ == "__main__":
    main()
