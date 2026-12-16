"""Token lengths of the rendered MR-Search episode-2 user turns (reflect, re-ask, content-free), from finished runs.

Run from the repository root:  python scripts/report_mrsearch_turn_lengths.py --tokenizer <Qwen2.5 checkpoint directory>
Reads outputs/u2/mr*_v03_*/run_manifest.json (field user_turns). Writes outputs/paper/mrsearch_turn_lengths/report.md.
Encoding matches the runs: tokenizer.encode(text) without special tokens. CPU only.
"""
import argparse
import json
from pathlib import Path


def lengths(turns, encode):
    return {arm: len(encode(text)) for arm, text in turns.items()}


def diffs(n):
    return {"neutral_minus_reflect": n["neutral"] - n["reflect"], "reask_minus_reflect": n["reask"] - n["reflect"]}


def build(root, tokenizer_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    out = ["# MR-Search 用户轮次的实际 token 长度（脚本自动生成）", ""]
    runs = sorted(p for p in (root / "outputs/u2").glob("mr*_v03_*") if (p / "run_manifest.json").is_file())
    if not runs:
        return "\n".join(out + ["未找到 outputs/u2/mr*_v03_*"]) + "\n"
    for run in runs:
        manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
        turns = manifest.get("user_turns")
        if not turns:
            out += ["## " + run.name, "run_manifest.json 没有 user_turns 字段", ""]
            continue
        n = lengths(turns, encode)
        out += ["## " + run.name, "", "| 轮次 | token 数 | 字符数 |", "| --- | --- | --- |"]
        out += ["| {} | {} | {} |".format(a, n[a], len(turns[a])) for a in ("reflect", "reask", "neutral") if a in turns]
        out += ["", "差值：" + json.dumps(diffs(n), ensure_ascii=False), "登记容差：±2 token", ""]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--tokenizer", required=True, help="local Qwen2.5 checkpoint directory (tokenizer files); the 3B and 7B tokenizers are identical")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    target = root / "outputs/paper/mrsearch_turn_lengths/report.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build(root, Path(args.tokenizer)), encoding="utf-8")
    print("written:", target.relative_to(root).as_posix())


if __name__ == "__main__":
    main()
