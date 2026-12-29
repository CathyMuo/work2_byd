"""离线复算 Olausson 等的 HumanEval。只读取发布的测试结局。"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tarfile

COMMIT = "fcda7a193a732d89fc1f610074c719682228fbc4"
SOURCE = f"https://github.com/theoxo/self-repair/blob/{COMMIT}/paper/data/humaneval/humaneval-data.tar.bz2"
SHA256 = "3c06d3c11166d3f5e08341721004de6bb3201bfb0c8e53b2154c49609f669e68"
SIZE = 28384964
TASKS = {f"HumanEval/{i}" for i in range(164)}
# 固定的是发布版数据结构、初错数与覆盖，绝不按效果方向筛选。
# 每题初答条数的直方图、初错数、每个初错的平行修复数。
GROUPS = {
    "chatgpt-humaneval-results-tokens.jsonl": ({40: 83, 50: 81}, 2087, 25),
    "codellama+chatgpt-tokens.jsonl": ({50: 164}, 4287, 10),
    "codellama+gpt4-tokens.jsonl": ({50: 164}, 4287, 10),
    "codellama-humaneval-results-tokens.jsonl": ({50: 164}, 4287, 25),
    "gpt4-humaneval-results-tokens.jsonl": ({50: 164}, 1257, 25),
}


def unique_object(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise ValueError("JSON 字段重复")
        data[k] = v
    return data


def invalid_number(_):
    raise ValueError("非有限数")


def check_sample(x):
    if not isinstance(x, dict) or type(x.get("binary")) is not bool:
        raise ValueError("缺少布尔测试结果")
    if type(x.get("tokens_generated")) is not int or x["tokens_generated"] < 0:
        raise ValueError("无效的生成 token 数")


def score_task(items, k):
    """每条初错等权，枚举次数仅供核对，不能作为独立样本数。"""
    if not isinstance(items, list) or len(items) < 2:
        raise ValueError("同题初答池不足")
    n = len(items)
    passed = []
    for x in items:
        check_sample(x)
        if not isinstance(x.get("fault"), str):
            raise ValueError("缺少初始测试状态")
        passed.append(x["binary"] or x["fault"] == "passed")
    p = sum(passed)
    tokens = sum(x["tokens_generated"] for x in items)
    out = Counter(initial=n, failures=n-p, tasks_with_errors=int(p < n),
                  failure_mass=(n-p)/n)
    for ok, x in zip(passed, items):
        if ok:
            continue
        children = x.get("repairs")
        if not isinstance(children, list) or len(children) != k:
            raise ValueError(f"每个初错须有 {k} 个修复候选")
        for child in children:
            check_sample(child)
        r = int(children[0]["binary"])
        q = p / (n-1)
        out.update(matched=1, repaired=r, expected_resampled=q, children=k,
                   both=r*p, repair_only=r*(n-1-p), resample_only=(1-r)*p,
                   neither=(1-r)*(n-1-p), comparisons=n-1,
                   repair_tokens=children[0]["tokens_generated"],
                   resample_tokens=(tokens-x["tokens_generated"])/(n-1),
                   random_repair_mass=sum(c["binary"] for c in children)/k/n,
                   random_resample_mass=q/n)
    return out


def summarize(z):
    f = z["failures"]
    counts = {key: z[key] for key in ("both", "repair_only", "resample_only", "neither")}
    if f <= 0 or z["matched"] != f or sum(counts.values()) != z["comparisons"]:
        raise ValueError("初错分母、缺失或枚举计数异常")
    r, q = z["repaired"]/f, z["expected_resampled"]/f
    return {
        "initial": z["initial"], "tasks_with_errors": z["tasks_with_errors"],
        "failures": f, "matched": z["matched"], "missing": f-z["matched"],
        "repair_candidates": z["children"], "repaired": z["repaired"],
        "expected_resampled": z["expected_resampled"],
        "repair_pct": 100*r, "resample_pct": 100*q, "delta_pp": 100*(r-q),
        "relative_reduction_pct": 100*q/r if r else None,
        "enumerated_ordered_pairs": counts,
        "extra_tokens_mean": {"repair": z["repair_tokens"]/f, "resample": z["resample_tokens"]/f},
        "task_uniform_sensitivity_pct": {
            "random_repair": 100*z["random_repair_mass"]/z["failure_mass"],
            "resample": 100*z["random_resample_mass"]/z["failure_mass"],
        },
    }


def read_group(lines, spec):
    expected_sizes, failures, k = spec
    sizes, z, seen = Counter(), Counter(), set()
    for i, line in enumerate(lines, 1):
        try:
            item = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object,
                              parse_constant=invalid_number)
            if not isinstance(item, dict) or item.get("task_id") not in TASKS:
                raise ValueError("未知题键")
            task = item["task_id"]
            if task in seen:
                raise ValueError(f"重复题键 {task}")
            seen.add(task)
            samples = item.get("completions")
            z.update(score_task(samples, k))
            sizes[len(samples)] += 1
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {i} 行格式或计数错误，{exc}") from exc
    if seen != TASKS or sizes != expected_sizes or z["failures"] != failures:
        raise ValueError(f"题集或分母不符，实际 {len(seen)} 题，初答分布 {dict(sizes)}，初错 {z['failures']}")
    return dict(tasks=len(seen), initial_histogram=dict(sizes), **summarize(z))


def read_groups(data):
    groups = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|bz2", bufsize=16384) as tar:
        for member in tar:
            name = member.name
            if not member.isfile() or name not in GROUPS or name in groups:
                raise ValueError("非普通文件、未知或重复成员")
            try:
                with tar.extractfile(member) as stream:
                    groups[name] = read_group(stream, GROUPS[name])
            except ValueError as exc:
                raise ValueError(f"{name} {exc}") from exc
    if groups.keys() != GROUPS.keys():
        raise ValueError(f"缺少成员 {sorted(GROUPS.keys() - groups.keys())}")
    return groups


def audit(path):
    # 校验和解析同一份压缩字节，防止重新打开时文件被替换。
    if not path.is_file():
        raise ValueError("须提供本地普通文件")
    with path.open("rb") as f:
        data = f.read(SIZE+1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"作者包大小或 SHA-256 不符，须为 {SIZE} 字节，{SHA256}")
    return {
        "source": SOURCE, "commit": COMMIT, "sha256": SHA256,
        "unit": "每个初错程序等权。首个修复候选对同题排除自身的无放回重抽期望。",
        "limits": "作者已比较独立采样。重抽不保留失败历史，缺等长安慰剂。枚举次数不是独立样本。",
        "groups": read_groups(data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="作者普通版 humaneval-data.tar.bz2")
    args = parser.parse_args()
    try:
        result = audit(args.archive)
    except (ValueError, OSError, EOFError, tarfile.TarError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
