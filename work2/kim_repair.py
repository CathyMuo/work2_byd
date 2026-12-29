"""复算 Kim (2026) 表 7 的同一失败程序重试对照。"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile


DOI = "10.6084/m9.figshare.33386944.v1"
SHA256 = "65bcbbf3c34d4700f05e31d9509bbc0b22825a6c037178184582adfb3f40214a"
SIZE = 13298384
MEMBER = "replication_package/data/refined/canonical/rq2_candidate_condition_outcomes.csv"
FAMILY = "feedback_after_no_code_change"
FEEDBACK = "rq2b_no_code_change_feedback"
RETRY = "rq2b_repeated_revise"
IDENTITY = ("model_id", "benchmark_id", "task_id", "initial_status",
            "actual_status", "initial_no_code_change_relation")
REQUIRED = {*IDENTITY, "candidate_id", "comparison_family", "condition_id",
            "repair", "input_tokens"}


def read_pairs(file):
    rows = csv.DictReader(file)
    fields = rows.fieldnames or ()
    if len(set(fields)) != len(fields) or not REQUIRED.issubset(fields):
        raise ValueError("结果表的列名重复或缺少配对字段")
    pairs = {}
    for r in rows:
        if None in r or any(r[field] is None for field in REQUIRED):
            raise ValueError("结果表有缺列或多列的记录")
        if r["comparison_family"] != FAMILY:
            continue
        key, condition = r["candidate_id"], r["condition_id"]
        if not key or condition not in (FEEDBACK, RETRY):
            raise ValueError("缺候选键或存在未知重试臂")
        pair = pairs.setdefault(key, {})
        if condition in pair:
            raise ValueError(f"同一候选的重试臂重复：{key}")
        pair[condition] = r

    for key, pair in pairs.items():
        if pair.keys() != {FEEDBACK, RETRY}:
            raise ValueError(f"重试臂不齐：{key}")
        a, b = pair[FEEDBACK], pair[RETRY]
        if (any(not a[field] for field in ("model_id", "benchmark_id", "task_id"))
                or any(a[field] != b[field] for field in IDENTITY)):
            raise ValueError(f"两臂初始候选元数据不一致：{key}")
        if a["initial_status"] != a["actual_status"] or a["initial_status"] not in {"PASS", "FAIL"}:
            raise ValueError(f"初始状态不能匹配：{key}")
        yield a, b


def summarize(counts):
    n = counts["initial_fail"]
    with_feedback = counts["both"] + counts["feedback_only"]
    retry = counts["both"] + counts["retry_only"]
    if not n or n != with_feedback + counts["retry_only"] + counts["neither"]:
        raise ValueError("初错分母与联合结果不符")
    return {
        "initial_fail": n,
        "repaired_with_feedback": with_feedback,
        "repaired_with_retry": retry,
        "both": counts["both"],
        "feedback_only": counts["feedback_only"],
        "retry_only": counts["retry_only"],
        "neither": counts["neither"],
        "repair_with_feedback_pct": 100 * with_feedback / n,
        "repair_with_retry_pct": 100 * retry / n,
        "delta_pp": 100 * (with_feedback - retry) / n,
        "relative_reduction_pct": 100 * retry / with_feedback if with_feedback else None,
        "input_token_difference": {
            "mean": counts["delta_tokens"] / n,
            "min": counts["min_delta"],
            "max": counts["max_delta"],
            "equal_pairs": counts["same_tokens"],
        },
    }


def exact_paired_randomization(task_deltas):
    distribution = Counter({0: 1})
    nonzero = 0
    for delta in task_deltas.values():
        if not delta:
            continue
        nonzero += 1
        next_counts = Counter()
        for value, count in distribution.items():
            next_counts[value + delta] += count
            next_counts[value - delta] += count
        distribution = next_counts
    observed = abs(sum(task_deltas.values()))
    extreme = sum(n for value, n in distribution.items() if abs(value) >= observed)
    assignments = 2**nonzero
    return {"task_clusters": len(task_deltas), "nonzero_clusters": nonzero,
            "extreme_assignments": extreme, "assignments": assignments,
            "two_sided_p": extreme / assignments}


def score(file):
    by_model = {}
    cohort = Counter()
    overall = Counter()
    task_deltas = Counter()
    for a, b in read_pairs(file):
        initial = a["initial_status"]
        cohort[initial] += 1
        if initial != "FAIL":
            continue
        a_repair, b_repair = a["repair"], b["repair"]
        if {a_repair, b_repair} - {"true", "false"}:
            raise ValueError("初错重试有缺失或未知测试结果")
        task_deltas[a["benchmark_id"], a["task_id"]] += (a_repair == "true") - (b_repair == "true")
        outcome = {
            ("true", "true"): "both",
            ("true", "false"): "feedback_only",
            ("false", "true"): "retry_only",
            ("false", "false"): "neither",
        }[a_repair, b_repair]
        a_tokens, b_tokens = int(a["input_tokens"]), int(b["input_tokens"])
        if a_tokens <= 0 or b_tokens <= 0:
            raise ValueError("输入 token 数无效")
        diff = a_tokens - b_tokens
        model = by_model.setdefault(a["model_id"], Counter())
        for counts in (overall, model):
            counts["min_delta"] = min(counts.get("min_delta", diff), diff)
            counts["max_delta"] = max(counts.get("max_delta", diff), diff)
            counts.update(initial_fail=1, delta_tokens=diff, same_tokens=int(diff == 0))
            counts[outcome] += 1
    if cohort != {"PASS": 4001, "FAIL": 1780} or len(by_model) != 6:
        raise ValueError(f"作者发布版的队列或模型数不符：{dict(cohort)}")
    return {
        "cohort": dict(cohort),
        "overall": summarize(overall),
        "task_paired_randomization": exact_paired_randomization(task_deltas),
        "models": {key: summarize(counts) for key, counts in sorted(by_model.items())},
    }


def audit(path):
    with path.open("rb") as source:
        data = source.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("作者 v1 归档长度或 SHA-256 不符")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        matching = [m for m in tar if m.name == MEMBER]
        if len(matching) != 1 or not matching[0].isfile():
            raise ValueError("缺少唯一的普通结果表")
        with io.TextIOWrapper(tar.extractfile(matching[0]), encoding="utf-8", newline="") as source:
            return {"doi": DOI, "archive_sha256": SHA256, **score(source)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="作者 v1 replication_package.tar.gz")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.archive), ensure_ascii=False, indent=2))
    except (ValueError, OSError, EOFError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
