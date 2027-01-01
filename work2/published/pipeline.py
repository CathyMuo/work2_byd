"""固定计划、逐父和逐臂检查点、不可跨计划续跑。"""
import time

from .common import bind, digest, need, read, write
from .metrics import summarize
from .replay import ARMS, OPTIONAL, branch, initial


def seal(path, key, result):
    envelope = {"key": key, "result": result}
    bind(path, {**envelope, "checksum": digest(envelope)})


def restore(path, key):
    value = read(path)
    checksum = value.pop("checksum", None)
    need(checksum == digest(value) and value.get("key") == key, "断点损坏或与计划不符")
    return value["result"]


def run(root, plan, engine, total, requested, pilot, *, audit_only=False):
    plan_id = digest(plan)
    records, errors = [], []
    optional_errors = []
    rows = root / "rows"
    items = plan["items"][:total]
    need(len(items) == total, "输入题量不足")
    allowed = {f"{i:04d}" for i in range(len(plan["items"]))}
    if rows.exists():
        need(all(p.name in allowed and p.is_dir() and not p.is_symlink() for p in rows.iterdir()),
             "存在未绑定的题目录")
    for i, item in enumerate(items):
        dest = rows / f"{i:04d}"
        key = [plan_id, i, item["_id"]]
        parent_file = dest / "parent.json"
        if dest.exists():
            need(all((p.name.startswith(".partial-") or p.name in
                      {"parent.json", *(a+".json" for a in ARMS+OPTIONAL)}) and not p.is_symlink()
                     for p in dest.iterdir()), "未知断点文件")
        if parent_file.exists():
            p = restore(parent_file, key)
        else:
            need(not any(dest.glob("*.json")), "孤立分支")
            if audit_only:
                continue
            start = time.monotonic()
            try:
                p = initial(engine, item, plan_id)
            except Exception as exc:
                errors.append({"index": i, "step": "parent", "error": type(exc).__name__})
                write(root / "errors.json", errors)
                if len(errors) >= 3:
                    break
                continue
            p["wall_seconds"] = time.monotonic()-start
            seal(parent_file, key, p)
        need(p["plan"] == plan_id and p["task"] == item["_id"], "父记录不符")
        if p["fork"]:
            r, n = p["inputs"]["R"], p["inputs"]["N"]
            need(len(r) > len(n), "空臂校验失败")
            if "F" in p["inputs"]:
                need(len(p["inputs"]["F"]) == len(r) and r != p["inputs"]["F"], "填充核验失败")
        arms = {}
        for a in ARMS + OPTIONAL:
            path = dest / (a+".json")
            if not p["fork"] or (a == "F" and a not in p["inputs"]):
                need(not path.exists(), "意外分支")
                continue
            arm_key = key + [digest(p), a]
            if path.exists():
                result = restore(path, arm_key)
            elif audit_only or a not in requested:
                continue
            else:
                start = time.monotonic()
                try:
                    result = branch(engine, item, p, a)
                except Exception as exc:
                    target = optional_errors if a == "O" else errors
                    target.append({"index": i, "step": a, "error": type(exc).__name__})
                    write(root / "errors.json", errors)
                    continue
                result["wall_seconds"] = time.monotonic()-start
                seal(path, arm_key, result)
            need(result["parent"] == p["key"] and result["arm"] == a and
                 type(result["score"]["em"]) is int and result["score"]["em"] in (0, 1) and
                 1 <= len(result["trace"]) <= p["budget"], "分支归属或结果不合法")
            if a not in "UO":
                need(result["trace"][0]["ids"] == p["inputs"][a], "分支实际输入不一致")
            arms[a] = result
        records.append((p, arms))
        if len(errors) >= 3:
            break
    metrics = summarize(records, total, pilot)
    missing = metrics["missing"]
    complete = not errors and len(records) == total and not any(
        missing.get(a, 0) - (missing.get("no_exact_filler", 0) if a == "F" else 0) for a in ARMS)
    if not audit_only:
        write(root / "errors.json", errors + optional_errors)
    synthetic = plan["mode"] == "synthetic"
    return {"mode": plan["mode"], "scope": "pilot" if pilot else "full", "plan": plan_id,
            "commit": plan["commit"], "asset_identity": plan["assets"], "registration": plan["registration"],
            "complete": complete, "errors": len(errors), "optional_errors": len(optional_errors),
            "eligible_for_review": complete and metrics["coverage_gate"] and not pilot and not synthetic,
            "metrics": metrics}
