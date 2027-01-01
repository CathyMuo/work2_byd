"""CUADebug 表 3、4 的边际计数与可选同父终局。无模拟器调用。"""
from collections import Counter

from .common import digest, hex_id, need, pct, read, sha

SOURCE = "https://aclanthology.org/2026.findings-emnlp.530.pdf#page=6"
TABLES = {"root_before": (20, 43), "continue_51": (18, 37)}
N = 144
FILES = {"parents.json", "outcomes.json", "evidence.json"}
PROOFS = {"population", "cut_policy", "snapshot", "model", "history_prompt",
          "full_prompt", "score_rule", "branch_provenance"}
RERUN = {"osworld_image", "virtualization", "restore_test", "execution_entry",
         "bedrock_access", "model_revision", "permissions"}


def rates(c, r, n):
    return {"n": n, "control_success": c, "full_success": r, "control_pct": pct(c, n),
            "full_pct": pct(r, n), "delta_pp": pct(r-c, n), "control_over_full_pct": pct(c, r)}


def tables():
    return {"kind": "published_margins", "source": SOURCE, "paired": False, "harm": None,
            "tables": {k: dict(rates(c, r, N), common_success_bounds=[max(0, c+r-N), min(c, r)],
                               observed_marginal_denominator=N, paired_missing=None)
                       for k, (c, r) in TABLES.items()}}


def gate(path=None):
    # 目前上游只证实转换轨迹，不能把路径存在当成环境可恢复。
    checks = {}
    if path:
        obj = read(path)
        need(isinstance(obj, dict) and set(obj) <= RERUN, "未知重跑凭证种类")
        for key, fingerprint in obj.items():
            need(hex_id(fingerprint), "重跑凭证须为证据文件摘要")
            checks[key] = fingerprint
    return {"state": "blocked", "launcher": None, "reported_only": sorted(checks),
            "missing": sorted(RERUN - checks.keys()), "reason": "未核到作者恢复与执行入口，不能启动"}


def assess(parents, outcomes, kind):
    """本项目接收格式。完整纳入清单先于分支，缺失保留在 144 的分母。"""
    roster, scores, ids = {}, {}, set()
    need(isinstance(parents, list) and isinstance(outcomes, list), "清单和终局必须为数组")
    for p in parents:
        need(set(p) == {"cut", "task", "attempt", "step", "snapshot", "prefix", "initial"},
             "父记录字段不符")
        need(p["cut"] in TABLES and p["initial"] is False and
             all(hex_id(p[x]) for x in ("snapshot", "prefix", "attempt", "task")), "父记录不符")
        need(type(p["step"]) is int and p["step"] >= 0 and
             (p["cut"] != "continue_51" or p["step"] == 51), "切点错误")
        key = (p["cut"], p["task"])
        need(key not in ids, "同切点重复题")
        ids.add(key)
        roster[digest(p)] = p
    need(roster, "空清单")
    cuts = {p["cut"] for p in parents}
    groups = {cut: {k for k, p in roster.items() if p["cut"] == cut} for cut in sorted(cuts)}
    need(all(len(keys) == N for keys in groups.values()), "每个提交切点必须给完整 144 父键")
    if len(groups) == 2:
        need(len({(p["task"], p["attempt"]) for p in parents}) == N, "两切点初败队列不一致")
    for row in outcomes:
        need(set(row) == {"parent", "arm", "success", "input", "terminal"}, "终局字段不符")
        key, arm = row["parent"], row["arm"]
        need(key in roster and arm in ("control", "full"), "无对应父键或未知分支")
        need(type(row["success"]) is bool and hex_id(row["input"]) and hex_id(row["terminal"]),
             "终局或输入摘要不合格")
        need((key, arm) not in scores, "重复分支")
        scores[key, arm] = row["success"]
    res = {}
    for cut, keys in groups.items():
        common = [k for k in keys if (k, "control") in scores and (k, "full") in scores]
        cells = Counter((scores[k, "control"], scores[k, "full"]) for k in common)
        present = {a: [scores[k, a] for k in keys if (k, a) in scores] for a in ("control", "full")}
        c, r = (sum(present[a]) for a in ("control", "full"))
        complete = len(common) == N
        res[cut] = dict(
            rates(cells[1, 1]+cells[1, 0], cells[1, 1]+cells[0, 1], len(common)),
            expected=N, paired_coverage_pct=pct(len(common), N), missing_pairs=N-len(common),
            observed={a: {"present": len(v), "missing": N-len(v), "success": sum(v)}
                      for a, v in present.items()},
            both=cells[1, 1], neither=cells[0, 0], full_only=cells[0, 1], control_only=cells[1, 0],
            delta_bounds_pp=[pct(r-c-(N-len(present["control"])), N),
                             pct(r-c+(N-len(present["full"])), N)],
            matches_published_counts=(c, r) == TABLES[cut] if complete and kind == "author" else None)
    return res


def receive(folder):
    need(folder.is_dir() and not folder.is_symlink(), "分支包目录缺失")
    need({p.name for p in folder.iterdir()} == FILES | {"manifest.json"}, "分支包文件白名单不符")
    info = read(folder / "manifest.json")
    need(set(info) == {"schema", "kind", "files"} and info["schema"] in {"work2.cua.v1", "work2.cua.extension.v1"} and
         info["kind"] in {"author", "factory", "synthetic"}, "接收清单不合法")
    need(set(info["files"]) == FILES, "缺分支包清单项")
    data = {}
    for name in FILES:
        path = folder / name
        data[name] = read(path)
        need(sha(path) == info["files"][name], "分支包摘要不一致")
    evidence = data["evidence.json"]
    required = PROOFS | (RERUN if info["kind"] == "factory" else set())
    need(set(evidence) == required and all(hex_id(x) for x in evidence.values()), "缺必要来源证明摘要")
    if info["schema"] == "work2.cua.extension.v1":
        need(info["kind"] != "author", "三臂扩展不可当作者原表")
        return {"declared_source": info["kind"], "provenance": "requires_independent_review",
                "packet": digest(info), "harm": None, "length_matched": True,
                "cuts": extension(data["parents.json"], data["outcomes.json"])}
    return {"declared_source": info["kind"], "provenance": "requires_independent_review",
            "packet": digest(info), "harm": None, "length_matched": False,
            "cuts": assess(data["parents.json"], data["outcomes.json"], info["kind"])}


def extension(parents, outcomes):
    """新三臂的审计合同，独立于作者两臂，不以行号联结。"""
    # 复用相同父键和队列约束，仅在同一切点内比较。
    assess(parents, [], "factory")
    roster = {digest(p): p for p in parents}
    fields = {"parent", "arm", "input", "terminal", "success", "tokens", "budget",
              "visual_policy", "protocol", "decoder", "restored_snapshot", "history"}
    indexed = {}
    for row in outcomes:
        need(set(row) == fields, "三臂接收字段不齐")
        key, arm = row["parent"], row["arm"]
        need(key in roster and arm in ("R", "N", "F") and (key, arm) not in indexed, "分支键不合格")
        need(row["history"] == roster[key]["prefix"] and
             row["restored_snapshot"] == roster[key]["snapshot"], "未对齐历史或快照")
        need(all(hex_id(row[k]) for k in ("input", "terminal", "visual_policy", "protocol", "decoder"))
             and type(row["success"]) is bool and all(type(row[k]) is int and row[k] > 0
             for k in ("tokens", "budget")), "三臂元数据不符")
        indexed[key, arm] = row
    result = {}
    for cut in sorted({p["cut"] for p in parents}):
        keys = [k for k, p in roster.items() if p["cut"] == cut]
        common = []
        for k in keys:
            arms = {a: indexed[k, a] for a in "RNF" if (k, a) in indexed}
            need(all(len({row[f] for row in arms.values()}) <= 1 for f in
                     ("budget", "visual_policy", "protocol", "decoder")), "环境或预算不同")
            need(len({v["input"] for v in arms.values()}) == len(arms), "输入摘要重复")
            if "R" in arms and "F" in arms:
                need(arms["R"]["tokens"] == arms["F"]["tokens"], "完整输入不等长")
            if len(arms) == 3:
                need(arms["N"]["tokens"] < arms["R"]["tokens"], "空插槽计数不符")
                common.append(k)
        counts = {a: sum(indexed[k, a]["success"] for k in common) for a in "RNF"}
        result[cut] = {"complete": len(common), "expected": N, "missing": N-len(common),
                       "missing_by_arm": {a: sum((k, a) not in indexed for k in keys) for a in "RNF"},
                       "success": counts, "repair_pct": {a: pct(n, len(common)) for a, n in counts.items()},
                       "delta_pp": {a: pct(counts["R"]-counts[a], len(common)) for a in "NF"}}
    return result
