"""聚合只输出计数、点估计和覆盖范围，不输出题目、文本、ID 或路径。"""
from collections import Counter
from .common import pct
from .replay import ARMS


def compare(pairs, total):
    # 严格在同一分母上构造二元差的上下界，包括只有一臂的记录。
    cells = Counter((r, b) for r, b in pairs if None not in (r, b))
    n = sum(cells.values())
    lo = sum((r or 0) - (1 if b is None else b) for r, b in pairs)
    hi = sum((1 if r is None else r) - (b or 0) for r, b in pairs)
    absent = total-len(pairs)
    return {"complete": n, "coverage_pct": pct(n, total), "missing": total-n,
            "both": cells[1, 1], "neither": cells[0, 0], "R_only": cells[1, 0],
            "other_only": cells[0, 1], "delta_pp": pct(cells[1, 0]-cells[0, 1], n),
            "bounds_pp": [pct(lo-absent, total), pct(hi+absent, total)]}


def transition(rows, arm):
    cells = Counter((initial, branches[arm]) for initial, branches in rows)
    wrong = cells[0, 1]+cells[0, 0]
    right = cells[1, 0]+cells[1, 1]
    return {"wrong_right": cells[0, 1], "wrong_wrong": cells[0, 0], "right_wrong": cells[1, 0],
            "right_right": cells[1, 1], "repair_pct": pct(cells[0, 1], wrong),
            "harm_pct": pct(cells[1, 0], right), "net_pp": pct(cells[0, 1]-cells[1, 0], wrong+right)}


def differences(rows):
    results = {}
    for b in "NF":
        groups = {}
        for name, val in (("repair", 0), ("excess_harm", 1), ("net", None)):
            pairs = [(d["R"], d[b]) for initial, d in rows if val is None or initial == val]
            if name == "excess_harm":
                pairs = [(1-x, 1-y) for x, y in pairs]
            groups[name] = compare(pairs, len(pairs))
        results[b] = groups
    return results


def summarize(records, total, pilot):
    all_rows, forks, valid, complete, immediate = [], [], [], [], []
    missing, stops, perf, parsed = Counter(), Counter(), Counter(), Counter()
    order_pairs = []
    scores = {a: [] for a in ARMS}
    for parent, arms in records:
        parsed[parent["parser"]] += 1
        y = parent["initial"]["em"] if parent["initial"] is not None else None
        for record in [parent, *arms.values()]:
            for u in record["usage"]:
                for k in ("input", "output", "seconds"):
                    perf[u["module"] + "_" + k] += u[k]
                perf[u["module"] + "_calls"] += 1
            perf["wall_seconds"] += record.get("wall_seconds", 0)
        if not parent["fork"]:
            all_rows.append({a: y or 0 for a in "RNF"})
            for a in "RNF":
                scores[a].append(parent["initial"] or {"em": 0, "f1": 0})
            continue
        d = {a: arms[a]["score"]["em"] if a in arms else None for a in ARMS}
        all_rows.append(d)
        for a in ARMS:
            if a in arms:
                scores[a].append(arms[a]["score"])
        if "O" in arms:
            order_pairs.append((d["R"], arms["O"]["score"]["em"]))
        forks.append((y, d))
        if "F" not in parent["inputs"]:
            missing["no_exact_filler"] += 1
        for a in ARMS:
            if a not in arms:
                missing[a] += 1
            else:
                stops[a + "_" + arms[a]["stop"]] += 1
                for entry in arms[a]["trace"]:
                    parsed[entry["parser"]] += 1
        if y is not None:
            valid.append((y, d))
            if all(d[a] is not None for a in "RNF"):
                complete.append((y, d))
                immediate.append((y, {a: arms[a]["next"]["em"] for a in "RNF"}))
    strata = {}
    for y, label in ((0, "wrong"), (1, "right"), (None, "unanswered")):
        group = [d for flag, d in forks if flag == y]
        n = sum(all(d[a] is not None for a in "RNF") for d in group)
        strata[label] = {"eligible": len(group), "matched": n, "coverage_pct": pct(n, len(group)),
                         "available_pairs": {a: compare([(d["R"], d[a]) for d in group], len(group))
                                             for a in "NFU"}}
    goals = (2, 2) if pilot else (100, 50)
    covered = (len(records) == total and len(complete) >= 10 and
               all(strata[k]["matched"] >= m and (strata[k]["coverage_pct"] or 0) >= 95
                   for k, m in zip(("wrong", "right"), goals)))
    return {"planned": total, "parents": len(records), "missing_parents": total-len(records),
            "forks": len(forks), "direct": len(records)-len(forks), "missing": dict(missing),
            "parse": dict(parsed), "stops": dict(stops), "strata": strata, "S": len(complete),
            "on_S": {a: transition(complete, a) for a in "RNF"},
            "first_action_on_S": {a: transition(immediate, a) for a in "RNF"},
            "differences_on_S": differences(complete),
            "all_questions": {a: compare([(d["R"], d[a]) for d in all_rows], total) for a in "NF"},
            "restart_separate": transition([(y, d) for y, d in valid if d["U"] is not None], "U"),
            "order_diagnostic": compare(order_pairs, len(forks)) if order_pairs else None,
            "observed_final": {a: {"n": len(v), "em_pct": pct(sum(x["em"] for x in v), len(v)),
                                  "f1_pct": pct(sum(x["f1"] for x in v), len(v))}
                               for a, v in scores.items()},
            "resources": dict(perf), "coverage_gate": covered}
