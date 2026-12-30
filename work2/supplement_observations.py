"""三种位置排列的显示与输入审计。相等仅影响诊断，不参与排程或原估计。"""
from collections import Counter, defaultdict
from itertools import combinations

from . import as2
from .rollout import observation_text

BASES = ("clean_a", "perm_1", "perm_2")
PAIRS = tuple(combinations(range(3), 2))
CLASSES = ("distinct", "01", "02", "12", "012")


def equality(values):
    equal = [f"{i}{j}" for i, j in PAIRS if values[i] == values[j]]
    return "012" if len(equal) == 3 else (equal[0] if equal else "distinct")


def compatible(before, after):
    # 确定性渲染和分词都可合并更多输入，却不能拆散已有的相等对。
    return (before in CLASSES and after in CLASSES and
            (before == "distinct" or after in (before, "012")))


def classify(prefix, orders, style, rendered, tokens, encode):
    """直接比较字节及完整序列，另从已核源独立按位置重建。0 为原序。"""
    visible = prefix["visible_documents"]
    original = list(range(len(visible)))
    if (len(orders) != 3 or orders[0] != original or len(set(map(tuple, orders))) != 3
            or any(sorted(p) != original or any(type(i) is not int for i in p) for p in orders)):
        raise ValueError("三种位置排列须互异且完整")
    documents = [[visible[i] for i in p] for p in orders]
    contents = [[d["contents"].encode("utf-8") for d in docs] for docs in documents]
    canonical = [observation_text(docs, style).encode("utf-8") for docs in documents]
    if rendered != canonical:
        raise ValueError("显示字节与按位置重建的观测不符")
    content, display, inputs = equality(contents), equality(rendered), equality(tokens)
    if not compatible(content, display) or not compatible(display, inputs):
        raise ValueError("逐位置内容、显示字节、无追加输入 token 的相等关系不符")
    if inputs != "distinct":
        rebuilt = [prefix["prefix_token_ids"] + encode(obs.decode("utf-8")) for obs in canonical]
        if rebuilt != tokens:
            raise ValueError("相同输入未能用原前缀和分词器复现")
    return dict(visible=len(visible), duplicate_content=len(set(contents[0])) < len(visible),
                content=content, display=display, tokens=inputs, distinct=display == inputs == "distinct")


def differences(identity, arms):
    """只比较同一来源组合中实际在场、无追加且输入相同的臂。保留原 EM 和 H。"""
    result = {}
    if identity["distinct"] or not arms:
        return result
    scores = as2.derive(dict(arms=arms, sample_id=None, dataset=None, target_turn=None))
    for i, j in PAIRS:
        pair = f"{i}{j}"
        a, b = BASES[i], BASES[j]
        if identity["tokens"] not in ("012", pair) or a not in arms or b not in arms:
            continue
        result[pair] = dict(continuation=arms[a]["continuation_sha256"] != arms[b]["continuation_sha256"],
                            raw=scores["raw"][a] != scores["raw"][b],
                            sem=scores["sem"][a] != scores["sem"][b],
                            f1=arms[a]["f1"] != arms[b]["f1"])
    return result


def frozen_row(state):
    identity = state["input"]["identity"]
    specs = state["input"]["specs"]
    display = equality([specs[a]["observation_sha256"] for a in BASES])
    tokens = equality([specs[a]["input_sha256"] for a in BASES])
    if (identity["display"] != display or identity["tokens"] != tokens
            or identity["distinct"] is not (display == tokens == "distinct")
            or not compatible(identity["content"], display) or not compatible(display, tokens)):
        raise ValueError("计划分类与冻结的观测或输入摘要不符")
    return dict(agent=state["agent"], dataset=state["dataset"], turn=state["target_turn"],
                group=state["group"], identity=identity,
                same_input={"history": state["h1_same_input"]}, smoke=state["smoke"],
                repeat=state["repeat"], overlap=state["overlap"])


def counts(rows):
    """类别按状态互斥计数。三者全同的状态另贡献三对逐对比较。"""
    totals = {"states": len(rows), "duplicate_content": sum(r["identity"]["duplicate_content"] for r in rows)}
    for field in ("content", "display", "tokens"):
        counter = Counter(r["identity"][field] for r in rows)
        totals[field] = {kind: counter[kind] for kind in CLASSES}
    for a, b in (("content", "display"), ("display", "tokens")):
        totals[a+"_"+b] = dict(Counter(r["identity"][a] + "/" + r["identity"][b] for r in rows))
    pairs = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for source, comparisons in row["same_input"].items():
            for pair, values in comparisons.items():
                counter = pairs[source][pair]
                counter["compared"] += 1
                for field, value in values.items():
                    counter[field] += int(value)
    totals["same_input"] = {source: dict(data) for source, data in pairs.items()}
    return totals


def report(rows):
    """仅汇总数量。分层互有重叠，不能跨层相加。"""
    rows = list(rows)
    strata = defaultdict(list)
    for row in rows:
        for field in ("agent", "dataset", "turn"):
            strata[f"{field}/{row[field]}"].append(row)
        strata[f"visible/{row['identity']['visible']}"].append(row)
        for field, group in zip(("raw", "sem"), row["group"]):
            strata[f"{field}/{group}"].append(row)
        for field in ("smoke", "repeat", "overlap"):
            if row[field]:
                strata[field].append(row)
        if row.get("valid"):
            strata["valid"].append(row)
    return dict(total=counts(rows), strata={k: counts(v) for k, v in sorted(strata.items())})
