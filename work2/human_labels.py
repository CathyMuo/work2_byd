"""Read the finished two-person blind labels of 180 answers.

The files were written by hand-off code outside this repository, so field names are detected from candidate lists; a field that
cannot be found is reported with the names that are present, and can be given with a mapping such as {"answer": "candidate"}.
A labeller who saved an item twice counts with the last entry. Labels and texts stay local; callers print counts only.
"""
import csv
import json
from pathlib import Path

from .metrics import answer_scores, gold_list
from .pcr_analysis import flip_kind

FIELDS = {
    "id": ("item_id", "id", "blind_id", "uid", "item", "key", "编号"),
    "question": ("question", "题干", "问题"),
    "gold": ("gold", "gold_answer", "gold_answers", "gold_aliases", "aliases", "golds", "标准答案", "金标"),
    "answer": ("answer", "candidate_answer", "candidate", "response", "arm_answer", "final_answer", "待判答案", "答案"),
    "label": ("label", "judgment", "judgement", "decision", "verdict", "human_label", "判定", "标签"),
    "layer": ("layer", "stratum", "sampling_layer", "group", "层"),
    "agent": ("agent", "label_name", "checkpoint", "agent_label", "model"),
    "sample_id": ("sample_id", "question_id", "qid"),
    "turn": ("turn", "target_turn"),
    "arm": ("arm", "branch"),
    "run": ("run", "kind", "run_kind", "source_run"),
    "raw": ("raw", "raw_em", "em", "arm_em"),
    "sem": ("sem", "sem_em", "heuristic")}
LABELS = {"correct": ("correct", "1", "true", "yes", "right", "对", "正确"), "incorrect": ("incorrect", "0", "false", "no", "wrong", "错", "错误"),
          "uncertain": ("uncertain", "unsure", "2", "?", "无法判断", "不确定")}


def read_table(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict):                                 # {"items": [...]} or {id: label / record}
        lists = [v for v in data.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
        return [dict(v, id=k) if isinstance(v, dict) else {"id": k, "label": v} for k, v in data.items()]
    return data


def field(rows, name, mapping, path, required=True):
    present = set().union(*(set(r) for r in rows)) if rows else set()
    wanted = (mapping[name],) if name in mapping else FIELDS[name]
    hit = next((c for c in wanted if c in present), None)
    if hit is None and required:
        raise ValueError("{} 里找不到字段“{}”；现有字段：{}。请用 --fields 指定，例如 '{{\"{}\": \"实际字段名\"}}'".format(
            Path(path).name, name, sorted(present), name))
    return hit


def normalize_label(value):
    text = str(value).strip().casefold()
    for label, words in LABELS.items():
        if text in words:
            return label
    raise ValueError("无法识别的人工标签：{!r}".format(value))


def load(items_path, label_paths, key_path=None, mapping=None):
    """One record per labelled answer: question, gold aliases, answer, raw EM, the two labels, and the key's fields if given."""
    mapping = mapping or {}
    if len(label_paths) != 2:
        raise ValueError("需要两位标注者各一份标签文件")
    items = read_table(items_path)
    ident, names = field(items, "id", mapping, items_path), {k: field(items, k, mapping, items_path) for k in ("question", "gold", "answer")}
    out = {}
    for r in items:
        gold = r[names["gold"]]
        if isinstance(gold, str) and gold.strip().startswith("["):
            gold = json.loads(gold)
        out[str(r[ident])] = {"id": str(r[ident]), "question": r[names["question"]], "gold": gold_list(gold), "answer": r[names["answer"]] or "", "labels": [None, None]}
    for i, path in enumerate(label_paths):
        rows = read_table(path)
        a, b = field(rows, "id", mapping, path), field(rows, "label", mapping, path)
        for r in rows:                                         # last entry wins
            if str(r[a]) in out and r[b] not in (None, ""):
                out[str(r[a])]["labels"][i] = normalize_label(r[b])
    if key_path:
        rows = read_table(key_path)
        a = field(rows, "id", mapping, key_path)
        found = {k: field(rows, k, mapping, key_path, required=False) for k in ("layer", "agent", "sample_id", "turn", "arm", "run", "raw", "sem")}
        for r in rows:
            if str(r[a]) in out:
                out[str(r[a])].update({k: r[f] for k, f in found.items() if f is not None})
    for r in out.values():
        r["em"] = answer_scores(r["answer"], r["gold"])["em"]
        both = set(r["labels"])
        r["consensus"] = r["labels"][0] if len(both) == 1 and r["labels"][0] in ("correct", "incorrect") else None
    return list(out.values())


def attach_heuristic(records, lookup):
    """Heuristic label of each record: from the key if present, else recomputed from its state. lookup(record) -> state or None."""
    for r in records:
        if r.get("sem") not in (None, ""):
            r["sem"] = int(float(r["sem"]))
            continue
        s = lookup(r)
        if s is None:
            r["sem"] = None
            continue
        clean = s["arms"]["clean_a"]
        r["sem"] = clean["em"] if flip_kind(clean["final_answer"], clean["em"], r["answer"], r["em"]) == "format" else r["em"]
    return records


def direction(r):
    """EM and heuristic of one labelled answer: relaxed (EM 0, H 1), lowered (EM 1, H 0) or same."""
    if r.get("sem") is None:
        return "unknown"
    return {(0, 1): "relaxed", (1, 0): "lowered"}.get((r["em"], r["sem"]), "same")


def state_lookup(root):
    """Find the replayed state behind a key record in outputs/u1/<agent>/<run>/states.jsonl; files are read once."""
    from .datasets import read_rows
    cache = {}

    def states(agent, run):
        if (agent, run) not in cache:
            path = Path(root) / str(agent) / run / "states.jsonl"
            cache[(agent, run)] = {(s["sample_id"], int(s["target_turn"])): s for s in read_rows(path)} if path.is_file() else {}
        return cache[(agent, run)]

    def lookup(r):
        if any(r.get(k) in (None, "") for k in ("agent", "sample_id", "turn")):
            return None
        for run in ([r["run"]] if r.get("run") in ("pcr", "pcr_e") else ["pcr", "pcr_e"]):
            s = states(r["agent"], run).get((r["sample_id"], int(r["turn"])))
            if s is not None:
                return s
        return None
    return lookup
