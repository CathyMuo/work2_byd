"""一题一父。父记录落盘后，才允许生成四臂。"""
import ast
import copy
import json
import re
import random

from .assets import CFG
from .common import Blocked, digest, need, unique

ARMS = "RNFU"
OPTIONAL = "O"
HEADER = "2. **### Unverified Claim Identification**:\n"
SUFFIX = "\n\n3. **### Structured Output**:"
POOL = (
    "The cloth lay on the bench near the wall.",
    "A small boat was at rest beside a wooden dock.",
    "The cup stood on a shelf by the door.",
    "There was a lamp on a desk in the room.",
    "A patch of grass grew along the edge of a path.",
)


def action(raw):
    """兼容 fenced JSON 和简单 Python 字面量，禁止求值任意表达式。"""
    text = raw.split("### Structured Output")[-1]
    blocks = re.findall(r"[\x60]{3}json\s*(\{[^\x60]*\})", text, re.S) or re.findall(r"\{.*?\}", text, re.S)
    if not blocks:
        return None, None, "invalid"
    block = blocks[-1]
    try:
        try:
            obj = json.loads(block, object_pairs_hook=unique)
            parser = "json"
        except json.JSONDecodeError:
            tree = ast.parse(re.sub(r" //.*", "", block).strip(), mode="eval").body
            if not isinstance(tree, ast.Dict):
                return None, None, "invalid"
            def literal(node):
                if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, type(None)):
                    return node.value
                if isinstance(node, ast.Name) and node.id == "null":
                    return None
                if isinstance(node, ast.List):
                    return [literal(x) for x in node.elts]
                raise ValueError
            obj = unique((literal(k), literal(v)) for k, v in zip(tree.keys, tree.values))
            parser = "literal"
        need(isinstance(obj, dict) and "predicted_answer" in obj, "结构错误")
        query = obj.get("query", obj.get("generated_query", obj.get("generated_queries")))
        if isinstance(query, list):
            query = query[0] if query else None
        answer = obj.get("predicted_answer")
        need(query is None or isinstance(query, str), "查询格式")
        need(answer is None or type(answer) in (str, float, int), "答案格式")
        query = None if not query or query.strip() in ("", "None") else query
        answer = None if answer is None or str(answer).strip() in ("", "None") else str(answer)
        return query, answer, parser
    except (Blocked, ValueError, TypeError, SyntaxError, RecursionError):
        return None, None, "invalid"


def protected(text, item):
    words = re.findall("[a-z0-9]+", text.lower())
    question = set(re.findall("[a-z0-9]+", item["question"].lower()))
    gold = re.findall("[a-z0-9]+", item["answer"].lower())
    return (any(w in question for w in words if len(w) > 3) or
            bool(gold and (" " + " ".join(gold) + " ") in (" " + " ".join(words) + " ")))


def match(engine, messages, item, key):
    """原槽后缀保留，按完整输入匹配，禁止见到任何分支输出。"""
    before, sep, tail = messages[-1]["content"].rpartition(HEADER)
    original, end, suffix = tail.partition(SUFFIX)
    need(sep and end and original.count("\n") == 2 and messages[-1]["role"] == "user", "核查插槽漂移")

    def render(slot):
        updated = copy.deepcopy(messages)
        updated[-1]["content"] = before + sep + slot + end + suffix
        return engine.tokens(updated)

    r, n = render(original), render("")
    need(r == engine.tokens(messages) and len(r) > len(n), "原模板复原失败")
    # 只允许槽内和拼接边界改变，输出后缀必须逐 token 一致。
    left = next((i for i, (x, y) in enumerate(zip(r, n)) if x != y), len(n))
    right = next((i for i, (x, y) in enumerate(zip(r[::-1], n[::-1])) if x != y), len(n))
    need(left and right, "未识别协议边界")
    start = int(key[:8], 16) % len(POOL)
    for sentence in POOL[start:] + POOL[:start]:
        if protected(sentence, item):
            continue
        # 三行无关陈述，末行追加单词或标点微调；不截断或直接拼接 token。
        for rows in (2, 1, 3):
            body = "\n".join("  - " + " ".join([sentence] * rows) for _ in range(3))
            diff = len(r) - len(render(body))
            if abs(diff) > 100:
                continue
            for k in sorted(range(max(0, diff-5), max(1, diff+7)), key=lambda x: abs(x-diff)):
                filler = body + " ." * k
                ids = render(filler)
                if ids != r and len(ids) == len(r) and ids[:left] == r[:left] and ids[-right:] == r[-right:]:
                    return {"R": r, "N": n, "F": ids}, filler
    return {"R": r, "N": n}, None


def initial(engine, item, plan):
    usage = []
    env = engine.new_state(item["question"], CFG["max_iter"])
    ids = engine.tokens(engine.render(env, {}))
    raw = engine.generate(ids, usage)
    query, answer, parser = action(raw)
    parent = dict(task=item["_id"], plan=plan, first_ids=ids, first_output=raw, parser=parser,
                  answer=answer, query=query, usage=usage, fork=False, budget=CFG["max_iter"]-1)
    if query:
        history, done = engine.step(env, query, answer)
        need(not done and len(history) == 1, "初始检索状态异常")
        docs = history[0]["documents"]
        need(len(docs) == CFG["k"] and len({d["id"] for d in docs}) == CFG["k"], "初始文档缺失或重复")
        qa = engine.subquestion(item["question"], query, docs, usage)
        parent.update(fork=True, docs=docs, qa=qa)
    key = digest({k: v for k, v in parent.items() if k != "usage"})
    parent["key"] = key
    if parent["fork"]:
        messages = engine.render(env, {query: qa})
        parent["inputs"], parent["filler"] = match(engine, messages, item, key)
    parent["initial"] = engine.score(answer, item["answer"]) if answer is not None else None
    return parent


def branch(engine, item, parent, arm):
    need(parent["fork"] and arm in ARMS+OPTIONAL and len(arm) == 1, "分支参数错误")
    usage, cache, trace = [], {}, []
    question = item["question"]
    fresh = arm == "U"
    env = engine.new_state(question, parent["budget"] if fresh else CFG["max_iter"])
    previous = None
    if not fresh:
        env.curr_iter = 1
        docs = copy.deepcopy(parent["docs"])
        qa = parent["qa"]
        if arm == "O":
            random.Random(parent["key"]).shuffle(docs)
            if docs == parent["docs"]:
                docs = docs[1:] + docs[:1]
            need(docs != parent["docs"], "换序没有改变文档序列")
            qa = engine.subquestion(question, parent["query"], docs, usage)
        env.state.history.add_qd(parent["query"], docs)
        cache[parent["query"]] = qa
        previous = parent["answer"]
        if arm != "O":
            need(engine.tokens(engine.render(env, cache)) == parent["inputs"]["R"], "父状态无法重放")
    for step in range(parent["budget"]):
        ids = (parent["inputs"][arm] if not step and not fresh and arm != "O" else
               engine.tokens(engine.render(env, cache)))
        raw = engine.generate(ids, usage)
        query, answer, parser = action(raw)
        entry = dict(ids=ids, output=raw, parser=parser, query=query, answer=answer)
        if arm == "O" and not step:
            entry.update(order=[d["id"] for d in docs], reordered_qa=qa)
        trace.append(entry)
        if parser == "invalid":
            # 与上游把无法解析的自由文本送检索分开披露。
            final, stop = None, "invalid"
            break
        if answer is not None:
            previous = answer
        history, done = engine.step(env, query, answer)
        if done or query is None:
            final = answer if answer is not None else previous
            stop = "fallback" if answer is None else ("budget" if query else "answer")
            break
        docs = history[-1]["documents"]
        need(len(docs) == CFG["k"], "检索文档不足")
        if query not in cache:
            cache[query] = engine.subquestion(question, query, docs, usage)
        entry.update(docs=docs, qa=cache[query])
    else:
        final, stop = previous, "budget"
    return {"parent": parent["key"], "arm": arm, "trace": trace, "stop": stop,
            "score": engine.score(final, item["answer"]), "final": final, "usage": usage,
            "next": engine.score(trace[0]["answer"], item["answer"])}


class Synthetic:
    """仅供链路验收。独立命名空间，字符 ID 不作为真实 tokenizer 证据。"""
    def new_state(self, question, remaining):
        from types import SimpleNamespace
        class History(list):
            def add_qd(self, query, documents):
                self.append({"query": query, "documents": documents})
        return SimpleNamespace(state=SimpleNamespace(question=question, history=History()),
                               curr_iter=0, max_iter=remaining)

    def step(self, env, query, answer):
        env.curr_iter += 1
        if not query or env.curr_iter == env.max_iter:
            return env.state.history, True
        env.state.history.add_qd(query, [{"id": str(i)} for i in range(CFG["k"])])
        return env.state.history, False

    def subquestion(self, question, query, docs, usage):
        return "sample"

    def render(self, env, cache):
        head = env.state.question + (" history " if cache else " empty ")
        body = "\n".join(["  - " + "x" * len(POOL[0])] * 3)
        return [{"role": "system", "content": "test"}, {"role": "user",
                "content": head + HEADER + body + SUFFIX + "\njson"}]

    def tokens(self, messages):
        return list(map(ord, "<" + messages[0]["content"] + ">" + messages[1]["content"] + "</>"))

    def generate(self, ids, usage):
        text = "".join(map(chr, ids))
        i = int(text.split(">")[1].split()[0])
        first = " empty " in text
        usage.append(dict(module="actor", input=len(ids), output=1, seconds=0))
        return json.dumps({"generated_query": "find" if first and i % 8 else None,
                           "predicted_answer": "yes" if (i + int(first)) % 2 else "no"})

    def score(self, answer, gold):
        return {"em": int(answer == gold), "f1": float(answer == gold)}
