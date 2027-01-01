"""只装载固定摘要源码中的白名单定义。模型响应和检索 ID 不参与代码装载。"""
import ast
from collections import Counter
import json
import re
import string
from types import SimpleNamespace

from .assets import CFG, offline
from .common import need

# 不导入上游包的 __init__、插件、模型加载器、自动建库及模型响应求值逻辑。
SELECT = {
    "rag_gym/envs/state.py": {"State": None, "History": None},
    "rag_gym/envs/action.py": {"Action": None},
    "rag_gym/envs/env.py": {"Env": {"reset", "info", "step", "transition", "is_terminal", "get_reward"}},
    "rag_gym/envs/IR.py": {"corpus_names": None, "retriever_names": None, "concat": None,
                           "ends_with_ending_punctuation": None, "RetrievalSystem": {"merge", "retrieve"}},
    "rag_gym/agents/research.py": {"research_system_prompt": None, "research_user_template": None,
                                    "rag_system_prompt": None, "rag_user_template": None,
                                    "ReSearchAgent": {"apply_template"}, "RAGModule": {"__call__"}},
    "src/hotpot_evaluate_v1.py": {"normalize_answer": None, "exact_match_score": None, "f1_score": None},
    "src/evaluate.py": {"locate_answer": None},
}


def selected_source(rel, raw):
    import hashlib
    need(hashlib.sha256(raw).hexdigest() == CFG["sources"][rel], "上游定义版本不符")
    selected = []
    names = SELECT[rel]
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        else:
            continue
        if name not in names:
            continue
        if names[name]:
            node.bases, node.keywords = [], []
            node.body = [m for m in node.body if isinstance(m, ast.FunctionDef) and m.name in names[name]]
            need(len(node.body) == len(names[name]), "上游方法不齐")
        selected.append(node)
    need(len(selected) == len(names), "上游定义不齐")
    return ast.Module(body=selected, type_ignores=[])


def load_api(source, *, core_only=False):
    import numpy as np
    ns = dict(np=np, re=re, Counter=Counter, string=string)
    files = dict(SELECT)
    if core_only:
        files.pop("rag_gym/agents/research.py")
    else:
        from liquid import Template
        ns["Template"] = Template
    for rel in files:
        module = selected_source(rel, (source / rel).read_bytes())
        # 唯一编译源为本项目固定 SHA-256 的上游纯定义，与问题、模型输出完全分离。
        exec(compile(module, rel, "exec"), ns)
    return SimpleNamespace(**{k: ns[k] for sel in files.values() for k in sel})


class Encoder:
    """本地 BGE，CLS 与归一化。查询和本地索引使用同一实现。"""
    def __init__(self, path, device="cpu"):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True).to(device).eval()

    def encode(self, texts):
        with self.torch.inference_mode():
            x = self.tok(texts, padding=True, truncation=True, max_length=512,
                         return_tensors="pt").to(self.device)
            cls = self.model(**x).last_hidden_state[:, 0, :]
            return self.torch.nn.functional.normalize(cls, dim=1).float().cpu().numpy().copy()


class Search:
    """使用上游的 retrieve 和 merge，绕开下载、构造器及不安全的 ID 求值。"""
    def __init__(self, api, roots):
        import faiss
        from pyserini.search.lucene import LuceneSearcher
        from array import array
        faiss.omp_set_num_threads(1)
        self.root = roots["chunks"]
        self.lucene = LuceneSearcher(str(roots["lucene"]))
        self.faiss = faiss.read_index(str(roots["dense"] / "faiss.index"))
        need(self.faiss.d == 768 and self.faiss.metric_type == faiss.METRIC_INNER_PRODUCT and
             hasattr(self.faiss, "hnsw"), "需要 768 维 HNSW 内积索引")
        self.faiss.hnsw.efSearch = 32
        self.encoder = Encoder(roots["bge"])
        self.probed = False
        self.sources, self.offsets = {}, {}
        self.meta = array("Q")
        with (roots["dense"] / "metadatas.jsonl").open(encoding="utf-8") as f:
            for line in f:
                meta = json.loads(line)
                name, idx = meta["source"], meta["index"]
                need(re.fullmatch(r"[A-Za-z0-9_-]+", name) and type(idx) is int and 0 <= idx < 2**32,
                     "检索映射字段不符")
                self.meta.append(self.sources.setdefault(name, len(self.sources)) * 2**32 + idx)
        self.names = list(self.sources)
        need(set(self.names) == {f.stem for f in self.root.glob("*.jsonl")} and
             len(self.meta) == self.faiss.ntotal == self.lucene.num_docs, "两索引、映射和语料不齐")
        system = api.RetrievalSystem()
        system.retriever_name, system.corpus_name = "RRF-BGE", "Wikipedia_HotpotQA"
        system.cache = False
        system.retrievers = [[SimpleNamespace(get_relevant_documents=f)] for f in (self.lex, self.dense)]
        self.system = system

    def lex(self, text, k, id_only):
        hits = self.lucene.search(text, k=k)
        return [{"id": h.docid} for h in hits], [h.score for h in hits]

    def dense(self, text, k, id_only):
        scores, pos = self.faiss.search(self.encoder.encode([text]), k)
        results = []
        for i in pos[0]:
            need(0 <= i < len(self.meta), "FAISS 缺有效 ID")
            chunk, row = divmod(self.meta[i], 2**32)
            results.append({"id": f"{self.names[chunk]}_{row}"})
        return results, scores[0].tolist()

    def document(self, docid):
        from array import array
        name, _, idx = docid.rpartition("_")
        need(name in self.sources and idx.isdecimal(), "未知文档 ID")
        path = self.root / (name + ".jsonl")
        with path.open("rb") as f:
            if name not in self.offsets:
                offsets = array("Q")
                pos = 0
                for line in f:
                    offsets.append(pos)
                    pos += len(line)
                self.offsets[name] = offsets
            f.seek(self.offsets[name][int(idx)])
            doc = json.loads(f.readline())
        need(doc.get("id", docid) == docid, "语料 ID 与行号不一致")
        return {"id": docid, "title": doc["title"], "content": doc["content"]}

    def retrieve(self, question, k, rrf_k):
        hits, scores = self.system.retrieve(question, k=k, rrf_k=rrf_k, id_only=True)
        if not self.probed:
            repeat = self.system.retrieve(question, k=k, rrf_k=rrf_k, id_only=True)
            need((hits, scores) == repeat, "同一请求检索不稳定")
            self.probed = True
        need(len(hits) == k, "检索返回不足")
        return [self.document(h["id"]) for h in hits], scores


class Engine:
    def __init__(self, roots):
        offline()
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "只暴露一张获批卡")
        self.torch = torch
        torch.manual_seed(CFG["seed"])
        torch.use_deterministic_algorithms(True)
        self.api = load_api(roots["source"])
        self.search = Search(self.api, roots)
        self.qa_tok = AutoTokenizer.from_pretrained(str(roots["base"]), local_files_only=True, trust_remote_code=False)
        self.tok = AutoTokenizer.from_pretrained(str(roots["adapter"]), local_files_only=True,
                                                  trust_remote_code=False)
        def base():
            return AutoModelForCausalLM.from_pretrained(
                str(roots["base"]), torch_dtype=torch.bfloat16, local_files_only=True,
                trust_remote_code=False, use_safetensors=True, attn_implementation="sdpa",
                device_map={"": 0}).eval()

        self.qa = base()
        self.actor = PeftModel.from_pretrained(base(), str(roots["adapter"]), is_trainable=False,
                                               local_files_only=True).merge_and_unload().eval()
        self.template = self.api.ReSearchAgent()
        self.template.user_template = self.api.research_user_template
        self.template.system_prompt = self.api.research_system_prompt

    def new_state(self, question, remaining):
        env = self.api.Env()
        env.max_iter, env.k, env.rrf_k = remaining, CFG["k"], CFG["rrf_k"]
        env.retrieval_system = self.search
        env.retriever_name, env.corpus_name = "RRF-BGE", "Wikipedia_HotpotQA"
        env.reset(question, truth=None)
        return env

    def step(self, env, query, answer):
        state, _, done, stop, _ = env.step(self.api.Action(query=query, answer=answer))
        return state.history.qd_list, done or stop

    def render(self, env, cache):
        return self.template.apply_template(env.state, cache)

    def subquestion(self, question, query, docs, usage):
        module = self.api.RAGModule()
        module.system_prompt = self.api.rag_system_prompt
        module.user_template = self.api.rag_user_template
        module.context_cache, module.qa_cache = "", {}
        failures = []
        generated = []

        def generate(messages, **kwargs):
            try:
                text = self.generate(self.tokens(messages, True), usage, "qa")
                generated.append(text)
                return [text]
            except Exception as exc:
                failures.append(exc)
                raise

        module.llm = SimpleNamespace(generate=generate)
        answer = module(query, docs, context="Original question:\n" + question,
                        max_new_tokens=CFG["max_new_tokens"])
        if failures:
            raise failures[0]
        need(generated == [answer] and isinstance(answer, str) and answer.strip(), "子问答失败")
        return answer

    def tokens(self, messages, qa=False):
        return list((self.qa_tok if qa else self.tok).apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  date_string=CFG["date_string"], truncation=False))

    def generate(self, ids, usage, name="actor"):
        import time
        model = self.actor if name == "actor" else self.qa
        tokenizer = self.tok if name == "actor" else self.qa_tok
        need(len(ids)+CFG["max_new_tokens"] <= model.config.max_position_embeddings, "超出上下文")
        torch = self.torch
        x = torch.tensor([ids], device=model.device)
        start = time.monotonic()
        with torch.inference_mode():
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                 num_beams=1, max_new_tokens=CFG["max_new_tokens"],
                                 pad_token_id=tokenizer.eos_token_id)
        new = out[0, len(ids):].tolist()
        usage.append({"module": name, "input": len(ids), "output": len(new),
                      "seconds": time.monotonic()-start})
        return tokenizer.decode(new, skip_special_tokens=True)

    def score(self, answer, gold):
        if answer is None:
            return {"em": 0, "f1": 0.0}
        text = self.api.locate_answer(answer)
        return {"em": int(self.api.exact_match_score(text, gold)), "f1": self.api.f1_score(text, gold)[0]}
