"""在小文件固定目录上单独验证上游双路融合、状态转移与评分。"""
import argparse
from pathlib import Path
from types import SimpleNamespace

from .assets import offline
from .common import need
from .upstream import load_api


def check(source):
    offline()
    api = load_api(source, core_only=True)
    system = api.RetrievalSystem()
    system.retriever_name, system.corpus_name, system.cache = "RRF-BGE", "Wikipedia_HotpotQA", False

    def retriever(i):
        def get(question, k, id_only):
            need(k == 100, "候选量不符")
            return [{"id": "AA_" + str(j)} for j in (i, i+1)], [2., 1.]
        return SimpleNamespace(get_relevant_documents=get)

    system.retrievers = [[retriever(0)], [retriever(1)]]
    env = api.Env()
    env.max_iter, env.k, env.rrf_k = 10, 32, 60
    env.retrieval_system = system
    env.retriever_name, env.corpus_name = system.retriever_name, system.corpus_name
    env.reset("synthetic")
    state, _, done, _, _ = env.step(api.Action(query="synthetic"))
    docs = state.history[0]["documents"]
    need(not done and [d["id"] for d in docs] == ["AA_1", "AA_0", "AA_2"], "双路融合顺序不符")
    state, _, done, _, _ = env.step(api.Action(answer="The River"))
    need(done and api.exact_match_score(api.locate_answer(state.answer), "river")
         and api.f1_score(state.answer, "river")[0] == 1, "原评分不符")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    check(parser.parse_args().source)
    print("固定上游的合成双路融合、状态和评分通过")
