"""可选 CPU 模板核对，不加载任何模型或真实题目。"""
import argparse
from pathlib import Path

from .assets import CFG, offline
from .common import digest, need, sha
from .replay import match
from .upstream import Engine, load_api


def check(source, adapter):
    offline()
    for name, value in CFG["adapter_tokenizer"].items():
        need(sha(adapter / name) == value, "分词器文件不符")
    from transformers import AutoTokenizer
    engine = Engine.__new__(Engine)
    engine.api = load_api(source)
    engine.tok = AutoTokenizer.from_pretrained(str(adapter), local_files_only=True,
                                               trust_remote_code=False)
    engine.search = None
    engine.template = engine.api.ReSearchAgent()
    engine.template.user_template = engine.api.research_user_template
    engine.template.system_prompt = engine.api.research_system_prompt
    item = {"question": "Which sample?", "answer": "unavailable"}
    env = engine.new_state(item["question"], 10)
    env.state.history.add_qd("sample", [])
    messages = engine.render(env, {"sample": "synthetic"})
    ids, filler = match(engine, messages, item, digest(item))
    need(filler is not None and engine.score("abc", "ABC")["em"] == 1, "匹配或原评分入口失败")
    return {a: len(v) for a, v in ids.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    print("仅模板合成检查", check(args.source, args.adapter))
