"""本地资产预检。只在显式正式阶段导入推理依赖。"""
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import sys

from .common import ROOT, digest, git, hex_id, need, read, sha

CONFIG = ROOT / "configs/published_repair.json"
PROTOCOL = ROOT / "research/PUBLISHED_REPAIR_PROTOCOL.md"
RELEASE = ROOT / "configs/published_release.json"
CFG = read(CONFIG)
DIRS = ("source", "adapter", "base", "bge", "chunks", "lucene", "dense")
PACKAGES = ("torch", "transformers", "peft", "accelerate", "safetensors", "python-liquid",
            "numpy", "pyserini", "faiss-cpu")


def deny_network(event, args):
    if event in ("socket.getaddrinfo", "urllib.Request", "socket.gethostbyname"):
        raise PermissionError("仅允许离线资产")
    if event in ("socket.connect", "socket.sendto") and isinstance(args[-1], tuple):
        raise PermissionError("禁用网络连接")


def offline():
    if not getattr(offline, "installed", False):
        sys.addaudithook(deny_network)
        offline.installed = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", WANDB_MODE="disabled")


def versions():
    found = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = None
    return found


def release(full=False):
    rec = read(RELEASE)
    need(rec["status"] == "issued" and rec["registration"] == "W2-EXT-20270101-01",
         "项目登记尚未签发")
    need(rec["protocol_sha256"] == sha(PROTOCOL) and hex_id(rec["source_commit"], 40),
         "登记版本或协议不符")
    git(ROOT, "merge-base", "--is-ancestor", rec["source_commit"], "HEAD")
    paths = ["work2/published", "work2/__init__.py", "configs/published_repair.json",
             "research/PUBLISHED_REPAIR_PROTOCOL.md"]
    need(not git(ROOT, "status", "--porcelain", "--untracked-files=all", "--",
                 *paths, "configs/published_release.json"), "运行入口或登记未提交")
    git(ROOT, "diff", "--exit-code", "--quiet", rec["source_commit"], "HEAD", "--", *paths)
    need(not full or rec["allow_full"] is True, "全量尚未放行")
    return rec


def source_files(source):
    need(git(source, "rev-parse", "HEAD") == CFG["upstream"], "上游提交不符")
    result = {}
    for rel, expected in CFG["sources"].items():
        path = source / rel
        need(path.is_file() and not path.is_symlink() and sha(path) == expected, "上游源码不符 " + rel)
        result[rel] = expected
    q = source / CFG["questions"]
    need(q.is_file() and not q.is_symlink() and q.stat().st_size == 47454698, "缺原版 fullwiki 验证文件")
    oid = git(source, "rev-parse", "HEAD:" + CFG["questions"])
    need(git(source, "hash-object", "--no-filters", str(q)) == oid == CFG["questions_blob"], "验证集与提交不符")
    return {**result, CFG["questions"]: sha(q)}


def file_map(root, names):
    ans = {}
    for name in sorted(names):
        p = root / name
        need(p.is_file() and not p.is_symlink() and p.stat().st_size > 0, "缺文件 " + name)
        with p.open("rb") as f:
            need(not f.read(64).startswith(b"version https://git-lfs"), "仍是 LFS 指针 " + name)
        ans[name] = sha(p)
    need(ans, "资产目录为空")
    return ans


def weights(root, role):
    files = {x.name for x in root.iterdir() if x.is_file()}
    need(all(x.is_file() for x in root.iterdir()), "模型仅接收平铺的本地推理文件")
    need(not any(p.is_symlink() or p.suffix in {".py", ".pyc", ".so", ".bin", ".pkl", ".pt"}
                 for p in root.rglob("*")), "模型目录须物化，排除插件和非安全权重")
    if role == "adapter":
        config = read(root / "adapter_config.json")
        need(sha(root / "adapter_config.json") == CFG["adapter_config"] and
             config["base_model_name_or_path"] == CFG["base_name"], "LoRA 配置不符")
        required = {"adapter_model.safetensors", "adapter_config.json"}
        for name, value in CFG["adapter_tokenizer"].items():
            need(name in files and sha(root / name) == value, "DPO 分词器不符")
    else:
        model = read(root / "config.json")
        need("auto_map" not in model and "auto_map" not in read(root / "tokenizer_config.json"),
             "禁止动态模型插件")
        need("adapter_config.json" not in files, "基础模型目录混入适配器")
        required = {"config.json", "tokenizer.json", "tokenizer_config.json"}
        if role == "base":
            need(model["model_type"] == "llama" and model["hidden_size"] == 4096 and
                 model["num_hidden_layers"] == 32, "基座架构不符")
            required.add("generation_config.json")
        else:
            need(model["model_type"] == "bert" and model["hidden_size"] == 768, "BGE 架构不符")
        if role == "base":
            required.add("model.safetensors.index.json")
            required.update(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5))
            need("model.safetensors" not in files, "禁止混用不同基座权重")
        if "model.safetensors.index.json" in files:
            shards = set(read(root / "model.safetensors.index.json")["weight_map"].values())
            need(shards and all(Path(s).name == s and s.endswith(".safetensors") for s in shards),
                 "分片清单不符")
            required.update(shards)
        else:
            required.add("model.safetensors")
    need(required <= files, "缺模型文件 " + ",".join(sorted(required - files)))
    need(all(p.endswith((".json", ".safetensors", ".txt", ".jinja")) for p in files),
         "模型目录有白名单外文件")
    return file_map(root, files)


def inventory(path):
    spec = read(path)
    need(set(spec) == set(read(ROOT / "configs/published_assets.example.json")), "资产配置字段不符")
    missing = [k for k in DIRS if not (isinstance(spec[k], str) and Path(spec[k]).is_absolute()
                                        and Path(spec[k]).is_dir() and not Path(spec[k]).is_symlink())]
    missing += [k for k in ("base_revision", "bge_revision") if spec[k] != CFG[k]]
    if not hex_id(spec["index_recipe_sha256"]):
        missing.append("index_recipe_sha256")
    if spec["licenses_accepted"] is not True:
        missing.append("licenses_accepted")
    for k, correct in (("corpus_revision", CFG["wiki"]), ("adapter_revision", CFG["adapter"])):
        if spec[k] != correct:
            missing.append(k)
    deps = versions()
    missing.extend(k for k, v in deps.items() if v is None)
    if not shutil.which("java"):
        missing.append("java")
    need(not missing, "缺项 " + ", ".join(missing))
    roots = {k: Path(spec[k]).resolve() for k in DIRS}
    need(len(set(roots.values())) == len(DIRS), "各类资产不得指向同一目录")
    files = {"source": source_files(roots["source"])}
    for k in ("base", "adapter", "bge"):
        files[k] = weights(roots[k], k)
    files["chunks"] = file_map(roots["chunks"], [p.name for p in roots["chunks"].glob("*.jsonl")])
    need(digest(sorted(files["chunks"])) == CFG["chunks_digest"], "语料分片名或数量不符")
    files["dense"] = file_map(roots["dense"], ["faiss.index", "metadatas.jsonl"])
    files["lucene"] = file_map(roots["lucene"], [p.name for p in roots["lucene"].iterdir()
                                                 if p.name != "write.lock"])
    need(any(n.startswith("segments_") for n in files["lucene"]), "缺 Lucene segments")
    if "adapter_sha256" in CFG:
        need(files["adapter"]["adapter_model.safetensors"] == CFG["adapter_sha256"], "LoRA 权重不符")
    if "chunk_sha256" in CFG:
        need(files["chunks"] == CFG["chunk_sha256"], "语料文件清单或摘要不符")
    return roots, {"files": files, "spec": spec, "versions": deps, "upstream": CFG["upstream"],
                   "index_identity": "frozen_local_extension"}


def questions(source):
    rows = read(source / CFG["questions"])[-CFG["n"]:]
    items = [{k: r[k] for k in ("_id", "question", "answer")} for r in rows]
    need(len(items) == CFG["n"] and len({r["_id"] for r in items}) == CFG["n"] and
         all(isinstance(v, str) and v.strip() for r in items for v in r.values()), "题目或 ID 不合格")
    return sorted(items, key=lambda t: digest([CFG["seed"], t["_id"]]))
