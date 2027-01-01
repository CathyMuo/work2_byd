"""厂内可选的只用本地资源的建库工具，单独计费。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .assets import CFG, file_map, offline, release, source_files, weights
from .common import bind, digest, lock, need, read, sha, write
from .upstream import Encoder, load_api


def build(args):
    offline()
    spec = read(args.assets)
    need(spec["licenses_accepted"] is True and spec["bge_revision"] == CFG["bge_revision"]
         and spec["corpus_revision"] == CFG["wiki"], "须确认许可和固定版本")
    need(all(Path(spec[k]).is_absolute() for k in ("chunks", "source", "bge")), "要求绝对路径")
    chunks, source, bge = (Path(spec[k]) for k in ("chunks", "source", "bge"))
    if args.device == "cuda":
        release()
        need(args.batch and args.batch.lower() not in {"example", "pending", "test"}, "需资源批号")
    source_files(source)
    hashes = file_map(chunks, [p.name for p in chunks.glob("*.jsonl")])
    need(digest(sorted(hashes)) == CFG["chunks_digest"], "分片清单不符")
    need(all(p.name in hashes for p in chunks.iterdir()), "分片目录只能有语料")
    if "chunk_sha256" in CFG:
        need(hashes == CFG["chunk_sha256"], "分片摘要不符")
    recipe = {"chunks": hashes, "bge": weights(bge, "bge"), "device": args.device,
              "builder": sha(Path(__file__)), "adapter": sha(Path(__file__).with_name("upstream.py")),
              "batch_size": args.size}
    root = args.out.resolve()
    need(not root.exists() or not any(root.iterdir()) or (root / "recipe.json").exists(),
         "拒绝接管其他目录")
    with lock(root):
        bind(root / "recipe.json", recipe)
        if args.batch:
            bind(root / "batch.json", {"batch": args.batch})
        if not (root / "lucene").exists():
            # 临时目录只在成功后发布。Lucene 直接使用作者的 JsonCollection。
            tmp = Path(tempfile.mkdtemp(dir=root, prefix=".lucene-"))
            subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection",
                            "JsonCollection", "--input", str(chunks), "--index", str(tmp),
                            "--generator", "DefaultLuceneDocumentGenerator", "--threads", "1"], check=True)
            need(any(tmp.glob("segments_*")), "Lucene 构建失败")
            tmp.rename(root / "lucene")
        if not (root / "dense").exists():
            dense(root, args, source, chunks, bge, hashes)
        print("index_recipe_sha256", sha(root / "recipe.json"))


def dense(root, args, source, chunks, bge, hashes):
    import faiss
    import numpy as np
    import torch
    torch.manual_seed(CFG["seed"])
    torch.use_deterministic_algorithms(True)
    faiss.omp_set_num_threads(1)
    api = load_api(source)
    encoder = Encoder(bge, args.device)
    cache = root / "vectors"
    cache.mkdir(exist_ok=True)
    for name in hashes:
        path = cache / (name + ".npy")
        proof = path.with_suffix(".json")
        if proof.exists():
            need(read(proof)["sha256"] == sha(path), "分片向量摘要不符")
            continue
        batch, outputs = [], []
        with (chunks / name).open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                need(row["id"] == f"{Path(name).stem}_{i}", "非上游 ID 布局")
                batch.append(api.concat(row["title"], row["content"]))
                if len(batch) == args.size:
                    outputs.append(encoder.encode(batch))
                    batch = []
        if batch:
            outputs.append(encoder.encode(batch))
        np.save(path, np.concatenate(outputs), allow_pickle=False)
        write(proof, {"sha256": sha(path)})
    tmp = Path(tempfile.mkdtemp(dir=root, prefix=".dense-"))
    idx = faiss.IndexHNSWFlat(768, 32, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction, idx.hnsw.efSearch = 64, 32
    with (tmp / "metadatas.jsonl").open("w", encoding="utf-8") as f:
        for name in hashes:
            vectors = np.load(cache / (name + ".npy"), allow_pickle=False)
            idx.add(vectors)
            for i in range(len(vectors)):
                f.write(json.dumps({"index": i, "source": Path(name).stem}) + "\n")
    faiss.write_index(idx, str(tmp / "faiss.index"))
    tmp.rename(root / "dense")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch")
    parser.add_argument("--size", type=int, default=16)
    args = parser.parse_args()
    need(args.size > 0, "非法批量")
    build(args)
