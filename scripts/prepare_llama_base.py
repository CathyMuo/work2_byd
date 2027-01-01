"""按固定发布树核实 Llama 基座；不导入模型库或执行模型目录里的代码。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

CONFIG = Path(__file__).resolve().parents[1] / "configs"
TREE = CONFIG / "llama31_8b_instruct.files.json"
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
NAMES = {"config.json", "generation_config.json", "model.safetensors.index.json",
         "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
         *(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5))}
MARGIN = 256 * 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def distinct(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "配置包含重复键")
    return data


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=distinct)


def pinned():
    tree = read(TREE)
    require(tree["repo"] == "meta-llama/Llama-3.1-8B-Instruct"
            and tree["revision"] == REVISION == read(CONFIG / "published_repair.json")["base_revision"]
            and set(tree["files"]) == NAMES, "固定清单与登记不符")
    for name, meta in tree["files"].items():
        require(("lfs_pointer_size" in meta) == name.endswith(".safetensors"), "清单对象类型不符")
    return tree


def git_blob(size):
    # Git 普通文件对象标识，含类型、十进制长度和 NUL。
    return hashlib.sha1(f"blob {size}\0".encode("ascii"), usedforsecurity=False)


def verify(path, meta):
    name = path.name
    size = meta["size"]
    require(path.is_file() and path.stat().st_size == size, f"{name} 长度不符或缺失")
    content = hashlib.sha256()
    pointer_size = meta.get("lfs_pointer_size")
    blob = git_blob(pointer_size if pointer_size is not None else size)
    with path.open("rb") as src:
        before = os.fstat(src.fileno())
        for block in iter(lambda: src.read(8 << 20), b""):
            content.update(block)
            if pointer_size is None:
                blob.update(block)
        require(before.st_size == size and before.st_mtime_ns == os.fstat(src.fileno()).st_mtime_ns,
                f"{name} 校验时发生变化")
    if pointer_size is not None:
        # 固定树的 LFS 内容摘要受遮挡。用实算 SHA-256 生成标准 v1 指针，
        # 与该发布提交记录的指针 Git blob 比对，不接受由用户自报的版本号。
        pointer = ("version https://git-lfs.github.com/spec/v1\n"
                   f"oid sha256:{content.hexdigest()}\nsize {size}\n").encode("ascii")
        require(len(pointer) == pointer_size, f"{name} 指针长度不符")
        blob.update(pointer)
    require(blob.hexdigest() == meta["git_blob"], f"{name} Git 对象与固定发布版不符")
    return {"size": size, "sha256": content.hexdigest(), "git_blob": blob.hexdigest()}


def unused(path):
    require(path.is_absolute() and path.parent.is_dir() and not os.path.lexists(path),
            "新路径必须是绝对路径，父目录应已存在，目标不可已存在或为链接")


def prepare(model, assets_in=None, assets_out=None, materialize=None):
    tree = pinned()
    files = tree["files"]
    require(model.is_absolute() and model.is_dir(), "请提供本地模型目录的绝对路径")
    source = model.resolve(strict=True)
    require((assets_in is None) == (assets_out is None), "输入和输出配置须同时指定")
    spec = None
    if assets_out is not None:
        unused(assets_out)
        require(assets_out.suffix == ".json" and source not in assets_out.resolve().parents,
                "新配置须为模型目录外的 JSON 文件")
        spec = read(assets_in)
        require(isinstance(spec, dict) and set(spec) == set(read(CONFIG / "published_assets.example.json")),
                "输入须为登记版资产配置，不能使用运行锁或计划文件")
    entries = {p.name for p in source.iterdir()}
    missing = sorted(set(files) - entries)
    require(not missing, "缺基座文件 " + ", ".join(missing))
    # 冻结版只接受白名单后缀。额外配置、模板和权重不能影响实际加载。
    extras = entries - set(files)
    safe_notes = {"LICENSE.txt", "README.txt", "USE_POLICY.txt"}
    flat = (not model.is_symlink() and extras <= safe_notes
            and all(p.is_file() and not p.is_symlink() for p in source.iterdir())
            and all((source / name).stat().st_size > 0 for name in extras))
    require(flat or spec is None or materialize is not None, "请用 --materialize 指定全新的平铺目录")
    target = source
    if materialize is not None:
        unused(materialize)
        target = materialize.resolve()
        require(source not in target.parents and (assets_out is None or target != assets_out.resolve()),
                "新模型目录不能位于原目录内或与新配置重名")
        total = sum(m["size"] for m in files.values())
        require(shutil.disk_usage(target.parent).free >= total + MARGIN,
                f"目标空间不足，至少需要 {total+MARGIN} 字节")
    for name, meta in files.items():
        p = source / name
        require(p.is_file() and p.stat().st_size == meta["size"], f"{name} 不是完整的常规文件")
    if materialize is not None:
        target.mkdir(mode=0o700)
    created = []
    try:
        report = {}
        for name, meta in files.items():
            if materialize is not None:
                with (source / name).open("rb") as src, (target / name).open("xb") as dst:
                    created.append(target / name)
                    shutil.copyfileobj(src, dst, 8 << 20)
            report[name] = verify(target / name, meta)
        if spec is not None:
            spec.update(base=str(target), base_revision=REVISION)
            data = json.dumps(spec, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            with open(assets_out, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
                created.append(assets_out)
                f.write(data)
    except BaseException:
        for p in reversed(created):
            p.unlink(missing_ok=True)
        if materialize is not None:
            target.rmdir()
        raise
    return {"status": "base_verified", "repo": tree["repo"], "revision": REVISION,
            "files": report, "materialized": materialize is not None,
            "flat_ready": flat or materialize is not None, "config_created": spec is not None,
            "gpu_preflight": "not_run"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--materialize", type=Path)
    parser.add_argument("--assets-in", type=Path)
    parser.add_argument("--assets-out", type=Path)
    args = parser.parse_args()
    try:
        result = prepare(args.model_dir, args.assets_in, args.assets_out, args.materialize)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
