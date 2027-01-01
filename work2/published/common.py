"""只读输入、内容绑定与同一文件系统上的原子提交。"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


class Blocked(Exception):
    """可预期的资产或执行门槛不满足。"""


def need(ok, reason):
    if not ok:
        raise Blocked(reason)


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hex_id(s, n=64):
    return isinstance(s, str) and bool(re.fullmatch("[0-9a-f]{%d}" % n, s)) and len(set(s)) > 1


def unique(items):
    d = {}
    for key, value in items:
        need(key not in d, "重复 JSON 键")
        d[key] = value
    return d


def read(path):
    need(path.is_file() and not path.is_symlink(), "缺少常规文件或存在软链接 " + path.name)
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    canonical(result)
    return result


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(canonical(obj) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        d = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    finally:
        Path(tmp).unlink(missing_ok=True)


def bind(path, value):
    if path.exists():
        need(canonical(read(path)) == canonical(value), "冻结输入或版本变化，请使用新 OUT")
    else:
        write(path, value)


@contextlib.contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Blocked("此目录已有执行者") from exc
        yield


def git(root, *args):
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args],
                            capture_output=True, env={**os.environ, "GIT_NO_LAZY_FETCH": "1",
                                                      "GIT_ALLOW_PROTOCOL": ""})
    need(result.returncode == 0, "本地 Git 核验失败")
    return result.stdout.decode().strip()


def pct(num, den):
    return 100 * num / den if den else None
