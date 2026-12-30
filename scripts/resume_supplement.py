"""在原执行仓根目录启动，经核验后只从第二个发布树加载调度模块。"""
import argparse
import importlib.util
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

EXECUTION = "230805affeea6e23bb64b555c090097598466abd"
REGISTRATION_BASE = "05c13d327f6cb3eb9da94729e52ffee725673238"
EXECUTION_CODE = "86ca0766fcbb7c9d402f4ec8e077390ee89fd6f6aed8eb03768d382f5a75eda8"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def verify_tree(root, commit):
    if (not re.fullmatch("[0-9a-f]{40}", commit)
            or Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root
            or git(root, "rev-parse", "HEAD") != commit
            or git(root, "branch", "--show-current") not in ("", "feat/credit-testbed")
            or git(root, "status", "--porcelain", "--untracked-files=no")):
        raise ValueError(f"仓库根目录、分支、完整发布提交或已跟踪文件不符 {root}")


def load_scheduler(release):
    runtime = Path.cwd().resolve()
    scheduler = Path(__file__).resolve().parents[1]
    if runtime == scheduler or release == REGISTRATION_BASE:
        raise ValueError("需要独立的新版调度发布树和原执行树")
    verify_tree(runtime, EXECUTION)
    verify_tree(scheduler, release)
    git(scheduler, "merge-base", "--is-ancestor", REGISTRATION_BASE, release)
    for path in ("scripts/resume_supplement.py", "work2/supplement_queue.py"):
        if git(scheduler, "hash-object", "--no-filters", path) != git(scheduler, "rev-parse", "HEAD:"+path):
            raise ValueError(f"调度发布文件字节不符 {path}")
    if git(scheduler, "status", "--porcelain", "--", "work2", "scripts", "configs"):
        raise ValueError("调度树含未提交的代码或配置")
    # 父进程处于隔离模式。子进程仍从原仓启动，原包优先于已有环境路径。
    sys.path.insert(0, str(runtime))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(runtime), os.environ.get("PYTHONPATH"))))
    from work2 import supplement
    if supplement.ROOT != runtime or supplement.code_hash() != EXECUTION_CODE:
        raise ValueError("原执行包位置或代码摘要不符")
    spec = importlib.util.spec_from_file_location(
        "work2._released_queue", scheduler / "work2/supplement_queue.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    if queue.ROOT != runtime:
        raise ValueError("调度器未绑定原执行包")
    return queue


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--scheduler-commit", required=True, help="独立核验的完整调度发布号")
    args, remaining = parser.parse_known_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("请用原解释器加 -I -B 运行")
    os.environ.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1")
    try:
        queue = load_scheduler(args.scheduler_commit)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    signal.signal(signal.SIGTERM, queue.interrupt)
    return queue.main(remaining, scheduler_commit=args.scheduler_commit)


if __name__ == "__main__":
    raise SystemExit(main())
