"""从本地 Git 对象检出两棵独立树，以旧版真实队列写合成前缀，新调度恢复。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXECUTION = "230805affeea6e23bb64b555c090097598466abd"


def exercise(release):
    # 独立解释器，测试代码来自发布树，work2 整包来自原执行树。
    sys.path[:0] = [str(Path.cwd()), str(ROOT / "tests"), str(ROOT / "scripts")]
    import resume_supplement as entry
    import test_supplement_queue as fixture
    from work2 import supplement as s, supplement_queue as old

    new = entry.load_scheduler(release)
    fixture.QueueTests.setUpClass()
    case = fixture.QueueTests()
    case.commit = EXECUTION
    try:
        case.setUp()
        case.assertEqual(old.ROOT, Path.cwd())
        case.assertEqual(new.ROOT, old.ROOT)
        case.assertEqual(Path(new.__file__).parent.parent, ROOT)
        case.assertEqual(s.code_hash(), entry.EXECUTION_CODE)
        case.args.execute_gpu = False
        case.run_once(1)
        case.args.execute_gpu = True
        case.fault = ("A", "full", "partial")
        with case.assertRaises(KeyboardInterrupt), redirect_stdout(StringIO()):
            old.run_queue(case.args, case.tasks)
        out = case.args.out
        prefix = out / "A/paired" / fixture.LABEL / "full/workers/worker_0/states.jsonl"
        before = prefix.read_bytes()
        case.assertEqual(len(before.splitlines()), 1)
        plans = {k: out / k / "paired/run_plan.json" for k in ("A", "B")}
        frozen = {k: (s.sha(s.load_json(p)), s.file_hash(p)) for k, p in plans.items()}
        saved = {p: s.file_hash(p) for p in out.rglob("*.json")
                 if p.name in ("task.json", "queue.json", "run_plan.json", "index.sha256.json",
                               "checked.json", "smoke.checked.json", "plan.json")}
        config, approval = case.base / "config.json", case.base / "approval.json"
        s.write_json(config, dict(tasks=case.tasks))
        s.write_json(approval, dict(mode="exclusive", registration=new.REGISTRATION,
                                    exclusive_confirmed=True, tasks=["A", "B"]))
        argv = ["--commit", EXECUTION, "--out", str(out), "--config", str(config),
                "--resume", "--exclusive", str(approval)]
        case.fault = None
        case.calls.clear()
        # 缩小登记样本，接入既有假资产和假后端。Git、旧程序摘要、断点与合并均走真实路径。
        with patch.object(new, "REGISTERED_PLANS", frozen), patch.object(new, "launch", old.launch), \
                patch.object(new, "check_task", old.check_task), patch.object(new, "verify_inputs", old.verify_inputs), \
                redirect_stdout(StringIO()):
            case.assertEqual(new.main(argv+["--dry-run"], scheduler_commit=release), 0)
            case.assertFalse(case.calls)
            case.assertEqual(new.main(argv+["--execute-gpu"], scheduler_commit=release), 0)
            case.assertEqual(case.calls, [("A", "full"), ("B", "smoke"), ("B", "full")])
            case.assertEqual(case.resumed, [(0, 1)])
            case.assertTrue(prefix.read_bytes().startswith(before))
            case.assertEqual(saved, {p: s.file_hash(p) for p in saved})
            for k in plans:
                case.assertTrue((out / k / "paired/full.checked.json").is_file())
            case.calls.clear()
            case.assertEqual(new.main(argv+["--execute-gpu"], scheduler_commit=release), 0)
            case.assertFalse(case.calls)
    finally:
        case.doCleanups()


class ReleaseTests(unittest.TestCase):
    def test_dual_release(self):
        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

        try:
            git("cat-file", "-e", EXECUTION+"^{commit}")
            git("cat-file", "-e", "HEAD:scripts/resume_supplement.py")
        except (FileNotFoundError, subprocess.CalledProcessError):
            self.skipTest("双版本测试需要含原发布提交和新入口提交的本地 Git 仓")
        release = git("rev-parse", "HEAD")
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            new = Path(tmp) / "new"
            for root, commit in ((old, EXECUTION), (new, release)):
                git("clone", "--quiet", "--local", "--no-hardlinks", "--no-checkout",
                    "--no-recurse-submodules", str(ROOT), str(root))
                git("-C", str(root), "checkout", "-q", "--detach", commit)
            cmd = [sys.executable, "-I", "-B"]
            subprocess.run(cmd + [str(new / "tests" / Path(__file__).name), release], cwd=old, check=True)
            entry = [*cmd, str(new / "scripts/resume_supplement.py"), "--scheduler-commit"]
            def check(number, rc):
                result = subprocess.run(entry + [number, "--help"], cwd=old, capture_output=True, text=True)
                self.assertEqual(result.returncode, rc, result.stderr)
            check(release, 0)
            check(EXECUTION, 2)
            check(release[:7], 2)
            for root, file in ((old, "work2/supplement.py"), (new, "work2/supplement_queue.py")):
                with (root / file).open("a") as f:
                    f.write("\n")
                check(release, 2)
                git("-C", str(root), "restore", "--", file)


if __name__ == "__main__":
    exercise(sys.argv[1])
