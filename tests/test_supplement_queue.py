"""故障注入只使用合成轨迹与本地假后端，真实进程测试仅调用参数解析器。"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_pcr import sample
from test_supplement import LABEL, PROTOCOL, DocRetriever, OrderGenerator, source, state
from work2.rollout import run_sample
from work2 import supplement as s
from work2 import supplement_queue as q

COMMIT = "a" * 40


class QueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 同一批合成源在两臂下重放。保留 B 原来每智能体抽 100 条稳定状态的规则。
        cls.sources = {}
        cls.states = {"A": [], "B": []}
        for i in range(500):
            src = source(i)
            row = state(src, "B")
            if row["group"][0] != "S" and i != 0:
                continue
            cls.sources[src["sample_id"]] = src
            row["smoke"] = len(cls.states["B"]) < 10
            cls.states["B"].append(row)
            if row["group"][0] == "S" and len(cls.states["A"]) < 10:
                cls.states["A"].append(state(src, "A", repeat=True))
            if len(cls.states["B"]) == 101:
                break
        cls.fingerprints = {}
        for mode, rows in cls.states.items():
            cls.fingerprints[mode] = s.fingerprint(s.key(LABEL, r) for r in rows)
            cls.fingerprints["smoke_"+mode] = s.fingerprint(s.key(LABEL, r) for r in rows if r["smoke"])

    def use_patch(self, obj, key, *args, **kwargs):
        change = patch.object(obj, key, *args, **kwargs)
        self.addCleanup(change.stop)
        return change.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.args = argparse.Namespace(out=self.base / "queue", resume=False, commit=COMMIT,
                                       execute_gpu=True, window=self.base / "window.json")
        now = datetime.now(timezone.utc)
        q.write_json(self.args.window, dict(registration="fixture", tasks=["A", "B"],
                                           start=(now-timedelta(hours=1)).isoformat(),
                                           end=(now+timedelta(hours=10)).isoformat()))
        self.tasks = q.check_table(q.load_json(q.ROOT / "configs/supplement_queue.example.json"))
        self.tasks.append(dict(id="Next", kind="scores", input=str(self.base / "scores")))
        for task in (self.tasks[0], self.tasks[1], self.tasks[-1]):
            path = self.base / task["id"]
            path.write_text("fixture")
            task["input"] = str(path)
        for module in q.ARCHIVES.values():
            self.use_patch(module, "SIZE", len("fixture"))
            self.use_patch(module, "SHA256", q.file_hash(self.base / "C2"))
            self.use_patch(module, "audit", return_value={"value": 1})
        self.use_patch(s, "check_scores", return_value={"keys": 1})
        self.use_patch(s, "SMOKE", (LABEL,))
        self.use_patch(s, "LABELS", {LABEL: dict(stable=10, degraded=1)})
        self.use_patch(s, "HASHES", self.fingerprints)
        self.use_patch(s, "git_output", return_value=COMMIT)
        self.use_patch(s, "code_hash", return_value="fixture")
        self.use_patch(q, "verify_inputs")
        original = q.check_task
        self.use_patch(q, "check_task", side_effect=lambda t, out, dry=False:
                       original(t, out, dry) if t["kind"] != "paired" else None)
        self.launch_real = q.launch
        self.use_patch(q, "launch", side_effect=self.simulate)
        self.fault = None
        self.calls = []
        self.resumed = []
        self.events = []

    def simulate(self, jobs, logdir, lock, deadline=None):
        mode = logdir.name
        _, cmd, _ = jobs[0]
        out = Path(cmd[cmd.index("--out")+1])
        if cmd[0] == "prepare":
            self.calls.append((mode, "prepare"))
            if self.fault == (mode, "prepare"):
                raise RuntimeError("冻结失败")
            folder = out / LABEL
            folder.mkdir(parents=True)
            plan = dict(version=s.VERSION, label=LABEL, states=self.states[mode], protocol=PROTOCOL,
                        mode=mode, gpus=["0", "1", "2", "3"], memory=0.75)
            q.write_json(folder / "plan.json", plan)
            diagnostics = s.observations.report(s.observations.frozen_row(r) for r in self.states[mode])
            q.write_json(out / "run_plan.json", dict(version=s.VERSION, mode=mode, commit=COMMIT,
                         code="fixture", reuse=[], observations=diagnostics,
                         plans={LABEL: q.file_hash(folder / "plan.json")}))
            return
        stage = cmd[cmd.index("--stage")+1]
        self.calls.append((mode, stage))
        plan = s.load_plan(out, LABEL, stage)
        self.assertEqual([gpu for _, _, gpu in jobs], plan["gpus"])
        for i, (_, args, gpu) in enumerate(jobs):
            self.assertEqual(args[args.index("--worker")+1], i)
            self.assertIn("--execute", args)
            folder = out / LABEL / stage / "workers" / f"worker_{i}"
            assigned = s.assigned(plan, i)
            done = []
            if folder.exists() and any(p.name != ".lock" for p in folder.iterdir()):
                self.assertIn("--resume", args)
                done = s.read_checkpoint(folder, plan, i, assigned)
                self.resumed.append((i, len(done)))
                if len(done) == len(assigned):
                    continue
            folder.mkdir(parents=True, exist_ok=True)
            if self.fault == (mode, stage):
                raise RuntimeError("worker 退出 7")
            if self.fault == (mode, stage, "partial"):
                def interrupt(record):
                    if record != assigned[0]:
                        raise KeyboardInterrupt()
                    return saved[0]
                with tempfile.TemporaryDirectory() as tmp:
                    s.execute(plan, i, assigned, Path(tmp), [], self.sources, OrderGenerator(),
                              s.AuditedRetriever(DocRetriever(), 3))
                    saved = s.read_checkpoint(Path(tmp), plan, i, assigned)
                s.append_rows(folder, plan, i, assigned, [], interrupt)
            if self.fault == (mode, stage, "empty"):
                return
            s.execute(plan, i, assigned, folder, done, self.sources, OrderGenerator(),
                      s.AuditedRetriever(DocRetriever(), 3))

    def run_once(self, expected):
        self.calls.clear()
        with redirect_stdout(StringIO()) as logs:
            self.assertEqual(q.run_queue(self.args, self.tasks), expected)
        self.args.resume = True
        attempt = Path(logs.getvalue().splitlines()[0].split(maxsplit=1)[1])
        self.events = [q.json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
        return q.load_json(attempt / "summary.json")

    def test_missing_c1_success_elsewhere_and_cached_restart(self):
        path = self.base / "C1"
        path.unlink()
        result = self.run_once(1)
        self.assertEqual(result["C1"]["audit"], "failed")
        self.assertEqual(result["C2"]["audit"], "success")
        for name in ("A", "B"):
            self.assertEqual(result[name]["merge_full"], "success")
        self.assertEqual(result["Next"]["audit"], "success")
        self.assertEqual([e["task"] for e in self.events if e["status"] == "failed"], ["C1"])
        path.write_text("fixture")
        result = self.run_once(0)
        self.assertEqual(result["C1"]["audit"], "success")
        self.assertEqual(result["C2"]["audit"], "cached")
        self.assertFalse(self.calls)
        self.assertEqual(q.kim_repair.audit.call_count, 1)
        (self.args.out / "A/paired/outcomes.jsonl").write_text("bad")
        self.assertEqual(self.run_once(1)["A"]["merge_full"], "failed")
        self.assertFalse(self.calls)

    def test_prepare_failure_is_local(self):
        self.fault = ("A", "prepare")
        result = self.run_once(1)
        self.assertEqual(result["A"]["prepare"], "failed")
        self.assertEqual(result["A"]["smoke"], "skipped")
        self.assertNotIn(("A", "full"), self.calls)
        self.assertEqual(result["B"]["merge_full"], "success")

    def test_distinct_and_normalized_through_queue(self):
        class Repeated(DocRetriever):
            def __init__(self, normalize):
                super().__init__()
                self.normalize = normalize

            def search(self, query, top_k):
                docs = super().search(query, top_k)
                for i, doc in enumerate(docs[:3]):
                    spaces = " " * (i+1 if self.normalize == 1 else 1)
                    content = "Alpha\nAlpha"+spaces+"fact."
                    if self.normalize == 2:
                        content = "Alpha\n" if i == 1 else "Alpha"
                    doc.update(title="Alpha", contents=content)
                return docs

        def normalize(self, text):
            return list(text.replace("Alpha   fact.", "Alpha fact.").replace("Alpha  fact.", "Alpha fact.").encode())

        self.sources = dict(self.sources)
        self.states = {k: list(rows) for k, rows in self.states.items()}
        with patch.object(OrderGenerator, "encode", normalize):
            for n in range(3):
                sample_id = self.states["A"][n]["sample_id"]
                src = run_sample(dict(sample(), sample_id=sample_id), OrderGenerator(), Repeated(n),
                                 PROTOCOL["agent"], PROTOCOL["retrieval"])
                self.sources[sample_id] = src
                for mode, rows in self.states.items():
                    i = next(i for i, r in enumerate(rows) if r["sample_id"] == sample_id)
                    rows[i] = state(src, mode, repeat=mode == "A")
            self.fault = ("A", "full", "partial")
            with self.assertRaises(KeyboardInterrupt), redirect_stdout(StringIO()):
                q.run_queue(self.args, self.tasks)
            self.fault = None
            self.args.resume = True
            self.run_once(0)
            for mode, n in (("A", 10), ("B", 100)):
                folder = self.args.out / mode / "paired"
                report = q.load_json(folder / "full.json")
                self.assertEqual(report["version"], "paired_protocol_v2")
                self.assertEqual(report["estimates"]["raw_S_equal"]["target"], n)
                self.assertEqual(report["distinct_estimates"]["raw_S_equal"]["target"], n-3)
                for stage in ("run_plan", "smoke", "full"):
                    counts = q.load_json(folder / (stage+".json"))["observations"]["total"]
                    self.assertEqual(counts["content"]["012"], 1)
                    self.assertEqual(counts["display_tokens"]["012/012"], 2)
                    self.assertEqual(counts["display_tokens"]["distinct/012"], 1)
                    self.assertEqual(counts["same_input"]["history"]["12"]["compared"], 3)
            self.assertEqual(self.run_once(0)["A"]["merge_full"], "cached")
            self.assertFalse(self.calls)

    def test_bad_task_kind_does_not_stop_later_entries(self):
        self.tasks[0].pop("kind")
        self.tasks.insert(4, {"id": "MissingKind"})
        q.check_table({"tasks": self.tasks})
        result = self.run_once(1)
        self.assertEqual(result["C1"]["audit"], "failed")
        self.assertEqual(result["C2"]["audit"], "success")
        self.assertEqual(result["B"]["merge_full"], "success")
        self.assertEqual(result["MissingKind"]["audit"], "failed")
        self.assertEqual(result["Next"]["audit"], "success")

    def test_worker_nonzero_does_not_open_gate(self):
        self.fault = ("A", "smoke")
        result = self.run_once(1)
        self.assertEqual(result["A"]["smoke"], "failed")
        self.assertEqual(result["A"]["merge_smoke"], "skipped")
        self.assertEqual(result["A"]["full"], "skipped")
        self.assertEqual(result["B"]["merge_full"], "success")
        self.assertFalse((self.args.out / "A/paired/smoke.json").exists())

    def test_short_window_preserves_cpu_and_blocks_workers(self):
        window = q.load_json(self.args.window)
        window["end"] = (datetime.now(timezone.utc)+timedelta(seconds=40)).isoformat()
        q.write_json(self.args.window, window)
        q.humaneval_repair.audit.side_effect = ValueError("来源损坏")
        result = self.run_once(1)
        self.assertEqual(result["C1"]["audit"], "failed")
        self.assertEqual(result["C2"]["audit"], "success")
        self.assertEqual(self.calls, [("A", "prepare"), ("B", "prepare")])
        self.assertEqual(result["A"]["smoke"], "blocked")
        self.assertEqual(result["B"]["smoke"], "blocked")
        self.assertEqual(result["Next"]["audit"], "success")

    def test_failed_full_merge_preserves_shards_for_retry(self):
        original = s.merge
        def fake_merge(out, stage, **kwargs):
            if out.parent.name == "A" and stage == "full":
                q.write_json(kwargs["destination"] / "full.json", {"status": "completed"})
                return {"status": "completed"}
            return original(out, stage, **kwargs)
        with patch.object(s, "merge", side_effect=fake_merge):
            result = self.run_once(1)
        self.assertEqual(result["A"]["merge_full"], "failed")
        self.assertFalse((self.args.out / "A/paired/full.json").exists())
        self.assertEqual(result["B"]["merge_full"], "success")
        self.assertEqual(self.run_once(0)["A"]["merge_full"], "success")
        self.assertFalse(self.calls)

    def test_false_zero_and_fake_merge(self):
        self.fault = ("A", "smoke", "empty")
        result = self.run_once(1)
        self.assertEqual(result["A"]["smoke"], "failed")
        self.fault = None
        folder = self.args.out / "A/paired"
        q.write_json(folder / "smoke.json", {"status": "completed"})
        result = self.run_once(1)
        self.assertEqual(result["A"]["merge_smoke"], "failed")
        self.assertNotIn(("A", "full"), self.calls)
        self.assertEqual(q.load_json(folder / "smoke.json"), {"status": "completed"})

    def test_partial_resume_and_tamper(self):
        self.fault = ("A", "full", "partial")
        with self.assertRaises(KeyboardInterrupt), redirect_stdout(StringIO()):
            q.run_queue(self.args, self.tasks)
        self.fault = None
        self.args.resume = True
        report = self.run_once(0)
        self.assertEqual(self.resumed, [(0, 1)])
        self.assertEqual(report["A"]["merge_smoke"], "cached")
        self.assertEqual(report["A"]["merge_full"], "success")
        path = self.args.out / "A/paired" / LABEL / "smoke/workers/worker_0/states.jsonl"
        with path.open("ab") as stream:
            stream.write(b"{")
        self.assertEqual(self.run_once(1)["A"]["smoke"], "failed")
        self.assertFalse(self.calls)

    def test_cpu_only_then_shared_window(self):
        self.args.execute_gpu = False
        result = self.run_once(1)
        self.assertEqual(self.calls, [("A", "prepare"), ("B", "prepare")])
        self.assertEqual(result["B"]["smoke"], "blocked")
        self.assertEqual(result["Next"]["audit"], "success")
        self.args.execute_gpu = True
        window = q.load_json(self.args.window)
        window["tasks"] = ["B"]
        q.write_json(self.args.window, window)
        result = self.run_once(1)
        self.assertEqual(result["A"]["smoke"], "blocked")
        self.assertEqual(result["B"]["merge_full"], "success")

    def test_dry_run_never_dispatches(self):
        args = ["queue", "--config", str(q.ROOT / "configs/supplement_queue.example.json"),
                "--dry-run", "--out", str(self.args.out), "--commit", COMMIT]
        with patch.object(q.sys, "argv", args), patch.object(q, "git_output", side_effect=[COMMIT, ""]), \
             redirect_stdout(StringIO()):
            self.assertEqual(q.main(), 1)
        q.launch.assert_not_called()
        q.humaneval_repair.audit.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_actual_subprocess_error_code(self):
        with (self.base / "lock").open("w") as lock, self.assertRaisesRegex(RuntimeError, "bad"):
            self.launch_real([("bad", ["invalid-test-command"], "")], self.base, lock.fileno())
        self.assertEqual(q.load_json(self.base / "bad.exit.json"), {"bad": 2})

    def test_no_arbitrary_commands_or_overlapping_outputs(self):
        with self.assertRaises(ValueError):
            q.check_table({"tasks": self.tasks + [self.tasks[-1]]})
        with self.assertRaises(ValueError):
            q.check_table({"tasks": self.tasks + [dict(id="../A", kind="scores")]})
        with self.assertRaises(ValueError):
            q.check_task(dict(id="Extra", kind="shell", input="ignored"), self.args.out)
        self.assertEqual(q.reserved_gpu("research_32b"), ["1", "2", "3"])
        self.assertEqual(q.reserved_gpu("zs_llama32_3b"), ["0", "1", "2", "3"])
