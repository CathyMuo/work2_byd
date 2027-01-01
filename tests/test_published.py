"""全用临时目录和合成输入，不加载模型、外部仓或真实终局。"""
import contextlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from work2.published import assets, cua, metrics, pipeline, replay
from work2.published.common import Blocked, bind, digest, read, sha, write
from work2.published.__main__ import cli


class Published(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.out = self.root / "new"
        self.item = {"question": "3", "_id": "3", "answer": "yes"}
        self.engine = replay.Synthetic()

    def invoke(self, *argv):
        with contextlib.redirect_stdout(StringIO()), contextlib.redirect_stderr(StringIO()):
            return cli(["--out", str(self.out), *argv])

    def test_margins(self):
        r = cua.tables()
        self.assertFalse(r["paired"])
        self.assertIsNone(r["harm"])
        for cut, delta, ratio in [("root_before", 15.97, 46.51), ("continue_51", 13.19, 48.65)]:
            s = r["tables"][cut]
            self.assertEqual((round(s["delta_pp"], 2), round(s["control_over_full_pct"], 2)), (delta, ratio))
            self.assertIsNone(s["paired_missing"])
        self.assertEqual(cua.gate()["state"], "blocked")
        self.assertIsNone(cua.gate()["launcher"])

    @staticmethod
    def packet():
        parents, results = [], []
        for i in range(144):
            p = {"cut": "continue_51", "step": 51, "initial": False,
                 **{k: digest([k, i]) for k in ("task", "attempt", "snapshot", "prefix")}}
            parents.append(p)
            for a, n in [("control", 18), ("full", 37)]:
                results.append({"parent": digest(p), "arm": a, "success": i < n,
                                "input": digest([a, i]), "terminal": digest([i, a])})
        return parents, results

    def test_cua_pairs_missing_duplicates(self):
        p, rows = self.packet()
        s = cua.assess(p, rows, "author")["continue_51"]
        self.assertEqual(s["full_only"], 19)
        self.assertTrue(s["matches_published_counts"])
        s = cua.assess(p, rows[1:], "factory")["continue_51"]
        self.assertEqual((s["n"], s["missing_pairs"]), (143, 1))
        self.assertIsNone(s["matches_published_counts"])
        self.assertEqual(s["delta_bounds_pp"], [100*19/144, 100*20/144])
        for roster, arms in [(p[:-1], rows), (p, rows+rows[:1]),
                             (p, [dict(rows[0], parent="unknown")]),
                             (p, [dict(rows[0], success=1)])]:
            with self.assertRaises(Blocked):
                cua.assess(roster, arms, "author")

    def test_cua_extension_requires_same_environment(self):
        p, _ = self.packet()
        one = p[0]
        rows = [dict(parent=digest(one), arm=a, success=a == "R", budget=10,
                     tokens=10 if a == "N" else 18, restored_snapshot=one["snapshot"],
                     history=one["prefix"], input=digest(a), terminal=digest(a+"end"),
                     **{k: digest(k) for k in ("visual_policy", "protocol", "decoder")}) for a in "RNF"]
        data = cua.extension(p, rows)["continue_51"]
        self.assertEqual(data["missing"], 143)
        self.assertEqual(data["delta_pp"]["F"], 100)
        for changes in (dict(tokens=17), dict(visual_policy=digest(2)), dict(history=digest(4))):
            with self.assertRaises(Blocked):
                cua.extension(p, rows[:2]+[dict(rows[2], **changes)])

    def test_receipt_whitelist(self):
        folder = self.root / "packet"
        p, rows = self.packet()
        write(folder / "parents.json", p)
        write(folder / "outcomes.json", rows)
        write(folder / "evidence.json", {k: digest(k) for k in cua.PROOFS})
        write(folder / "manifest.json", {"schema": "work2.cua.v1", "kind": "synthetic",
                                          "files": {k: sha(folder / k) for k in cua.FILES}})
        self.assertEqual(cua.receive(folder)["declared_source"], "synthetic")
        write(folder / "extra.json", {})
        with self.assertRaises(Blocked):
            cua.receive(folder)
        (folder / "extra.json").unlink()
        write(folder / "outcomes.json", [])
        with self.assertRaises(Blocked):
            cua.receive(folder)

    def test_data_only(self):
        parse = replay.action
        self.assertEqual(parse('{"predicted_answer":"ok","generated_query":"None"}'), (None, "ok", "json"))
        self.assertEqual(parse("{'predicted_answer': 'a', 'query': ['q'],}"), ("q", "a", "literal"))
        for bad in ("{}", '{"predicted_answer": open("hidden")}', "{'query':1+2}", "broken",
                    '{"predicted_answer":1,"predicted_answer":2}', '{"predicted_answer": []}'):
            self.assertEqual(parse(bad)[2], "invalid")

    def test_fork_and_full_input(self):
        p = replay.initial(self.engine, self.item, "plan")
        self.assertEqual(set(p["inputs"]), set("RNF"))
        self.assertEqual(len(p["inputs"]["R"]), len(p["inputs"]["F"]))
        self.assertNotEqual(p["inputs"]["R"], p["inputs"]["F"])
        self.assertLess(len(p["inputs"]["N"]), len(p["inputs"]["F"]))
        before = digest(p)
        for arm in "RNFU":
            result = replay.branch(self.engine, self.item, p, arm)
            self.assertEqual(result["parent"], p["key"])
            self.assertEqual(before, digest(p))
        p["inputs"]["R"][0] = 42
        with self.assertRaises(Blocked):
            replay.branch(self.engine, self.item, p, "R")

    def test_no_match_and_nontrigger(self):
        with patch.object(replay, "protected", return_value=True):
            p = replay.initial(self.engine, self.item, "plan")
        self.assertNotIn("F", p["inputs"])
        data = metrics.summarize([(p, {})], 2, True)
        self.assertEqual(data["missing"]["no_exact_filler"], 1)
        self.assertEqual(data["all_questions"]["N"]["bounds_pp"], [-100, 100])
        p = replay.initial(self.engine, dict(self.item, question="8"), "plan")
        self.assertFalse(p["fork"])

    def test_signs_and_denominators(self):
        rows = [(0, dict(R=1, F=0, N=1)), (1, dict(R=0, F=1, N=0)),
                (1, dict(R=1, F=1, N=1))]
        diff = metrics.differences(rows)["F"]
        self.assertEqual(diff["repair"]["delta_pp"], 100)
        self.assertEqual(diff["excess_harm"]["delta_pp"], 50)
        self.assertEqual(diff["net"]["delta_pp"], 0)
        self.assertIsNone(metrics.transition(rows[:1], "R")["harm_pct"])

    def test_independent_and_resumable(self):
        args = ["--stage", "synthetic", "--cua-package", str(self.root / "absent")]
        self.assertEqual(self.invoke(*args), 1)
        status = read(self.out / "last.json")
        self.assertEqual(status["tasks"]["rag"]["state"], "complete")
        report = read(self.out / "rag/pilot.json")
        self.assertFalse(report["eligible_for_review"])
        self.assertEqual(report["metrics"]["parents"], 32)
        self.assertNotIn("fixture", json.dumps(report))
        with patch.object(replay.Synthetic, "generate", side_effect=AssertionError):
            self.assertEqual(self.invoke(*args), 1)
        self.assertEqual(report, read(self.out / "rag/pilot.json"))
        with self.assertRaises(Blocked):
            self.invoke("--stage", "pilot")

    def test_failed_first_task_still_runs_next(self):
        with patch.object(cua, "gate", side_effect=RuntimeError):
            self.assertEqual(self.invoke("--stage", "synthetic", "--arms", "parent"), 3)
        self.assertEqual(read(self.out / "cua/synthetic.status.json")["state"], "failed")
        self.assertTrue((self.out / "rag/pilot.json").exists())

    def test_arms_resume_corruption(self):
        args = ["--task", "rag", "--stage", "synthetic"]
        self.assertEqual(self.invoke(*args, "--arms", "N"), 2)
        path = self.out / "rag/rows/0001/N.json"
        before = path.stat().st_mtime_ns
        self.assertEqual(self.invoke(*args, "--arms", "RFU"), 0)
        self.assertEqual(path.stat().st_mtime_ns, before)
        write(path, {"broken": True})
        self.assertEqual(self.invoke(*args), 2)
        self.assertEqual(read(path), {"broken": True})

    def test_reject_old_out_and_missing(self):
        write(self.out / "queue.json", {"prior": True})
        with self.assertRaises(Blocked):
            self.invoke()
        self.assertFalse((self.out / "published.json").exists())
        self.out = self.root / "other"
        self.assertEqual(self.invoke("--stage", "preflight"), 3)
        self.assertTrue((self.out / "cua/tables.json").exists())
        with self.assertRaises(Blocked):
            assets.inventory(assets.ROOT / "configs/published_assets.example.json")

    def test_pending_and_changed_plan(self):
        with patch.object(assets, "read", return_value={"status": "proposed"}):
            with self.assertRaises(Blocked):
                assets.release()
        path = self.root / "plan.json"
        bind(path, {"frozen": True})
        with self.assertRaises(Blocked):
            bind(path, {"frozen": False})

    def test_synthetic_not_a_source(self):
        args = ["--task", "rag", "--stage", "synthetic"]
        self.assertEqual(self.invoke(*args), 0)
        plan = read(self.out / "rag/plan.json")
        plan["mode"] = "public_extension"
        with self.assertRaises(Blocked):
            pipeline.run(self.out / "rag", plan, None, 32, "", True, audit_only=True)

    def test_underlying_failure_cannot_be_a_subanswer(self):
        from types import SimpleNamespace
        from work2.published.upstream import Engine

        class CatchingModule:
            def __call__(self, query, docs, **kwargs):
                try:
                    return self.llm.generate([])[0]
                except Exception as e:
                    return type(e).__name__ + ": " + str(e)
        engine = Engine.__new__(Engine)
        engine.api = SimpleNamespace(RAGModule=CatchingModule, rag_system_prompt="", rag_user_template="")
        engine.tokens = lambda *a: [123]
        with patch.object(engine, "generate", side_effect=Blocked("context")):
            with self.assertRaisesRegex(Blocked, "context"):
                engine.subquestion("q", "x", [], [])
        with patch.object(engine, "generate", return_value="a"):
            self.assertEqual(engine.subquestion("q", "x", [], []), "a")

    def test_order_does_not_change_primary(self):
        p = replay.initial(self.engine, self.item, "plan")
        arms = {a: replay.branch(self.engine, self.item, p, a) for a in "RNFU"}
        before = metrics.summarize([(p, arms)], 1, True)
        arms["O"] = replay.branch(self.engine, self.item, p, "O")
        ids = [d["id"] for d in p["docs"]]
        observed = arms["O"]["trace"][0]["order"]
        self.assertCountEqual(observed, ids)
        self.assertNotEqual(observed, ids)
        after = metrics.summarize([(p, arms)], 1, True)
        self.assertEqual(before["differences_on_S"], after["differences_on_S"])
        self.assertEqual(after["order_diagnostic"]["complete"], 1)
