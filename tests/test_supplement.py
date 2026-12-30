"""只用本地合成源、字节分词和确定性假后端。"""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_pcr import AGENT, RETRIEVAL, DocRetriever, OrderGenerator, source
from work2 import placebo, supplement as s

LABEL = "v03_3b_ppo"
PROTOCOL = dict(agent=AGENT, retrieval=RETRIEVAL)


def old(src, group="h1", turn=1):
    return placebo.run_state(src, turn, placebo.ARM_GROUPS[group], OrderGenerator(), DocRetriever(), AGENT, RETRIEVAL)


def state(src, mode, reused=(), repeat=False, turn=1):
    h1 = old(src, turn=turn)
    group = "S" if h1["arms"]["perm_1"]["em"] else "D"
    previous = {k: old(src, k, turn) if k != "perm_2" else h1 for k in reused}
    return s.make_state(LABEL, src, turn, mode, PROTOCOL, OrderGenerator(), h1, (group, group),
                        previous, repeat, True)


def plan_for(src, mode, states):
    return dict(mode=mode, protocol=PROTOCOL, stage="full", label=LABEL, run_id="test-run", states=states,
                gpus=["0"], question_ids=[src["sample_id"]])


class ProtocolTest(unittest.TestCase):
    def test_new_arms_and_old_defaults(self):
        self.assertFalse(any(a.startswith("perm2_") for g in placebo.ARM_GROUPS.values() for a in g))
        for size in (3, 5):
            src = source(3)
            prefix = src["prefixes"][0]
            prefix["visible_documents"] = DocRetriever().search("q", size)
            spec = lambda a: placebo.arm_spec(a, prefix, src, 1, OrderGenerator().encode, None)
            for t, f in s.pairs("B"):
                for a in (t, f):
                    docs, _, text, extra, m = spec(a)
                    self.assertEqual(docs, spec("perm_2")[0])
                    self.assertNotEqual(docs, spec("perm_1")[0])
                    self.assertEqual(text, spec(a.replace("perm2_", "perm1_"))[2])
                    self.assertTrue(text.endswith(placebo.PROTOCOL_SENTENCE + "\n\n"))
                    self.assertEqual(m["base_observation"], "perm_2")
                    self.assertEqual(extra, 0)
                self.assertEqual(len(spec(t)[2].encode()), len(spec(f)[2].encode()))

    def test_source_and_length_fail_closed(self):
        src = source(3)
        with patch.object(placebo, "filler_variant", return_value="wrong"):
            with self.assertRaises(ValueError):
                s.inputs(src, 1, "A", PROTOCOL, OrderGenerator())
        src["prefixes"][0]["prefix_token_ids"][0] += 1
        with self.assertRaises(ValueError):
            s.inputs(src, 1, "B", PROTOCOL, OrderGenerator())

    def test_old_sources_and_repetition(self):
        src = source(3)
        self.assertEqual(state(src, "A", ("as2", "as3"))["new"], [])
        self.assertEqual(state(src, "A", ("as2",))["new"], ["clean_a", "clean_b", "perm1_rfill_protocol"])
        self.assertEqual(len(state(src, "A", repeat=True)["new"]), 7)
        self.assertEqual(len(state(src, "B", ("perm_2",))["new"]), 6)
        self.assertEqual(len(state(src, "B")["new"]), 7)
        row = old(src)
        frozen = state(src, "B")
        row["arms"]["perm_2"]["metadata"]["order"] = row["arms"]["perm_1"]["metadata"]["order"]
        with self.assertRaises(ValueError):
            s.reference(row, frozen, ("perm_1", "perm_2"))

    def test_query_and_shard_guards(self):
        a = {"sample_id": "a", "target_turn": 1}
        b = dict(a, sample_id="b")
        plan = dict(gpus=["0", "1"], question_ids=["a", "b"], states=[a, b, dict(a, target_turn=2)])
        self.assertEqual([r["sample_id"] for r in s.assigned(plan, 0)], ["a", "a"])
        with self.assertRaises(ValueError):
            s.check_calls([dict(query="q", visible_sha256="b")], {"q": "a"})
        panel = {}
        k = (LABEL, "d", "q", 1)
        s.add(panel, k, 1, 1, 1)
        with self.assertRaises(ValueError):
            s.add(panel, k, 1, 1, 1)
        with self.assertRaises(ValueError):
            s.select(panel)

    def test_wrong_group_and_changed_reuse(self):
        with self.assertRaisesRegex(ValueError, "目标组"):
            state(source(0), "A")
        src = source(3)
        previous = old(src, "as2")
        previous["arms"]["perm1_review"]["continuation_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "未复现"):
            s.make_state(LABEL, src, 1, "A", PROTOCOL, OrderGenerator(), old(src), ("S","S"),
                         {"as2": previous}, False, False)

    def test_from_receipts_through_smoke_and_full(self):
        # 仅在测试中缩小题单，输入和历史运行按真实文件接口构造。
        src = source(3)
        protocol = s.pcr.load_protocol(s.ROOT / "configs/pcr_u1_bounded.json")
        k = (LABEL, src["dataset"], src["sample_id"], 1)
        groups = dict(A={k}, smoke_A={k}, old=set(), repeat={k})
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, out = base / "history", base / "run"
            d = root / LABEL
            for sub in ("sources", "pcr_plan", "pcr/workers/worker_0"):
                (d / sub).mkdir(parents=True)
            local = base / f"local.u1_{LABEL}.json"
            s.write_json(local, {"agent_checkpoint": str(base)})
            sources = d / "sources/sources.jsonl"
            sources.write_text(json.dumps(src)+"\n")
            old_file = d / "pcr/states.jsonl"
            old_file.write_text(json.dumps(old(src))+"\n")
            h = s.file_hash(old_file)
            path = d / "pcr_plan/plan.json"
            s.write_json(path, dict(protocol=protocol, protocol_sha256=s.sha(protocol),
                                    sources_sha256=s.file_hash(sources),
                                    states=[dict(dataset=k[1], sample_id=k[2], target_turn=1)]))
            s.write_json(d / "pcr/run_plan.json", dict(smoke=False, backend="vllm", assets={},
                         local_file_sha256=s.file_hash(local), plan_sha256=s.file_hash(path),
                         gpus=["0"], repository_commit="fixture"))
            s.write_json(d / "pcr/run_manifest.json", dict(status="completed", retrieval_drift=0,
                         states_sha256=h, recorded_states=1))
            s.write_json(d / "pcr/workers/worker_0/run_manifest.json",
                         dict(status="completed", retrieval_drift_this_session=0,
                              packages=dict(torch="x", transformers="x", vllm="x")))
            args = argparse.Namespace(root=root, out=out, configs=base, mode="A", reuse=[])
            with patch.object(s, "LABELS", {LABEL: {"stable": 1}}), patch.object(s, "SMOKE", [LABEL]), \
                 patch.object(s, "H1_RECEIPT", s.digest(f"{LABEL}\t{h}\n".encode())), \
                 patch.object(s, "select", return_value=groups), \
                 patch.object(s, "HASHES", {a: s.fingerprint([k]) for a in ("A", "smoke_A")}), \
                 patch.object(s, "git_output", return_value="fixture"), \
                 patch.object(s, "current_assets", return_value={}), \
                 patch.object(s.importlib.metadata, "version", return_value="x"), \
                 patch.object(s.as3_check, "TokenizerOnly", return_value=OrderGenerator()):
                s.prepare(args)
                before = {p: s.file_hash(p) for p in out.rglob("*") if p.is_file()}
                s.prepare(args, diagnose=True)
                self.assertEqual(before, {p: s.file_hash(p) for p in out.rglob("*") if p.is_file()})
                wrong = argparse.Namespace(**vars(args))
                wrong.reuse = ["as2"]
                with self.assertRaisesRegex(ValueError, "复用策略"):
                    s.prepare(wrong, diagnose=True)
                with self.assertRaises(FileNotFoundError):
                    s.load_plan(out, LABEL, "full")
                for stage in ("smoke", "full"):
                    plan = s.load_plan(out, LABEL, stage)
                    for i in range(4):
                        folder = out / LABEL / stage / "workers" / f"worker_{i}"
                        folder.mkdir(parents=True)
                        s.execute(plan, i, s.assigned(plan, i), folder, [], {k[2]: src},
                                  OrderGenerator(), s.AuditedRetriever(DocRetriever(), 3))
                    s.merge(out, stage)
                report = s.load_json(out / "full.json")
                self.assertEqual(report["estimates"]["raw_S_equal"]["target"], 1)
                self.assertEqual(report["distinct_estimates"], report["estimates"])
                changed = s.load_json(out / LABEL / "plan.json")
                changed["states"][0]["input"]["identity"]["distinct"] = False
                s.write_json(out / LABEL / "plan.json", changed)
                with self.assertRaisesRegex(ValueError, "计划重建"):
                    s.prepare(args, diagnose=True)
                with (out / LABEL / "plan.json").open("a") as f:
                    f.write(" ")
                with self.assertRaises(ValueError):
                    s.load_plan(out, LABEL, "full")

    def test_stream_resume_merge(self):
        src = source(21)
        for mode, reuse in (("A", ("as2", "as3")), ("B", ("perm_2",)), ("B", ())):
            states = [state(src, mode, reuse), state(src, mode, turn=2)]
            plan = plan_for(src, mode, states)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / LABEL / "full/workers/worker_0"
                folder.mkdir(parents=True)
                def run(done):
                    s.execute(plan, 0, states, folder, done, {src["sample_id"]: src}, OrderGenerator(),
                              s.AuditedRetriever(DocRetriever(), 3))
                with patch.object(s, "inputs", side_effect=[states[0]["input"], ValueError("interrupt")]):
                    with self.assertRaisesRegex(ValueError, "interrupt"):
                        run([])
                done = s.read_checkpoint(folder, plan, 0, states)
                self.assertEqual(len(done), 1)
                run(done)
                rows, report = s.merge_agent(Path(tmp), plan)
                self.assertEqual(len(rows), 2)
                self.assertEqual(report["mismatches"], 0)
                records = s.read_checkpoint(folder, plan, 0, states, True)
                for field in ("run_id", "state_sha256", "worker"):
                    bad = dict(records[1], **{field: None})
                    with self.assertRaises(ValueError):
                        s.verify_record(bad, states[1], plan, 0)
                for attr in ("missing", "order", "length"):
                    bad = deepcopy(records[1])
                    arms = bad["row"]["arms"]
                    name = s.pairs(mode)[0][1]
                    if attr == "missing":
                        del arms[name]
                    elif attr == "order":
                        arms[name]["metadata"]["order"] = [0, 1, 2]
                    else:
                        arms[name]["metadata"]["instruction_tokens"] += 1
                    with self.assertRaises(ValueError):
                        s.verify_record(bad, states[1], plan, 0)
                with self.assertRaises(ValueError):
                    s.verify_record(records[0], states[1], plan, 0)
                with (folder / "states.jsonl").open("ab") as stream:
                    stream.write(b"{")
                with self.assertRaises(ValueError):
                    s.read_checkpoint(folder, plan, 0, states)

    def test_alias_and_same_denominator(self):
        src = source(3)
        rec = dict(agent=LABEL, sample_id=src["sample_id"], dataset=src["dataset"], group=["D","D"], valid=True,
                   raw=dict(perm_1=0, perm_2=1, perm2_review=0, perm2_fill_protocol=1,
                            perm2_reflect=1, perm2_rfill_protocol=0),
                   leaks=dict(perm2_fill_protocol=False, perm2_rfill_protocol=False))
        leak = deepcopy(rec)
        leak["leaks"]["perm2_fill_protocol"] = True
        leak["raw"]["perm_2"] = 0
        report = s.contrasts([rec, leak], "B", "raw", "D", resamples=5)
        block = report["review"]["no_alias"]
        self.assertEqual({x["n_states"] for x in block.values()}, {1})
        self.assertEqual(block["T-N"]["estimate"], -1)
        self.assertEqual(report["reflect"]["no_alias"]["T-F"]["n_states"], 2)
