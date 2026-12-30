"""位置互异与显示相同。只使用合成轨迹、字节分词和本地假后端。"""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_pcr import DocRetriever, OrderGenerator, sample
from test_supplement import LABEL, plan_for
from work2 import placebo, rollout, supplement as s
from work2 import supplement_queue as queue


class Documents(DocRetriever):
    def __init__(self, contents):
        super().__init__()
        self.contents = contents

    def search(self, query, top_k):
        docs = super().search(query, top_k)
        for row, value in zip(docs, self.contents):
            row.update(title=value, contents=value+"\n"+value)
        return docs


class Generator(OrderGenerator):
    def initial_prompt(self, text, system=None):
        return text

    def generate(self, tokens, limit, seed):
        text = bytes(tokens).decode()
        if "<search>q</search>" not in text:
            out = "<search>q</search>"
        else:
            out = r"<answer>\boxed{Paris}</answer>" if "<result>" in text else "<answer>Paris</answer>"
        self.calls += 1
        return dict(text=out, token_ids=self.encode(out), finish_reason="stop")


def fixture(size, number, contents):
    style = "research" if size == 5 else "bounded"
    protocol = s.pcr.load_protocol(s.ROOT / f"configs/pcr_u1_{style}.json")
    data = dict(sample(), sample_id=f"case-{number}")
    retriever = Documents(contents)
    src = rollout.run_sample(data, Generator(), retriever, protocol["agent"], protocol["retrieval"])
    return src, protocol, retriever


def history(src, protocol, retriever, gen=None):
    return placebo.run_state(src, 1, placebo.ARM_GROUPS["h1"], gen or Generator(), retriever,
                             protocol["agent"], protocol["retrieval"])


class ObservationTest(unittest.TestCase):
    def test_position_display_and_tokens(self):
        for size, cases in ((3, (8, 6, 1)), (5, (10, 31, 80))):
            variants = [(0, "ABCDE", "distinct"), (0, "AABCD", "distinct"), (0, "AAAAA", "012")]
            variants.extend((number, "AABCD", pair) for number, pair in zip(cases, ("01", "02", "12")))
            for number, contents, expected in variants:
                src, protocol, retriever = fixture(size, number, contents)
                old = history(src, protocol, retriever)
                for mode in ("A", "B"):
                    with self.subTest(size=size, mode=mode, expected=expected, contents=contents):
                        record = s.make_state(LABEL, src, 1, mode, protocol, Generator(), old,
                                              ("S", "S"), {}, True, True)
                        inputs = record["input"]
                        self.assertEqual(inputs["identity"], dict(content=expected, display=expected, tokens=expected,
                                         visible=size, duplicate_content=contents != "ABCDE",
                                         distinct=expected == "distinct"))
                        self.assertEqual(len({inputs["specs"][k]["visible_sha256"]
                                              for k in s.observations.BASES}), 3)
                        self.assertEqual(len(record["new"]), 7)
                        self.assertEqual(len(record["h1_same_input"]),
                                         {"012": 3, "distinct": 0}.get(expected, 1))
                        for arm in ("perm_1", "perm_2"):
                            self.assertEqual(inputs["specs"][arm]["metadata"], old["arms"][arm]["metadata"])
                        self.assertEqual(record["group"], ["S", "S"])

    def test_explanation_required(self):
        src, proto, _ = fixture(3, 0, "ABC")
        orig = src["prefixes"][0]["observation_text"]
        with patch.object(placebo, "render", return_value=orig), self.assertRaisesRegex(ValueError, "显示字节"):
            s.inputs(src, 1, "A", proto, Generator())

        src, proto, _ = fixture(3, 8, "AAB")
        prefix = src["prefixes"][0]
        orders = [[0, 1, 2], [1, 0, 2], [2, 1, 0]]
        rendered = [placebo.render([prefix["visible_documents"][i] for i in order]).encode() for order in orders]
        tokens = [prefix["prefix_token_ids"] + list(view) for view in rendered]
        tokens[1][-1] += 1
        with self.assertRaisesRegex(ValueError, "相等关系"):
            s.observations.classify(prefix, orders, "bounded", rendered, tokens, Generator().encode)
        with self.assertRaisesRegex(ValueError, "未能"):
            s.observations.classify(prefix, orders, "bounded", rendered, [tokens[0]]*3, Generator().encode)
        src, proto, _ = fixture(3, 0, "AAA")
        with patch.object(placebo, "permutations_for", return_value=[[1, 0, 2]]*4), \
                self.assertRaisesRegex(ValueError, "位置排列"):
            s.inputs(src, 1, "A", proto, Generator())

    def test_token_only_equality(self):
        class Normalizing(Generator):
            def encode(self, text):
                return super().encode(text.replace("A  B", "A B"))

        for size, number in ((3, 8), (5, 10)):
            src, proto, retriever = fixture(size, number, ["A B", "A  B", "C", "D", "E"])
            old = history(src, proto, retriever, Normalizing())
            for mode in ("A", "B"):
                st = s.make_state(LABEL, src, 1, mode, proto, Normalizing(), old,
                                  ("S", "S"), {}, True, True)
                self.assertEqual(st["input"]["identity"], dict(visible=size, content="distinct",
                                 display="distinct", tokens="01",
                                 duplicate_content=False, distinct=False))
                self.assertIn("01", st["h1_same_input"])
                self.assertEqual(s.observations.counts([s.observations.frozen_row(st)])["display_tokens"],
                                 {"distinct/01": 1})
        self.assertTrue(s.observations.compatible("12", "012"))
        self.assertFalse(s.observations.compatible("12", "02"))

    def test_canonical_format_can_merge_different_contents(self):
        class EmptyBody(DocRetriever):
            def search(self, query, top_k):
                docs = super().search(query, top_k)
                for d, text in zip(docs, ("Alpha", "Alpha\n")):
                    d.update(title="Alpha", contents=text)
                return docs

        protocol = s.pcr.load_protocol(s.ROOT / "configs/pcr_u1_bounded.json")
        src = rollout.run_sample(dict(sample(), sample_id="case-8"), Generator(), EmptyBody(),
                                 protocol["agent"], protocol["retrieval"])
        h1 = history(src, protocol, EmptyBody())
        for mode in ("A", "B"):
            st = s.make_state(LABEL, src, 1, mode, protocol, Generator(), h1,
                              ("S", "S"), {}, True, True)
            self.assertEqual(st["input"]["identity"], dict(visible=3, content="distinct", display="01",
                             tokens="01", duplicate_content=False, distinct=False))
            self.assertEqual(s.observations.counts([s.observations.frozen_row(st)])["content_display"],
                             {"distinct/01": 1})
            self.assertNotEqual(st["input"]["specs"]["clean_a"]["visible_sha256"],
                                st["input"]["specs"]["perm_1"]["visible_sha256"])

    def test_tampered_order_and_history_rejected_even_when_all_equal(self):
        src, protocol, retriever = fixture(3, 0, "AAA")
        old = history(src, protocol, retriever)
        old["arms"]["perm_2"]["metadata"]["order"] = [0, 1, 2]
        with self.assertRaisesRegex(ValueError, "顺序"):
            s.make_state(LABEL, src, 1, "A", protocol, Generator(), old, ("S", "S"), {}, False, False)
        real_spec = placebo.arm_spec

        def switched(arm, *args):
            spec = real_spec(arm, *args)
            if arm == "perm_2":
                spec[0].reverse()
            return spec

        with patch.object(placebo, "arm_spec", side_effect=switched), self.assertRaisesRegex(ValueError, "排列"):
            s.inputs(src, 1, "A", protocol, Generator())
        src["prefixes"][0]["observed_document_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "IDs"):
            s.inputs(src, 1, "B", protocol, Generator())

    def test_execution_checks_before_generation(self):
        src, protocol, retriever = fixture(3, 8, "AAB")
        gen = Generator()
        frozen = s.inputs(src, 1, "A", protocol, gen)["specs"]["perm_1"]
        for field in ("visible_sha256", "input_sha256", "observation_sha256"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "实际文档"):
                placebo.run_branch(src, 1, "perm_1", gen, retriever, protocol["agent"], protocol["retrieval"],
                                   None, expected_input=dict(frozen, **{field: "f"*64}))
        self.assertEqual(gen.calls, 0)

    def test_equal_input_does_not_impute_scores(self):
        class Changed(Generator):
            def generate(self, tokens, limit, seed):
                row = super().generate(tokens, limit, seed)
                if self.calls == 4:  # 旧 H1 的第三顺序臂
                    text = "<answer>London</answer>"
                    row.update(text=text, token_ids=self.encode(text))
                return row

        src, protocol, retriever = fixture(3, 0, "AAA")
        old = history(src, protocol, retriever, Changed())
        for mode in ("A", "B"):
            reuse = {"perm_2": old} if mode == "B" else {}
            item = s.make_state(LABEL, src, 1, mode, protocol, Generator(), old,
                                ("S", "S"), reuse, False, False)
            self.assertEqual(item["h1_same_input"]["12"],
                             dict(continuation=True, raw=True, sem=True, f1=True))
            plan = dict(plan_for(src, mode, [item]), protocol=protocol)
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp) / LABEL / "full/workers/worker_0"
                directory.mkdir(parents=True)
                s.execute(plan, 0, [item], directory, [], {src["sample_id"]: src},
                          Generator(), s.AuditedRetriever(retriever, 3))
                record, = s.read_checkpoint(directory, plan, 0, [item], complete=True)
                bad = deepcopy(record)
                bad["identity"]["distinct"] = True
                with self.assertRaisesRegex(ValueError, "分类"):
                    s.verify_record(bad, item, plan, 0)
                bad = deepcopy(record)
                del bad["row"]["arms"]["clean_a"]["input_sha256"]
                with self.assertRaisesRegex(ValueError, "实际输入"):
                    s.verify_record(bad, item, plan, 0)
                rows, report = s.merge_agent(Path(tmp), plan)
                row, = rows.values()
                self.assertTrue(row["valid"])
                self.assertEqual(report["observations"]["same_input"]["history"]["12"]["raw"], 1)
                if mode == "B":
                    self.assertEqual(row["raw"]["perm_2"], 0)
                    self.assertTrue(row["same_input"]["effective"]["02"]["continuation"])
                    self.assertEqual(s.contrasts([row], "B", "raw", "S", resamples=0)
                                     ["review"]["all"]["N-O"]["estimate"], 1)
                else:
                    self.assertNotIn("perm_2", row["raw"])

    def test_reestimate_weights_alias_invalid_and_empty(self):
        for mode in ("A", "B"):
            (t, f), (u, g) = s.pairs(mode)
            values = {t: 0, f: 1, u: 1, g: 0, "perm_1": 1, "perm_2": 1}
            row = dict(agent=LABEL, dataset="hotpotqa", sample_id="x", group=["S", "S"],
                       valid=True, raw=values, sem=values, leaks={f: False, g: False})
            alias = dict(row, sample_id="y", leaks={f: True, g: False})
            invalid = dict(row, sample_id="z", valid=False)
            other = dict(row, sample_id="w", raw=dict(values, perm_2=0, **{t: 1, f: 0}))
            selected = [row, alias, invalid]
            primary = s.estimates([*selected, other], mode)
            filtered = s.estimates(selected, mode)
            queue.check_estimates(filtered, selected, mode)
            queue.check_estimates(s.estimates([], mode), [], mode)
            self.assertEqual(primary["raw_S_equal"]["target"], 4)
            self.assertEqual(filtered["raw_S_equal"]["target"], 3)
            self.assertEqual(filtered["raw_S_equal"]["review"]["no_alias"]["T-F"]["estimate"], 1)
            self.assertEqual(primary["raw_S_equal"]["review"]["no_alias"]["T-F"]["estimate"], 0)
            self.assertEqual(filtered["raw_S_equal"]["reflect"]["no_alias"]["T-F"]["n_states"], 2)
            if mode == "B":
                block = filtered["raw_S_weighted"]["review"]["no_alias"]
                self.assertEqual({v["n_states"] for v in block.values()}, {1})
                self.assertEqual(block["N-O"]["first"], 1)
                self.assertEqual(block["T-N"]["second"], 1)
                self.assertIsNone(filtered["raw_D_equal"]["review"]["all"]["N-O"]["estimate"])
                block["T-N"]["n_states"] += 1
                with self.assertRaisesRegex(ValueError, "共同分母"):
                    queue.check_estimates(filtered, selected, mode)
            else:
                self.assertEqual(filtered["raw_S_equal"]["reflect_minus_review"]["n_states"], 1)

    def test_new_answer_difference_reported_without_waiving_gate(self):
        class Changed(Generator):
            def generate(self, tokens, limit, seed):
                row = super().generate(tokens, limit, seed)
                if self.calls == 3:  # clean_a、clean_b 后的 perm_2
                    text = "<answer>London</answer>"
                    row.update(text=text, token_ids=self.encode(text))
                return row

        src, protocol, retriever = fixture(3, 0, "AAA")
        item = s.make_state(LABEL, src, 1, "B", protocol, Generator(), history(src, protocol, retriever),
                            ("S", "S"), {}, False, True)
        altered = deepcopy(item)
        altered["input"]["identity"].update(display="distinct", tokens="distinct", distinct=True)
        with self.assertRaisesRegex(ValueError, "计划分类"):
            s.observations.frozen_row(altered)
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ("smoke", "full"):
                plan = dict(plan_for(src, "B", [item]), protocol=protocol, stage=stage)
                folder = Path(tmp) / LABEL / stage / "workers/worker_0"
                folder.mkdir(parents=True)
                s.execute(plan, 0, [item], folder, [], {src["sample_id"]: src},
                          Changed(), s.AuditedRetriever(retriever, 3))
                if stage == "smoke":
                    rows, report = s.merge_agent(Path(tmp), plan)
                    counts = report["observations"]["same_input"]
                    self.assertEqual(counts["history"]["02"]["raw"], 0)
                    self.assertEqual(counts["replay"]["02"]["raw"], 1)
                    self.assertEqual(counts["effective"]["12"]["continuation"], 1)
                    self.assertEqual(next(iter(rows.values()))["raw"]["perm_2"], 0)
                else:
                    with self.assertRaisesRegex(ValueError, "复现率不足"):
                        s.merge_agent(Path(tmp), plan)
