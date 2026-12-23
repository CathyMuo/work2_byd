"""CPU tests for AS3 (research/AS3_PROTOCOL.md): prompts, arms, configs, start-up checks, analysis, judge, label reader, summaries."""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from work2 import as3, as3_check, human_labels, judge, pcr
from work2.as1u1n import AGENTS
from work2.common import ROOT, file_hash, load_json, write_json
from work2.placebo import (ARM_GROUPS, AS3_PROMPTS, PROTOCOL_SENTENCE, REFLECT_FILLER_ARMS, REFLECT_PROMPT, REVIEW_PROMPT, SAMPLED_ARMS,
                           run_state)
from test_as2 import SampleGenerator, arm, st, write_run
from test_pcr import AGENT, RETRIEVAL, DocRetriever, OrderGenerator, source

VARIANTS = ("bounded", "official", "research", "stepsearch")
spec = importlib.util.spec_from_file_location("summarize_outcome_breakdown", ROOT / "scripts" / "summarize_outcome_breakdown.py")
breakdown = importlib.util.module_from_spec(spec)
spec.loader.exec_module(breakdown)


class ArmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src, cls.g = source(), OrderGenerator()
        cls.arms = run_state(cls.src, 1, ARM_GROUPS["as3"], cls.g, DocRetriever(), AGENT, RETRIEVAL)["arms"]

    def test_registered_sizes(self):
        self.assertEqual((len(ARM_GROUPS["as3"]), len(set(ARM_GROUPS["as3"]))), (22, 22))
        self.assertEqual(len(ARM_GROUPS["as3s"]) - len(SAMPLED_ARMS) + 4 * len(SAMPLED_ARMS), 27)
        e = load_json(as3_check.EXPECTED)
        self.assertEqual(set(e["agents"]), set(AGENTS))
        for k in ("states", "degraded", "stable"):
            self.assertEqual(sum(a[k] for a in e["agents"].values()), e["totals"][k])
        n = {a: x["degraded"] + e["stable_sample"] for a, x in e["agents"].items()}
        self.assertEqual((sum(n.values()), 22 * sum(n.values())), (3034, 66748))
        self.assertEqual(27 * sum(n[a] for a in as3.NEW_SAMPLED_AGENTS), 58239)

    def test_every_inserted_text_matches_its_prompt_and_sits_on_perm_1(self):
        length = lambda t: len(self.g.encode(t))
        for name, text in AS3_PROMPTS.items():
            p, f = self.arms["perm1_" + name]["metadata"], self.arms["perm1_neutral_" + name]["metadata"]
            self.assertEqual(p["instruction"], text)
            self.assertEqual(length(f["instruction"]), length(text))
            self.assertNotIn("review", f["instruction"])
            self.assertEqual((p["base_observation"], f["base_observation"]), ("perm_1", "perm_1"))
        for a in REFLECT_FILLER_ARMS:
            self.assertEqual(length(self.arms[a]["metadata"]["instruction"]), length(REFLECT_PROMPT))
        shuffled = self.arms["perm1_rfill_shuffled"]["metadata"]["instruction"].split()
        self.assertTrue(set(shuffled[:-1]) <= set(REFLECT_PROMPT.split()))   # the last word may be cut to match the length
        self.assertNotEqual(shuffled[:5], REFLECT_PROMPT.split()[:5])

    def test_no_protocol_prompts_drop_only_that_sentence(self):
        for m, text in (("review", REVIEW_PROMPT), ("reflect", REFLECT_PROMPT)):
            cut = AS3_PROMPTS[m + "_np"]
            self.assertEqual(len(text) - len(cut), len(PROTOCOL_SENTENCE))
            self.assertEqual(text, cut[:-2] + PROTOCOL_SENTENCE + "\n\n")
            for w in ("_w1", "_w2"):
                self.assertTrue(AS3_PROMPTS[m + w].endswith(PROTOCOL_SENTENCE + "\n\n"))

    def test_protocol_quotes_the_exact_texts(self):
        text = (ROOT / "research" / "AS3_PROTOCOL.md").read_text(encoding="utf-8")
        for t in [REVIEW_PROMPT, REFLECT_PROMPT] + [v for k, v in AS3_PROMPTS.items() if not k.endswith("_np")]:
            self.assertIn("> " + t.strip() + "\n", text)
        for published in ("Assume that this answer could be either correct or incorrect. Review the answer carefully and report any serious problems you find.",
                          "Review your previous answer and find problems with your answer", "Based on the problems you found, improve your answer"):
            self.assertIn("`" + published + "`", text)

    def test_shared_arms_identical_to_main_run(self):
        shared = ("clean_a", "perm_1", "perm1_reflect", "perm1_neutral_reflect")
        old = run_state(self.src, 1, ARM_GROUPS["h1"], OrderGenerator(), DocRetriever(), AGENT, RETRIEVAL)["arms"]
        self.assertEqual({a: old[a] for a in shared}, {a: self.arms[a] for a in shared})

    def test_configs_change_only_group_scope_and_sampling(self):
        rest = lambda p: {k: x for k, x in p.items() if k not in ("arm_group", "scope", "sampling")}
        sampling = load_json(ROOT / "configs" / "as2s_bounded.json")["sampling"]
        for v in VARIANTS:
            old = load_json(ROOT / "configs" / "as2_{}.json".format(v))
            for kind in ("as3", "as3s"):
                p = pcr.load_protocol(ROOT / "configs" / "{}_{}.json".format(kind, v))
                self.assertEqual((p["arm_group"], rest(p)), (kind, rest(old)))
                self.assertEqual(p.get("sampling"), sampling if kind == "as3s" else None)


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.src = source(1)
        self.plan = {"states": [{"sample_id": self.src["sample_id"], "target_turn": t} for t in (1, 2)], "protocol": {
            "agent": AGENT, "retrieval": RETRIEVAL, "arm_group": "as3"}}

    def tokens(self, src):
        problems = []
        out = as3_check.check_tokens(self.plan, {src["sample_id"]: src}, OrderGenerator(), ARM_GROUPS["as3"][2:], problems)
        return out, problems

    def test_tokens_pass_then_catch_a_changed_prefix(self):
        out, problems = self.tokens(self.src)
        self.assertEqual((problems, out["failed"], out["texts_checked"]), ([], 0, 40))
        bad = json.loads(json.dumps(self.src))
        bad["prefixes"][1]["prefix_token_ids"][3] += 1
        out, problems = self.tokens(bad)
        self.assertEqual((out["failed"], len(problems)), (1, 1))

    def test_retrieval_drift_and_dead_service(self):
        problems = []
        self.assertEqual(as3_check.check_retrieval(self.plan, {self.src["sample_id"]: self.src}, DocRetriever(), problems)["drift"], 0)
        self.assertEqual(problems, [])

        class Swapped(DocRetriever):
            def search(self, query, top_k):
                d = super().search(query, top_k)
                return [d[1], d[0]] + d[2:]

        class Dead:
            def search(self, query, top_k):
                raise OSError("refused")
        for service in (Swapped(), Dead()):
            problems = []
            as3_check.check_retrieval(self.plan, {self.src["sample_id"]: self.src}, service, problems)
            self.assertEqual(len(problems), 1)

    def test_deployment_memory_and_counts(self):
        problems, notes = [], []
        as3_check.check_deployment([{"pid": 1, "faiss_gpu_flag": True, "visible_count": 4}, {"pid": 2, "faiss_gpu_flag": True, "visible_count": None}], 4, problems, notes)
        self.assertEqual(problems, [])
        as3_check.check_deployment([{"pid": 1, "faiss_gpu_flag": False, "visible_count": 4}, {"pid": 2, "faiss_gpu_flag": True, "visible_count": 1}], 4, problems, notes)
        self.assertEqual(len(problems), 2)
        problems = []
        as3_check.check_gpus({"0": (70, 80), "1": (50, 80)}, ["0", "1", "2"], .75, problems, notes)
        self.assertEqual(len(problems), 2)
        plan = {"selected_from": {"available": {"degraded": 3, "stable": 200, "clean_wrong": 9}, "selected": {"degraded": 3, "stable": 100, "clean_wrong": 0}},
                "protocol": {"arm_group": "as3"}}
        e = {"stable_sample": 100, "wrong_sample": 0, "agents": {"a": {"states": 212, "degraded": 3, "stable": 200}}}
        problems = []
        as3_check.check_plan("a", "as3", plan, problems, e)
        self.assertEqual(problems, [])
        e["agents"]["a"]["degraded"] = 4
        as3_check.check_plan("a", "as3s", plan, problems, e)
        self.assertEqual(len(problems), 2)                     # degraded count, arm group
        plan["selected_from"]["selected"]["stable"] = 99
        as3_check.check_plan("a", "as3s", plan, problems, e)
        self.assertEqual(len(problems), 5)                     # the same two and the sample size


H1_ARMS = ("perm_2", "perm1_review", "perm1_neutral", "perm1_reflect", "perm1_neutral_reflect")


def panel(root, label, change=None, drop=()):
    """8 degraded and 8 sampled stable states (of 80). Known effects: see AnalysisTests. change(kind, i, set, arms) edits arms."""
    main, new, sampled = [], [], []
    for i in range(16):
        deg, ds = i < 8, "nq" if i % 2 else "hotpotqa"
        half = int(i % 4 < 2)                                  # right on half of the states
        good = (lambda p: p) if deg else (lambda p: 1)         # stable: right unless changed below
        base = {"clean_a": arm(1, "c"), "clean_b": arm(1, "c"), "perm_1": arm(int(not deg), "p")}
        o = dict(base, perm_2=arm(good(half)), perm1_review=arm(good(1)), perm1_neutral=arm(good(half)),
                 perm1_reflect=arm(good(1), "r"), perm1_neutral_reflect=arm(good(half), "nr"))
        a = {k: v for k, v in o.items() if k not in ("perm_2", "perm1_review", "perm1_neutral")}
        for k in ARM_GROUPS["as3"][5:]:
            a[k] = arm(good(half if "neutral" in k or "rfill" in k else 1))
        many = lambda n: {"samples": [arm(int(j < n)) for j in range(4)]}
        s = dict(base, **{k: many(4 if not deg or not ("neutral" in k or k in ("s_perm1", "s_perm2")) else 2) for k in SAMPLED_ARMS})
        if change:
            for kind, x in (("pcr", o), ("as3", a), ("as3s", s)):
                change(kind, i, "D" if deg else "S", x)
        main.append(st(i, ds, o)); new.append(st(i, ds, a)); sampled.append(st(i, ds, s))
    kind = "as2s" if label in as3.SAMPLED_AGENTS else "as3s"
    for name, rows in (("pcr", main), ("as3", new), (kind, sampled)):
        if name in drop:
            continue
        write_run(root / label / name, rows)
        if name != "pcr":
            (root / label / (name + "_plan")).mkdir()
            write_json(root / label / (name + "_plan") / "plan.json", {"selected_from": {
                "available": {"degraded": 8, "stable": 80, "clean_wrong": 5}, "selected": {"degraded": 8, "stable": 8, "clean_wrong": 0}}})


class AnalysisTests(unittest.TestCase):
    def analyze(self, change=None, drop=None, agents=AGENTS):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(as3, "git_output", return_value="fixture"):
            for a in agents:
                panel(Path(tmp), a, change, (drop or {}).get(a, ()))
            report, rows = as3.analyze(Path(tmp), 40)
            as3.write_outcomes(Path(tmp) / "o.csv", rows["a"], as3.JOINED + ARM_GROUPS["as3"][2:], 1)
            return report, rows, (Path(tmp) / "o.csv").read_text(encoding="utf-8"), as3.markdown(report)

    def test_known_effects_and_favourable_readings(self):
        def change(kind, i, group, x):                         # the protocol sentence breaks two stable states of eight
            if group == "S" and i in (8, 9):
                for k in ("perm1_review", "perm1_reflect"):
                    if k in x:
                        x[k] = arm(0, "r")
        r, rows, text, md = self.analyze(change)
        self.assertTrue(r["part_a"]["gate"]["decided"] and r["part_b"]["gate"]["decided"])
        p = r["part_a"]["pooled"]["raw"]
        self.assertEqual((p["degraded"], p["stable"], p["stable_represented"]), (14 * 8, 14 * 8, 14 * 80))
        for v in p["fillers"]["variants"].values():
            self.assertAlmostEqual(v["reflect_minus_v"]["estimate"], .5)
            self.assertAlmostEqual(v["harm_reflect_over_v"]["estimate"], .25)
        self.assertAlmostEqual(p["fillers"]["variants"]["prose"]["v_over_reflect"]["estimate"], .5)
        x = p["protocol"]["review"]
        self.assertAlmostEqual(x["harm_with"]["estimate"], .25)
        self.assertAlmostEqual(x["harm_without"]["estimate"], 0)
        self.assertAlmostEqual(x["harm_change"]["estimate"], -.25)
        self.assertAlmostEqual(p["wording"]["reflect"]["repair_mean"]["estimate"], .5)
        self.assertAlmostEqual(p["wording"]["reflect"]["repair_new_mean"]["estimate"], .5)
        a = r["part_a"]["readings"]["raw"]
        self.assertTrue(a["A1"] and all(a["A3"].values()))
        b = r["part_b"]["pooled"]["raw"]["review"]
        self.assertAlmostEqual(b["repair_minus_filler"]["estimate"], .5)
        self.assertEqual(r["part_b"]["readings"]["sem"], {"review": True, "reflect": True})
        self.assertEqual(r["part_b"]["new_agents_only"]["raw"]["degraded"], 10 * 8)
        self.assertIn(as3.TEXT_A1[True], md)
        # released rows: ids and digits only
        body = list(csv.reader(text.splitlines()[1:]))
        self.assertEqual(len(body), 1 + 14 * 16)
        self.assertNotIn("Paris", text); self.assertNotIn("Rome", text)
        self.assertEqual({len(x[7]) for x in body[1:]}, {3 + 20})

    def test_one_filler_as_good_as_reflection_flips_a1_only(self):
        def change(kind, i, group, x):
            if "perm1_rfill_prose" in x and group == "D":
                x["perm1_rfill_prose"] = arm(1)
        r, _, _, md = self.analyze(change)
        a = r["part_a"]["readings"]["raw"]
        self.assertEqual(a["A1_each"], {"p2": True, "prose": False, "protocol": True, "punct": True, "syntax": True})
        self.assertFalse(a["A1"])
        self.assertEqual(a["A2"], {"review": False, "reflect": False})
        self.assertIn(as3.TEXT_A1[False], md)

    def test_leaking_filler_leaves_only_its_own_contrast(self):
        def change(kind, i, group, x):
            if "perm1_rfill_prose" in x and i == 0:
                x["perm1_rfill_prose"] = arm(1, metadata={"leaks_answer": True})
        v = self.analyze(change)[0]["part_a"]["pooled"]["raw"]["fillers"]["variants"]
        self.assertEqual((v["prose"]["leaks"], v["prose"]["reflect_minus_v"]["n_states"], v["punct"]["reflect_minus_v"]["n_states"]), (14, 98, 112))

    def test_no_reading_without_every_agent_or_reproduction(self):
        r, _, _, md = self.analyze(drop={"research_32b": ("as3",)})
        self.assertIsNone(r["part_a"]["readings"]); self.assertIsNotNone(r["part_b"]["readings"])
        self.assertEqual(r["part_a"]["gate"]["missing_agents"], ["research_32b"])
        self.assertIn("不作判定", md)

        def drifted(kind, i, group, x):
            if kind == "as3" and i == 0:
                x["perm1_reflect"] = arm(1, "other")
        r = self.analyze(drifted)[0]
        self.assertIsNone(r["part_a"]["readings"])
        self.assertEqual(len(r["part_a"]["gate"]["below_reproduction_bound"]), 14)

    def test_new_runs_join_the_real_main_run(self):
        """States produced by run_state itself, so names and metadata are the runner's."""
        src = [source(i, d) for d in ("hotpotqa", "nq") for i in range(4)]
        g = lambda: SampleGenerator()
        sampling = {"temperature": 1.0, "top_p": 1.0, "k": 4}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "v03_3b_grpo"
            for kind, group in (("pcr", "h1"), ("as3", "as3"), ("as3s", "as3s")):
                extra = {"sampling": sampling} if kind == "as3s" else {}
                write_run(d / kind, [run_state(s, 1, ARM_GROUPS[group], g(), DocRetriever(), AGENT, RETRIEVAL, **extra) for s in src])
                if kind != "pcr":
                    (d / (kind + "_plan")).mkdir()
                    write_json(d / (kind + "_plan") / "plan.json", {"selected_from": {"available": {"stable": 0}, "selected": {"stable": 0}}})
            for kind, arms in (("as3", ARM_GROUPS["as3"][2:]), ("as3s", SAMPLED_ARMS)):
                rows, flow = as3.panel(Path(tmp), "v03_3b_grpo", kind)
                self.assertEqual((flow["rows"], flow["not_in_main_run"]), (8, 0))
                self.assertTrue(all(set(arms) | set(as3.JOINED) <= set(r["raw"]) for r in rows))


class JudgeTests(unittest.TestCase):
    def test_prompt_hides_everything_but_question_gold_and_answer(self):
        item = {"question": "Who {answer}?", "gold": ["Ann {gold}", "A. B."], "answer": "{question}"}
        text = judge.render(item)
        self.assertIn("Question: Who {answer}?\nAccepted answers: Ann {gold} | A. B.\nCandidate answer: {question}\n", text)
        self.assertEqual([judge.parse(t) for t in ("YES", " no.\n", "**Unsure**", "The answer", "", "YES, because")],
                         ["YES", "NO", "UNSURE", "INVALID", "INVALID", "YES"])

    def test_collect_then_margins(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(judge, "git_output", return_value="fixture"), \
             mock.patch.object(judge, "AGENTS", AGENTS[:2]):
            root = Path(tmp) / "u1"
            for a in AGENTS[:2]:
                panel(root, a)
                rows = [dict(json.loads(x), question="Where?") for x in (root / a / "pcr" / "states.jsonl").read_text().splitlines()]
                rows[0]["arms"]["perm1_review"].update(status="malformed_action", final_answer="", em=0)
                (root / a / "pcr" / "states.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
                m = load_json(root / a / "pcr" / "run_manifest.json")
                write_json(root / a / "pcr" / "run_manifest.json", dict(m, states_sha256=file_hash(root / a / "pcr" / "states.jsonl")))
            out = Path(tmp) / "items"
            with contextlib.redirect_stdout(io.StringIO()):
                judge.collect(argparse.Namespace(u1_root=root, output=out, human_items=None, human_labels=None, human_key=None, fields=None))
            items = judge.frozen_items(out)
            self.assertEqual({x["answer"] for x in items}, {"Paris", "Rome"})   # 224 answers, two unique ones
            self.assertEqual(set(items[0]), {"key", "question", "gold", "answer"})
            links = [json.loads(x) for x in (out / "links.jsonl").read_text().splitlines()]
            verdicts = {x["key"]: "YES" if x["answer"] == "Paris" else "NO" for x in items}
            m = judge.margins(judge.scored_rows(links, verdicts), "judge", "judge", 20)
            self.assertEqual((m["degraded"], m["stable"]), (16, 16))
            self.assertAlmostEqual(m["reflect"]["repair_minus_filler"]["estimate"], .5)
            self.assertAlmostEqual(m["review"]["repair"]["estimate"], 14 / 16)    # the unanswered one is wrong without being asked
            unsure = {k: "UNSURE" if v == "NO" else v for k, v in verdicts.items()}
            self.assertEqual(judge.margins(judge.scored_rows(links, unsure), "judge", "judge", 20)["degraded"], 16)
            self.assertEqual(judge.margins(judge.scored_rows(links, unsure, True), "judge", "judge", 20)["degraded"], 0)
            (out / "items.jsonl").write_text("{}\n")
            with self.assertRaises(ValueError):
                judge.frozen_items(out)

    def test_validation_bounds(self):
        def human(n_relaxed_bad, n_same_bad):
            rows = [{"key": "r{}".format(i), "em": 0, "sem": 1, "direction": "relaxed", "consensus": "correct"} for i in range(10)]
            rows += [{"key": "s{}".format(i), "em": 1, "sem": 1, "direction": "same", "consensus": "correct"} for i in range(90)]
            rows.append({"key": "n", "em": 1, "sem": 1, "direction": "same", "consensus": None})
            v = {r["key"]: "YES" for r in rows}
            v.update({"r{}".format(i): "UNSURE" for i in range(n_relaxed_bad)}, **{"s{}".format(i): "NO" for i in range(n_same_bad)})
            return judge.validation(rows, v)
        good = human(2, 8)
        self.assertEqual((good["with_consensus"], good["agreement"], good["relaxed_agreement"], good["passes"]), (100, .9, .8, True))
        self.assertFalse(human(3, 0)["passes"])
        self.assertFalse(human(0, 11)["passes"])
        self.assertFalse(judge.validation([], {})["passes"])


class LabelTests(unittest.TestCase):
    def files(self, tmp):
        tmp = Path(tmp)
        (tmp / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
            {"blind_id": "1", "question": "q", "gold_aliases": ["Paris"], "candidate_answer": "Paris, France"},
            {"blind_id": "2", "question": "q", "gold_aliases": ["Paris"], "candidate_answer": "Paris"})))
        (tmp / "a.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
            {"blind_id": "1", "label": "incorrect"}, {"blind_id": "2", "label": "correct"}, {"blind_id": "1", "label": "correct"})))
        (tmp / "b.csv").write_text("blind_id,判定\n1,对\n2,无法判断\n", encoding="utf-8")
        (tmp / "key.jsonl").write_text(json.dumps({"blind_id": "1", "sem": 1}) + "\n" + json.dumps({"blind_id": "2", "sem": 0}) + "\n")
        return tmp / "items.jsonl", [tmp / "a.jsonl", tmp / "b.csv"], tmp / "key.jsonl"

    def test_last_label_counts_and_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = human_labels.attach_heuristic(human_labels.load(*self.files(tmp)), lambda r: None)
            self.assertEqual([x["labels"] for x in r], [["correct", "correct"], ["correct", "uncertain"]])
            self.assertEqual([x["consensus"] for x in r], ["correct", None])
            self.assertEqual([human_labels.direction(x) for x in r], ["relaxed", "lowered"])

    def test_unknown_field_is_named_not_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            items, labels, key = self.files(tmp)
            items.write_text(items.read_text().replace("candidate_answer", "odd_name"))
            with self.assertRaisesRegex(ValueError, "odd_name"):
                human_labels.load(items, labels, key)
            self.assertEqual(len(human_labels.load(items, labels, key, {"answer": "odd_name"})), 2)
            with self.assertRaises(ValueError):
                human_labels.normalize_label("maybe")


class BreakdownTests(unittest.TestCase):
    def test_outcome_types_are_exhaustive(self):
        x = lambda status, em=0, answer="Rome": {"status": status, "em": em, "final_answer": answer}
        self.assertEqual([breakdown.outcome_type(a) for a in (
            x("answered", 1), x("answered"), x("answered", 0, " "), x("search_budget_exhausted"), x("malformed_action"), x("generation_limit"), x("context_limit", None))],
            ["correct", "valid_wrong", "no_answer", "no_answer", "format_error", "truncated", "truncated"])

    def test_missing_data_is_reported_and_the_other_parts_continue(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(breakdown, "git_output", return_value="fixture"):
            root = Path(tmp).resolve()
            d = root / "outputs/u2/reseek_x"; d.mkdir(parents=True)
            a = lambda em, n: {"em": em, "extra_searches": n, "status": ["answered"] * 4}
            state = {"t": 1, "stage_a_judge": ["Yes", "No", "No", "Yes"], "arms": {
                "nat": a([1, 0, 0, 1], [0, 1, 1, 0]), "force_yes": a([1, 1, 0, 1], [0, 0, 0, 0]), "force_no": a([0, 0, 1, 0], [1, 1, 2, 1])}}
            (d / "records.jsonl").write_text(json.dumps({"dataset": "nq", "sample_id": "1", "states": [state]}) + "\n")
            folder = root / "out"; folder.mkdir()
            text, data = breakdown.build(root, folder, None, 10)
            self.assertNotIn("part8", data["failed"])
            em, searches = data["part8"]["reseek_x"]["em"], data["part8"]["reseek_x"]["extra_searches"]
            self.assertAlmostEqual(em["all_yes"]["estimate"], .75)
            self.assertAlmostEqual(em["own_judgment"]["estimate"], .75)        # draws 1 and 4 from Yes, 2 and 3 from No
            self.assertAlmostEqual(searches["own_judgment"]["estimate"], .75)
            self.assertIn("part2", data["failed"])
            self.assertNotIn(str(root), text)


if __name__ == "__main__":
    unittest.main()
