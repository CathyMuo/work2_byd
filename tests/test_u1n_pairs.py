"""完全合成的小样本，测试原始 EM、配对符号及输入证据门槛。"""
import json
from pathlib import Path
import tempfile
import unittest

from work2 import u1n_pairs as u
from work2.common import file_hash, write_json


def sample(i, clean, review, filler, perm):
    fields = dict(clean_a=clean, clean_b=clean, review=review, neutral=filler, perm_1=perm,
                  reflect=filler, neutral_reflect=review)
    # 故意保持同一答案文本，启发式将反转部分 raw 终局。
    arms = {a: dict(em=y, final_answer="private_answer", continuation_sha256="same") for a, y in fields.items()}
    return dict(sample_id="private_id"+str(i), dataset="qa", target_turn=1, known_fact_ids=[],
                gold_answer="private_answer", candidate_fact_ids=[], target_visible_fact_ids=[],
                source_search_calls=1, deletion_eligibility={}, arms=arms, controls_exact=True)


class Audit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dir = self.root / u.AGENTS[0]
        self.rows = [sample(1, 0, 1, 0, 0), sample(2, 0, 0, 0, 1), sample(3, 1, 0, 1, 1)]

    def run_case(self):
        m, states, run, plan, src = [self.dir / f for f in u.FILES]
        for p in [m, plan, src]:
            p.parent.mkdir(parents=True, exist_ok=True)
        states.write_text("".join(json.dumps(r)+"\n" for r in self.rows))
        src.write_text("synthetic\n")
        write_json(m, dict(status="completed", states_sha256=file_hash(states), planned_states=len(self.rows),
                           recorded_states=len(self.rows), retrieval_drift=0, smoke=False))
        protocol = dict(arm_group="natural", target_turns=[1, 2])
        ids = [r["sample_id"] for r in self.rows]
        write_json(plan, dict(states=self.rows, question_ids=ids, sources_sha256=file_hash(src),
                              protocol=protocol, protocol_sha256=u.sha(protocol)))
        write_json(run, dict(question_ids=ids, smoke=False, plan_sha256=file_hash(plan)))
        return u.analyze(self.root)

    def test_pairs(self):
        result = self.run_case()
        self.assertEqual(result["status"], "diagnostic_only")
        self.assertEqual(result["agents_read"], 1)
        self.assertNotIn("private_", json.dumps(result))
        s = result["pooled"]
        self.assertEqual((s["wrong"], s["right"]), (2, 1))
        self.assertEqual(s["repair"]["review-neutral"]["delta_pp"], 50)
        self.assertEqual(s["excess_harm"]["review-neutral"]["delta_pp"], 100)
        self.assertEqual(s["net"]["review-neutral"]["delta_pp"], 0)
        self.assertEqual(s["heuristic_rescued_diagnostic"]["review"], 0)
        x = s["repair"]["review-perm_1"]
        self.assertEqual((x["prompt_only"], x["control_only"], x["question_clusters"]), (1, 1, 2))
        self.assertEqual(x["paired_ci95_pp"], [-100, 100])
        self.assertEqual(s["repair"]["reflect-perm_1"]["delta_pp"], -50)

    def test_duplicate_and_missing_arm(self):
        self.rows.append(self.rows[0])
        self.assertIn("duplicate_state", self.run_case()["agents"][u.AGENTS[0]]["issues"])
        self.rows.pop()
        self.rows[1]["arms"].pop("neutral")
        self.assertEqual(self.run_case()["agents"][u.AGENTS[0]]["invalid"]["neutral"], 1)

    def test_receipts(self):
        self.assertEqual(u.analyze(self.root)["agents_read"], 0)
        self.run_case()
        (self.dir/u.FILES[4]).write_text("changed")
        self.assertEqual(u.analyze(self.root)["agents_read"], 0)
        (self.dir/u.FILES[4]).unlink()
        self.assertFalse(u.analyze(self.root)["full_receipts"])
        (self.dir/u.FILES[1]).write_text("broken")
        self.assertIn("run_or_hash", u.analyze(self.root)["agents"][u.AGENTS[0]]["issues"])

    def test_cluster(self):
        r = dict(dataset="qa", sample_id="same", y0=0, raw={a: 0 for a in u.ARMS})
        r["sem"] = r["raw"]
        self.assertEqual(u.summarize([r, r], 20)["repair"]["review-perm_1"]["question_clusters"], 1)
