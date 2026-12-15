import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_strata_fourway as s


def row(i, strat, review, neutral, leaks=False):
    raw1 = 1 if strat == "double" else 0
    sem = {"perm_1": 1, "perm1_review": review, "perm1_neutral": neutral, "v": 1}
    return {"dataset": "nq", "sample_id": str(i), "y0": 1, "sem": sem, "raw": {"perm_1": raw1},
            "meta": {"v": {"leaks_answer": leaks}}, "agent": "a", "stratum": strat}


class StrataTest(unittest.TestCase):
    def test_stratum(self):
        r = row(1, "double", 1, 1)
        self.assertEqual(s.stratum(r), "double")
        r["raw"]["perm_1"] = 0
        self.assertEqual(s.stratum(r), "transferred")
        r["sem"]["perm_1"] = 0
        self.assertIsNone(s.stratum(r))

    def test_reweighting_and_leaks(self):
        rows = [row(1, "double", 0, 1), row(2, "transferred", 1, 1, leaks=True)]
        table = s.strata_table(rows, {"a": 9.0}, {"v": "v"}, {})
        main = table["review 相对 P2 的额外损害"]
        self.assertAlmostEqual(main["现用混合样本（不加权）"]["estimate"], 0.5)
        self.assertAlmostEqual(main["按全部 S 重加权"]["estimate"], 0.9)
        self.assertEqual(main["双稳定层"]["n_states"], 1)
        self.assertEqual(table["对照 v 相对 P2 的额外损害"]["现用混合样本（不加权）"]["n_states"], 1)

    def test_forced_search_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outputs/u2/reseek_x").mkdir(parents=True)
            state = {"source_judge": "No", "arms": {"force_no": {"extra_searches": [0, 1, 2, 0]}}}
            (root / "outputs/u2/reseek_x/records.jsonl").write_text(json.dumps({"states": [state]}) + "\n", encoding="utf-8")
            self.assertIn("| No | force_no | 4 | 2 | 0.5000 |", "\n".join(s.forced_search_part(root)))

    def test_missing_inputs_do_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = s.build(Path(tmp).resolve())
            self.assertIn("C3", text)
            self.assertNotIn(tmp, text)


if __name__ == "__main__":
    unittest.main()
