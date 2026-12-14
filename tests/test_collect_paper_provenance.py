import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_paper_provenance as cpp


class CollectTest(unittest.TestCase):
    def test_reads_fillers_and_judge_shares(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outputs/paper/as2").mkdir(parents=True)
            (root / "outputs/u2/reseek_x").mkdir(parents=True)
            (root / "outputs/paper/as2/as2.json").write_text(json.dumps(
                {"analysis_commit": "abc", "filler": {"pooled": {"sem": {"degraded": 3}, "raw": {"degraded": 4}}}}), encoding="utf-8")
            record = {"source": {"em": 1}, "states": [{"source_judge": "No", "stage_a_judge": ["No", "No", "Yes", "absent"]}]}
            (root / "outputs/u2/reseek_x/records.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            (root / "outputs/paper/as2/as2.md").write_text("x 7.9% y\n", encoding="utf-8")
            text = cpp.build(root)
            self.assertIn('"degraded": 3', text)
            self.assertIn("| No | 1 | 1 | 4 | 1 | 2 | 1 |", text)
            self.assertIn("outputs/paper/as2/as2.md:1", text)
            self.assertNotIn(tmp, text)

    def test_missing_inputs_do_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = cpp.build(Path(tmp))
            self.assertIn("未找到", text)


if __name__ == "__main__":
    unittest.main()
