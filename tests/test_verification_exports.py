import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_state_outcomes as e
import report_mrsearch_turn_lengths as t


def row(y0, raw, sem):
    arm = lambda vals: dict(zip(e.ARMS, vals))
    return {"agent": "a", "dataset": "nq", "sample_id": "q", "turn": 1, "y0": y0, "raw": arm(raw), "sem": arm(sem)}


class ExportTest(unittest.TestCase):
    def test_bits_and_headline_roundtrip(self):
        rows = [row(1, (0, 1, 1, 0, 0, 0), (0, 1, 1, 0, 0, 0)), row(1, (1, 1, 1, 1, 1, 1), (1, 1, 1, 1, 1, 1)), row(0, (0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0))]
        table = e.export_rows(rows)
        self.assertEqual(table[0][5], "011000")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "o.csv"
            with path.open("w", newline="", encoding="utf-8") as h:
                w = csv.writer(h)
                w.writerow(e.HEADER)
                w.writerows(table)
            back = e.read_back(path)
        h = e.headline(back)["raw"]
        self.assertEqual((h["degraded"], h["stable"]), (1, 1))
        self.assertAlmostEqual(h["review_repair"], 1.0)
        self.assertAlmostEqual(h["review_filler_repair"], 0.0)

    def test_read_back_skips_comment_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "o.csv"
            path.write_text("# arm order\n" + ",".join(e.HEADER) + "\na,nq,q,1,1,011000,011000\n", encoding="utf-8")
            self.assertEqual(len(e.read_back(path)), 1)
            self.assertEqual(e.read_back(path)[0]["raw"], "011000")

    def test_absent_arm_is_x_and_excluded(self):
        r = row(1, (0, 1, 1, 0, 0, 0), (0, 1, 1, 0, 0, 0))
        del r["raw"]["perm1_review"]
        back = [dict(zip(e.HEADER, e.export_rows([r])[0]))]
        back[0] = {k: str(v) for k, v in back[0].items()}
        self.assertEqual(e.headline(back)["raw"]["states_with_all_arms"], 0)

    def test_turn_length_diffs(self):
        n = t.lengths({"reflect": "a b c", "reask": "a b", "neutral": "a b c d"}, lambda s: s.split())
        self.assertEqual(t.diffs(n), {"neutral_minus_reflect": 1, "reask_minus_reflect": -1})


if __name__ == "__main__":
    unittest.main()
