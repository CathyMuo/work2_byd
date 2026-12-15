import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_review_followups as s


def row(q, y, ds="nq"):
    return {"dataset": ds, "sample_id": str(q), "y": y}


class FollowupTest(unittest.TestCase):
    def test_boot_mean_and_group_diff(self):
        rows = [row(i, 1.0 if i % 2 else 0.0) for i in range(20)]
        m = s.boot_mean(rows, lambda r: r["y"], 200)
        self.assertAlmostEqual(m["estimate"], 0.5)
        self.assertEqual(m["n_questions"], 20)
        d = s.boot_group_diff(rows, lambda r: r["y"], lambda r: int(r["sample_id"]) < 10, 200)
        self.assertAlmostEqual(d["estimate"], (5 / 10) - (5 / 10))

    def test_redraw_table_orders_and_never_repaired(self):
        o_fail = {"perm_1": 0, "perm_2": 0, "perm_3": 0, "perm_4": 0, "perm_5": 0}
        o_fix = {"perm_1": 0, "perm_2": 1, "perm_3": 1, "perm_4": 0, "perm_5": 1}
        p = {"perm1_review": 1, "perm1_neutral": 0, "perm1_reflect": 0, "perm1_neutral_reflect": 0}
        joined = [dict(row(0, 0), o=o_fail, p=p), dict(row(1, 0), o=o_fix, p=p)]
        t = s.redraw_table(joined, "sem")
        self.assertAlmostEqual(t["P1（perm_2，论文所用）修复率"]["estimate"], 0.5)
        self.assertAlmostEqual(t["另四种顺序的均值（不放回，perm_2–perm_5）"]["estimate"], 0.375)
        self.assertAlmostEqual(t["允许重复抽到原失败顺序的均值（perm_1–perm_5，perm_1 恒为 0）"]["estimate"], 0.3)
        self.assertAlmostEqual(t["四次换序都失败的比例"]["estimate"], 0.5)
        self.assertEqual(t["review"]["四次换序都失败的状态上"]["提示 − 填充"]["n_states"], 1)

    def test_missing_inputs_do_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = s.build(Path(tmp).resolve())
            self.assertIn("E3", text)
            self.assertNotIn(tmp, text)


if __name__ == "__main__":
    unittest.main()
