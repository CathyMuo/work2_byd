import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from work2 import humaneval_repair as h


def sample(ok, repair=None):
    children = [] if repair is None else [dict(binary=repair, tokens_generated=8)]
    return dict(binary=ok, fault="passed" if ok else "error", tokens_generated=4, repairs=children)


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.items = [sample(True), sample(False, True), sample(False, False)]
        self.line = json.dumps(dict(task_id="t", completions=self.items)).encode()

    def test_weight_per_failure_and_enumeration(self):
        z = h.score_task(self.items, 1)
        z.update(h.score_task([sample(True), sample(False, True)], 1))
        result = h.summarize(z)
        self.assertEqual(result["enumerated_ordered_pairs"],
                         dict(both=2, repair_only=1, resample_only=1, neither=1))
        self.assertEqual(result["expected_resampled"], 2)
        self.assertEqual(result["delta_pp"], 0)
        self.assertAlmostEqual(result["relative_reduction_pct"], 100)
        self.assertEqual(result["extra_tokens_mean"], dict(repair=8, resample=4))
        zero = h.summarize(h.score_task([sample(True), sample(False, False)], 1))
        self.assertIsNone(zero["relative_reduction_pct"])
        self.assertEqual(zero["delta_pp"], -100)

    def test_invalid(self):
        for items in ([sample(True)], [sample(False), sample(True)],
                      [sample(True), dict(sample(False, True), binary=0)]):
            with self.assertRaises(ValueError):
                h.score_task(items, 1)
        with patch.object(h, "TASKS", {"t"}):
            spec = ({3: 1}, 2, 1)
            self.assertEqual(h.read_group([self.line], spec)["matched"], 2)
            for lines in ([], [self.line]*2, [b"\xff"], [b'{"a": 1, "a": 1}'],
                          [self.line.replace(b'"t"', b'"u"')]):
                with self.assertRaises(ValueError):
                    h.read_group(lines, spec)
            with self.assertRaises(ValueError):
                h.read_group([self.line], ({3: 1}, 1, 1))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                h.audit(path)
        with patch.object(h, "TASKS", {"t"}), patch.object(h, "GROUPS", {"test": ({3: 1}, 2, 1)}):
            for names in ([], ["test", "test"], ["../test"], ["test"]):
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
                    for name in names:
                        info = tarfile.TarInfo(name)
                        info.size = len(self.line)
                        tar.addfile(info, io.BytesIO(self.line))
                if names == ["test"]:
                    self.assertEqual(h.read_groups(buf.getvalue())["test"]["failures"], 2)
                else:
                    with self.assertRaises(ValueError):
                        h.read_groups(buf.getvalue())
