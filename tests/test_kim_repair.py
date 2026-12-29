import csv
import io
import unittest

from work2.kim_repair import (FAMILY, FEEDBACK, REQUIRED, RETRY,
                             exact_paired_randomization, read_pairs)


class KimPairTest(unittest.TestCase):
    def arm(self, condition):
        return dict(
            candidate_id="example", model_id="model", benchmark_id="benchmark",
            task_id="task", initial_status="FAIL", actual_status="FAIL",
            initial_no_code_change_relation="", comparison_family=FAMILY,
            condition_id=condition, repair="false", input_tokens="121",
        )

    def read(self, rows):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED))
        writer.writeheader()
        writer.writerows(rows)
        stream.seek(0)
        return list(read_pairs(stream))

    def test_optional_source_relation_can_be_empty(self):
        a, b = self.arm(FEEDBACK), self.arm(RETRY)
        self.assertEqual(self.read([b, a]), [(a, b)])

    def test_rejects_missing_arm(self):
        with self.assertRaisesRegex(ValueError, "不齐"):
            self.read([self.arm(RETRY)])

    def test_rejects_conflicting_task(self):
        b = dict(self.arm(RETRY), task_id="different")
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.read([self.arm(FEEDBACK), b])

    def test_randomization_counts_both_signs_and_ignores_zero_cluster(self):
        result = exact_paired_randomization({"a": 1, "b": 2, "c": 0})
        self.assertEqual(result, {"task_clusters": 3, "nonzero_clusters": 2,
                                 "extreme_assignments": 2, "assignments": 4,
                                 "two_sided_p": 0.5})
