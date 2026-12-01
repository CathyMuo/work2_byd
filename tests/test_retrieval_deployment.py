import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "report_retrieval_deployment", Path(__file__).resolve().parents[1] / "scripts" / "report_retrieval_deployment.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class RetrievalDeploymentTests(unittest.TestCase):
    def test_parse_visible(self):
        self.assertIsNone(mod.parse_visible(None))
        self.assertEqual(mod.parse_visible("0,1,2,3"), ["0", "1", "2", "3"])
        self.assertEqual(mod.parse_visible(""), [])

    def test_gpu_table_and_apps(self):
        table = mod.parse_gpu_table("0, GPU-aaa\n1, GPU-bbb\n")
        self.assertEqual(table, {"GPU-aaa": "0", "GPU-bbb": "1"})
        apps = mod.parse_apps("123, GPU-aaa, 800 MiB\n123, GPU-bbb, 790 MiB\n456, GPU-aaa, 10 MiB\n", table)
        self.assertEqual(apps["123"], {"0": 800, "1": 790})
        self.assertEqual(apps["456"], {"0": 10})

    def test_malformed_lines_are_skipped(self):
        self.assertEqual(mod.parse_apps("bad line\n", {}), {})


if __name__ == "__main__":
    unittest.main()
