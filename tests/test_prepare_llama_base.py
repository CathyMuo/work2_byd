"""临时小文件测试。测试树只存在于进程内，不覆盖发布清单。"""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import prepare_llama_base as tool
from work2.published.assets import weights


def oid(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


class Identity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src, self.dst = root / "source", root / "flat"
        self.src.mkdir()
        self.before, self.after = root / "before.json", root / "after.json"
        base = tool.read(tool.CONFIG / "published_assets.example.json")
        base.update(base="old", base_revision="old", adapter="keep", licenses_accepted=False)
        self.before.write_text(json.dumps(base))
        self.config = self.before.read_bytes()
        self.tree = tool.pinned()
        shards = sorted(n for n in tool.NAMES if n.endswith(".safetensors"))
        self.shard = shards[0]
        for name in tool.NAMES:
            data = b"{}"
            if name == "config.json":
                data = b'{"model_type":"llama","hidden_size":4096,"num_hidden_layers":32}'
            if name == "model.safetensors.index.json":
                data = json.dumps({"weight_map": dict(enumerate(shards))}).encode()
            if name in shards:
                data = ("tiny" + name).encode()
            (self.src / name).write_bytes(data)
            meta = {"size": len(data)}
            if name in shards:
                data = (b"version https://git-lfs.github.com/spec/v1\n"
                        b"oid sha256:%s\nsize %d\n" % (hashlib.sha256(data).hexdigest().encode(), len(data)))
                meta["lfs_pointer_size"] = len(data)
            meta["git_blob"] = oid(data)
            self.tree["files"][name] = meta
        stub = patch.object(tool, "pinned", return_value=self.tree)
        stub.start()
        self.addCleanup(stub.stop)

    def run_tool(self, destination=None):
        return tool.prepare(self.src, self.before, self.after, destination)

    def test_reuse_and_frozen_layout(self):
        receipt = self.run_tool()
        self.assertTrue(receipt["flat_ready"])
        self.assertFalse(receipt["materialized"])
        self.assertEqual(receipt["gpu_preflight"], "not_run")
        self.assertEqual(self.before.read_bytes(), self.config)
        new = tool.read(self.after)
        self.assertEqual(new, dict(tool.read(self.before), base=str(self.src.resolve()), base_revision=tool.REVISION))
        hashes = weights(self.src, "base")
        self.assertEqual(hashes, {n: row["sha256"] for n, row in receipt["files"].items()})

    def test_unchanged_length_tamper(self):
        for name in (self.shard, "tokenizer.json", "generation_config.json"):
            with self.subTest(name=name):
                p = self.src / name
                original = p.read_bytes()
                p.write_bytes(b"x"*len(original))
                with self.assertRaisesRegex(ValueError, "Git"):
                    self.run_tool()
                self.assertFalse(self.after.exists())
                p.write_bytes(original)

    def test_frozen_extra_file_rules(self):
        (self.src / "LICENSE.txt").write_text("synthetic")
        self.assertTrue(tool.prepare(self.src)["flat_ready"])
        self.assertIn("LICENSE.txt", weights(self.src, "base"))
        (self.src / "README.md").write_text("synthetic")
        with self.assertRaises(ValueError):
            self.run_tool()
        self.assertTrue(self.run_tool(self.dst)["materialized"])
        self.assertEqual(set(weights(self.dst, "base")), tool.NAMES)

    def test_no_overwrite(self):
        self.after.write_text("keep")
        with self.assertRaises(ValueError):
            self.run_tool()
        self.assertEqual(self.after.read_text(), "keep")
        self.after.unlink()
        self.dst.mkdir()
        with self.assertRaises(ValueError):
            self.run_tool(self.dst)
        with self.assertRaises(ValueError):
            tool.prepare(self.src, self.before, self.before)
        self.assertEqual(self.config, self.before.read_bytes())

    def test_missing_and_pointer(self):
        p = self.src / self.shard
        p.unlink()
        with self.assertRaises(ValueError):
            self.run_tool()
        p.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaises(ValueError):
            self.run_tool()

    def test_cache_links_and_copy(self):
        p = self.src / self.shard
        blob = self.src.parent / "blob"
        p.rename(blob)
        p.symlink_to(blob)
        self.assertFalse(tool.prepare(self.src)["flat_ready"])
        with self.assertRaises(ValueError):
            self.run_tool()
        receipt = self.run_tool(self.dst)
        self.assertTrue(receipt["materialized"] and receipt["config_created"])
        self.assertTrue(p.is_symlink())
        self.assertFalse((self.dst / p.name).is_symlink())
        self.assertEqual((self.dst / p.name).read_bytes(), blob.read_bytes())
        self.assertEqual(tool.read(self.after)["base"], str(self.dst))
        self.assertEqual(set(weights(self.dst, "base")), tool.NAMES)

    def test_space_and_failed_copy(self):
        with patch.object(tool.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(ValueError, "空间"):
                self.run_tool(self.dst)
        self.tree["files"][self.shard]["git_blob"] = "0"*40
        with self.assertRaises(ValueError):
            self.run_tool(self.dst)
        self.assertFalse(self.after.exists() or self.dst.exists())

    def test_check_only_and_redaction(self):
        receipt = tool.prepare(self.src)
        self.assertFalse(receipt["config_created"])
        self.assertNotIn(str(self.src), json.dumps(receipt))
        self.assertFalse(self.after.exists())


class Pinned(unittest.TestCase):
    def test_actual_release_manifest(self):
        meta = tool.pinned()["files"]
        self.assertEqual(len(meta), 10)
        self.assertEqual(sum(r["size"] for r in meta.values()), 16069722669)
        self.assertEqual(sum(r["size"] for r in meta.values() if "lfs_pointer_size" in r), 16060556376)
        self.assertEqual(sum(r.get("lfs_pointer_size") == 135 for r in meta.values()), 4)
        for row in meta.values():
            self.assertRegex(row["git_blob"], "^[0-9a-f]{40}$")
