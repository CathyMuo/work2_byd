#!/usr/bin/env python3
"""Report how the running dense retriever is deployed (how many GPU shards its FAISS index uses).

Read-only. Uses only the standard library. Inspects processes that run `retrieval_server.py`
and prints a small JSON summary. The upstream retriever, when started with `--faiss_gpu`,
shards the index across every GPU visible to the process (`index_cpu_to_all_gpus`, `shard=True`),
so the shard count equals the number of GPUs visible to it when it was launched.

Usage:
    python scripts/report_retrieval_deployment.py [--out outputs/retrieval_deployment_report.json]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

MARKER = "retrieval_server.py"
FLAGS = ("--faiss_gpu", "--retriever_name", "--topk")


def parse_visible(value):
    """CUDA_VISIBLE_DEVICES string -> list of entries (None when unset)."""
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_gpu_table(text):
    """`nvidia-smi --query-gpu=index,uuid` csv -> {uuid: index}."""
    table = {}
    for line in text.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2:
            table[parts[1]] = parts[0]
    return table


def parse_apps(text, uuid_to_index):
    """`nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory` csv -> {pid: {gpu_index: MiB}}."""
    result = {}
    for line in text.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        pid, uuid, memory = parts[0], parts[1], parts[2].split()[0]
        index = uuid_to_index.get(uuid, uuid)
        result.setdefault(pid, {})[index] = int(memory) if memory.isdigit() else memory
    return result


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def read_proc(pid, name):
    try:
        return (Path("/proc") / pid / name).read_bytes()
    except OSError:
        return None


def find_retrievers():
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        raw = read_proc(entry.name, "cmdline")
        if not raw:
            continue
        args = raw.decode(errors="replace").split("\0")
        if not any(MARKER in arg for arg in args):
            continue
        env_raw = read_proc(entry.name, "environ")
        visible = None
        if env_raw is not None:
            for item in env_raw.decode(errors="replace").split("\0"):
                if item.startswith("CUDA_VISIBLE_DEVICES="):
                    visible = item.split("=", 1)[1]
        stat = (entry / "stat").stat() if (entry / "stat").exists() else None
        found.append({
            "pid": entry.name,
            "faiss_gpu_flag": "--faiss_gpu" in args,
            "cuda_visible_devices": visible,
            "visible_count": None if visible is None else len(parse_visible(visible)),
            "started_epoch": int(stat.st_mtime) if stat else None,
            "flags_seen": [arg for arg in args if arg in FLAGS],
        })
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs/retrieval_deployment_report.json"))
    args = parser.parse_args()

    retrievers = find_retrievers()
    gpu_text = run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"])
    apps_text = run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"])
    gpu_count = None
    if gpu_text is not None:
        uuid_to_index = parse_gpu_table(gpu_text)
        gpu_count = len(uuid_to_index)
        usage = parse_apps(apps_text or "", uuid_to_index)
        for item in retrievers:
            item["gpus_holding_memory"] = usage.get(item["pid"])
    report = {
        "retriever_processes_found": len(retrievers),
        "machine_gpu_count": gpu_count,
        "nvidia_smi_available": gpu_text is not None,
        "retrievers": retrievers,
        "note": ("Shard count = GPUs visible to the retriever when it started. "
                 "If no retriever is running, this report has no evidence; answer from the launch command "
                 "or launch log instead (see docs/FAM1_RETRIEVAL_SHARDS_GUIDE.md)."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
