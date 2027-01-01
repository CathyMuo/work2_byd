"""python -m work2.published --help"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

from . import assets, cua, pipeline
from .common import ROOT, Blocked, bind, digest, git, lock, need, read, sha, write
from .replay import ARMS, OPTIONAL, Synthetic


def do_cua(args, root):
    summary = cua.tables()
    bind(root / "tables.json", summary)
    gate = cua.gate(args.cua_proofs)
    write(root / "rerun.json", gate)
    if args.cua_package:
        paired = cua.receive(args.cua_package)
        bind(root / "paired.json", paired)
        cuts = paired["cuts"].values()
        complete = all(row.get("missing", row.get("missing_pairs")) == 0 for row in cuts)
        matched = all(row.get("matches_published_counts") is not False for row in cuts)
        state = "complete" if complete and matched else ("partial" if not complete else "counts_differ")
        return {"state": state, "analysis": paired["declared_source"], "rerun": gate["state"],
                "requires_independent_review": True}
    return {"state": "blocked" if args.stage != "cpu" else "complete",
            "tables": "complete", "rerun": gate["state"]}


def do_rag(args, root, commit):
    synthetic = args.stage == "synthetic"
    stage = args.stage
    if stage == "cpu":
        return {"state": "not_requested"}
    assets.offline()
    if stage == "report":
        plan = read(root / "plan.json")
        need(plan["commit"] == commit and plan["mode"] == "public_extension" and
             plan["assets"] == digest(read(root / "assets.lock.json")), "计划或代码版本不一致")
        pilot = args.scope == "pilot"
        result = pipeline.run(root, plan, None, 32 if pilot else 1000, "", pilot, audit_only=True)
        write(root / ("audit_" + args.scope + ".json"), result)
        state = "complete" if result["metrics"]["coverage_gate"] else "below_gate"
        return {"state": state if result["complete"] else "partial",
                "coverage_gate": result["metrics"]["coverage_gate"]}
    if synthetic:
        items = [{"_id": f"fixture-{i}", "question": str(i), "answer": "yes"} for i in range(32)]
        manifest, reg, mode = {"fixture": 1}, None, "synthetic"
    else:
        need(args.assets is not None, "请显式提供 --assets")
        roots, manifest = assets.inventory(args.assets)
        items = assets.questions(roots["source"])
        if stage == "preflight":
            bind(root / "assets.lock.json", manifest)
            return {"state": "complete", "asset_identity": digest(manifest),
                    "scope": "files_only", "registration": read(assets.RELEASE)["status"]}
        need((root / "assets.lock.json").exists(), "须先预检")
        bind(root / "assets.lock.json", manifest)
        reg = assets.release(stage == "full")
        mode = "public_extension"
        need(args.batch and re.fullmatch(r"[A-Za-z0-9_.-]{2,100}", args.batch) and
             args.batch.lower() not in ("example", "pending", "test", "todo"), "须填真实资源批号")
    plan = {"schema": 1, "mode": mode, "commit": commit, "config": sha(assets.CONFIG),
            "assets": digest(manifest), "items": items, "registration": reg}
    bind(root / "plan.json", plan)
    pilot = stage != "full"
    if not pilot:
        previous = pipeline.run(root, plan, None, 32, "", True, audit_only=True)
        need(previous["complete"] and previous["metrics"]["coverage_gate"], "小试未齐或未过覆盖门槛")
    if synthetic:
        engine = Synthetic()
    else:
        from .upstream import Engine
        write(root / "batches" / (str(time.time_ns()) + ".json"),
              {"batch": args.batch, "stage": stage, "plan": digest(plan), "arms": args.arms})
        engine = Engine(roots)
        bind(root / "hardware.json", {"gpu": engine.torch.cuda.get_device_name(0),
                                      "cuda": engine.torch.version.cuda})
    report = pipeline.run(root, plan, engine, 32 if pilot else 1000, args.arms, pilot)
    write(root / (report["scope"] + ".json"), report)
    state = "complete" if report["complete"] else "partial"
    if report["errors"] or report["optional_errors"]:
        state = "failed"
    elif report["complete"] and not report["metrics"]["coverage_gate"]:
        state = "below_gate"
    return {"state": state, "mode": mode, "coverage_gate": report["metrics"]["coverage_gate"],
            "eligible_for_review": report["eligible_for_review"]}


def cli(argv=None):
    parser = argparse.ArgumentParser(description="原表、离线预检及同父扩展，默认 CPU")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=["both", "cua", "rag"], default="both")
    parser.add_argument("--stage", choices=["cpu", "preflight", "synthetic", "pilot", "full", "report"],
                        default="cpu")
    parser.add_argument("--scope", choices=["pilot", "full"], default="pilot", help="仅 report 使用")
    parser.add_argument("--arms", default=ARMS, help="RNFU 的子集，O 另做文档换序，或 parent 只准备父记录")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--cua-package", type=Path)
    parser.add_argument("--cua-proofs", type=Path)
    parser.add_argument("--batch")
    args = parser.parse_args(argv)
    os.umask(0o077)
    out = args.out.resolve()
    need(args.arms == "parent" or (args.arms and set(args.arms) <= set(ARMS + OPTIONAL) and
         len(set(args.arms)) == len(args.arms)), "分支参数错误")
    need(not (args.task == "rag" and args.stage == "cpu"), "RAG CPU 冒烟使用 synthetic")
    need(not args.out.is_symlink() and (not out.exists() or not any(out.iterdir()) or
         (out / "published.json").is_file()), "拒绝接管旧 OUT 或其他目录")
    commit = git(ROOT, "rev-parse", "HEAD")
    mode = "synthetic" if args.stage == "synthetic" else "real"
    with lock(out):
        bind(out / "published.json", {"schema": 1, "mode": mode, "commit": commit, "out": str(out)})
        statuses = {}
        failures = 0
        for task in ("cua", "rag"):
            if args.task not in (task, "both"):
                continue
            root = out / task
            target = root / (args.stage + ".status.json")
            start = time.monotonic()
            writable = False
            try:
                need(not any(path.is_symlink() for path in
                             (root, root / "rows", root / "history", root / "batches")), "任务目录不能是软链接")
                write(target, {"state": "running", "stage": args.stage})
                writable = True
                status = do_cua(args, root) if task == "cua" else do_rag(args, root, commit)
            except Blocked as exc:
                status = {"state": "blocked", "reason": str(exc)}
            except Exception as exc:
                status = {"state": "failed", "error": type(exc).__name__}
                print(f"{task} 本地错误 {type(exc).__name__} {exc}", file=sys.stderr)
            status.update(stage=args.stage, elapsed_seconds=time.monotonic()-start)
            if writable:
                try:
                    write(target, status)
                    write(root / "history" / (str(time.time_ns()) + ".json"), status)
                except OSError:
                    status = {"stage": args.stage, "state": "failed", "error": "status_io"}
            write(out / (task + ".last.json"), status)
            statuses[task] = status
            if status["state"] not in {"complete", "not_requested"}:
                failures |= 1 if task == "cua" else 2
        summary = {"commit": commit, "mode": mode, "tasks": statuses, "exit_mask": failures}
        write(out / "last.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
        return failures


if __name__ == "__main__":
    try:
        raise SystemExit(cli())
    except Blocked as e:
        sys.exit(str(e))
