"""依次验收公开复算、A、B 及追加的独立任务。只接受已登记的操作。"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from typing import NamedTuple
from uuid import uuid4

from . import humaneval_repair, kim_repair
from .common import ROOT, file_hash, git_output, load_json, local_path, write_json

ARCHIVES = {"humaneval": humaneval_repair, "kim": kim_repair}
ORDER = [("C1", "humaneval"), ("C2", "kim"), ("A", "paired"), ("B", "paired")]
# 旧四分片运行的各检查点秒数。仅作耗时外推，不参与入组、计分或验收。
REFERENCE_SECONDS = {
    "v03_3b_ppo": 870, "v03_3b_grpo": 239, "v01_7b_ppo": 1784, "v03_7b_ppo": 2446,
    "v03_7b_grpo": 1368, "v03_7b_it_grpo": 1537, "v03_14b_ppo": 2046,
    "v03_14b_it_grpo": 2015, "v03_32b_grpo": 6224, "zs_llama32_3b": 125,
    "zs_qwen25_7b": 1013, "stepsearch_7b": 1189, "research_7b": 3338, "research_32b": 12100,
}


REGISTRATION = "W2-AS3-AB-20261230-01"
# 该登记的 run_plan.json 对象摘要和文件字节摘要，两者不可互换。
REGISTERED_PLANS = {
    "A": ("c1e60a669fc86cfa3d17282432fe507d90c4332c1c55612aa21bf87308acb2fb",
          "0ac7118ad086ace4eae0e0050a427d608a4fd65f19cf250fd043764b26b20fbc"),
    "B": ("870cbbe0755391971fd7b691c30656bbabfc7f019960eb4834289463056bdc7d",
          "0c64b5081e238489827ea4ba91a812bdf7e9a929e6d0095994815beaf69248f2"),
}


class ExclusiveApproval(NamedTuple):
    scheduler_commit: str
    tasks: tuple


class Blocked(Exception):
    """等待已批准的计算窗口。"""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_table(config):
    require(config.keys() == {"tasks"} and isinstance(config["tasks"], list), "任务表格式错误")
    tasks = config["tasks"]
    require([t["id"] for t in tasks[:4]] == [name for name, _ in ORDER], "须依次列出 C1、C2、A、B")
    seen = set()
    for t in tasks:
        name = t["id"]
        require(re.fullmatch(r"[A-Z][A-Za-z0-9_-]{0,47}", name) and name not in seen, "任务名无效或重复")
        seen.add(name)
    return tasks


def check_task(task, output, dry=False):
    name, kind = task["id"], task["kind"]
    require(dict(ORDER).get(name, kind) == kind, f"{name} 的任务类型无效")
    if kind == "paired":
        require(name in ("A", "B") and task.keys() == {"id", "kind", "configs", "root", "reuse"},
                "未知重放任务或字段")
        reuse = task["reuse"]
        allowed = {"as2", "as3"} if name == "A" else {"perm_2"}
        require(isinstance(reuse, list) and len(set(reuse)) == len(reuse) and set(reuse) <= allowed,
                "复用策略无效")
        root, configs = local_path(task["root"]), local_path(task["configs"])
        require(not output.is_relative_to(root) and not output.is_relative_to(configs), "输出不能写入输入目录")
        labels = load_json(ROOT / "configs/as3_expected.json")["agents"]
        for label in labels:
            folder = root / label
            paths = [configs / f"local.u1_{label}.json", folder / "sources/sources.jsonl"]
            for source in ["pcr"] + [k for k in reuse if k != "perm_2"]:
                paths.append(folder / (source+"_plan") / "plan.json")
                paths.extend(folder / source / p for p in ("run_manifest.json", "run_plan.json", "states.jsonl"))
            for path in paths:
                require(path.is_file(), f"缺少 {path}")
            for path in paths:
                if path.name == "run_plan.json":
                    gpus = load_json(path)["gpus"]
                    require(gpus, f"历史 GPU 清单为空 {path}")
                    for i in range(len(gpus)):
                        receipt = path.parent / "workers" / f"worker_{i}" / "run_manifest.json"
                        require(receipt.is_file(), f"缺少 {receipt}")
            local = load_json(paths[0])
            for key in ("agent_checkpoint", "retriever_model", "corpus_file", "index_file"):
                require(local_path(local[key]).exists(), f"{label} 缺 {key}")
            require(local["retrieval_url"], f"{label} 缺检索入口")
    else:
        require(kind in (*ARCHIVES, "scores") and task.keys() == {"id", "kind", "input"}, "未知 CPU 任务或字段")
        path = local_path(task["input"])
        require(path.is_file(), f"缺少 {path}")
        if kind in ARCHIVES:
            module = ARCHIVES[kind]
            require(path.stat().st_size == module.SIZE and (not dry or file_hash(path) == module.SHA256),
                    "作者包长度或摘要不符")


def publish(source, target):
    """同一文件系统内独占发布，崩溃后只接受逐字节相同的既存文件。"""
    try:
        os.link(source, target)
    except FileExistsError:
        require(not target.is_symlink() and file_hash(target) == file_hash(source), f"已有异构产物 {target}")


def seal(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / "receipt.json"
        write_json(source, data)
        publish(source, path)


def hashes(base, paths):
    return {str(p.relative_to(base)): file_hash(p) for p in paths}


def check_seal(path, base, files):
    if path.exists():
        require(load_json(path) == hashes(base, files), f"验收摘要失效 {path}")
        return True
    return False


def exclusive_approval(path, scheduler_commit):
    data = load_json(path)
    require(isinstance(data, dict)
            and data.keys() == {"mode", "registration", "tasks", "exclusive_confirmed"}
            and data["mode"] == "exclusive" and data["registration"] == REGISTRATION
            and data["exclusive_confirmed"] is True
            and data["tasks"] in (["A"], ["B"], ["A", "B"]),
            "独占确认、登记号或获准任务不符，独占文件不能混入共享窗口字段")
    return ExclusiveApproval(scheduler_commit, tuple(data["tasks"]))


def verify_registered(task, dest):
    """独占恢复只接已登记且已经冻结的任务，禁止临时补造任务封条或重新 prepare。"""
    from . import supplement as s
    path = dest / "paired/run_plan.json"
    expected = REGISTERED_PLANS[task["id"]]
    require(load_json(dest / "task.json") == task and task["reuse"] == []
            and load_json(path.parent / "index.sha256.json") == {"run_plan": expected[1]}
            and (s.sha(load_json(path)), file_hash(path)) == expected,
            "原封存任务、复用策略或预登记计划不符")


def window_end(path, task):
    if path is None:
        raise Blocked("缺 --execute-gpu 和获准窗口")
    window = load_json(path)
    require(window.keys() == {"start", "end", "registration", "tasks"}
            and isinstance(window["registration"], str) and window["registration"].strip()
            and isinstance(window["tasks"], list) and set(window["tasks"]) <= {"A", "B"},
            "缺预登记号或窗口字段无效")
    start, end = (datetime.fromisoformat(window[k]) for k in ("start", "end"))
    require(start.tzinfo and end.tzinfo and start < end, "须用带时区的起止时间")
    if task not in window["tasks"] or not start <= datetime.now(timezone.utc) < end:
        raise Blocked(f"{task} 未获当前时段的四卡预约")
    return end.timestamp()


def stop_group(processes):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in processes:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            for p in processes:
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
    for p in processes:
        p.wait()


def launch(jobs, logdir, lock, deadline=None):
    """一个检查点内并行。每个进程单独留日志，任一非零即收回同批进程。"""
    processes = {}
    try:
        for key, args, gpu in jobs:
            if deadline is not None and time.time() >= deadline:
                raise Blocked("窗口即将到期，未启动其余分片")
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       CUDA_VISIBLE_DEVICES=gpu, OPENBLAS_NUM_THREADS="1")
            cmd = [sys.executable, "-B", "-u", "-m", "work2.supplement", *map(str, args)]
            with (logdir / (key+".log")).open("xb") as log:
                processes[key] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                                  stdout=log, stderr=subprocess.STDOUT,
                                                  pass_fds=(lock,), start_new_session=True)
        while True:
            codes = {key: p.poll() for key, p in processes.items()}
            if any(code not in (0, None) for code in codes.values()):
                raise RuntimeError(f"子进程异常退出 {codes}")
            if all(code == 0 for code in codes.values()):
                break
            if deadline is not None and time.time() >= deadline:
                raise Blocked("窗口即将到期，停止本批并保留断点")
            time.sleep(0.25)
    except BaseException:
        stop_group(processes.values())
        raise
    finally:
        write_json(logdir / (jobs[0][0]+".exit.json"), {k: p.returncode for k, p in processes.items()})


def verify_index(out, task, commit):
    from . import supplement as s
    index = load_json(out / "run_plan.json")
    require(index["version"] == s.VERSION and index["commit"] == commit and index["code"] == s.code_hash()
            and index["mode"] == task["id"] and index["reuse"] == task["reuse"]
            and index["plans"].keys() == s.LABELS.keys(), "冻结计划身份不符")
    diagnostics = []
    for label, expected in index["plans"].items():
        path = out / label / "plan.json"
        require(file_hash(path) == expected, f"{label} 冻结计划摘要不符")
        plan = load_json(path)
        require(plan["version"] == s.VERSION and plan["mode"] == task["id"] and plan["label"] == label,
                f"{label} 冻结计划版本或身份不符")
        diagnostics.extend(s.observations.frozen_row(r) for r in plan["states"])
    require(s.observations.report(diagnostics) == index["observations"], "冻结计划观测诊断不符")


def verify_inputs(out, task):
    """再次进入队列时，连同已完成分片所依据的原始文件一起核对。"""
    from . import supplement as s
    for label in s.LABELS:
        plan = load_json(out / label / "plan.json")
        root = local_path(task["root"]) / label
        config = local_path(task["configs"]) / f"local.u1_{label}.json"
        source = root / "sources/sources.jsonl"
        require(str(config.resolve()) == plan["local_file"] and file_hash(config) == plan["local_file_sha256"]
                and str(source.resolve()) == plan["sources_path"] and file_hash(source) == plan["sources_sha256"]
                and s.current_assets(load_json(config)) == plan["assets"], f"{label} 输入或资产变化")
        for kind, receipt in plan["receipts"].items():
            require(s.sha(load_json(root / kind / "run_plan.json")) == receipt["run_sha256"]
                    and file_hash(root / (kind+"_plan") / "plan.json") == receipt["plan_sha256"]
                    and file_hash(root / kind / "states.jsonl") == receipt["states_sha256"],
                    f"{label} 的 {kind} 原件变化")


def prepare(task, dest, logs, lock, commit):
    out = dest / "paired"
    cached = out.exists()
    if not cached:
        scratch = logs / "prepare"
        cmd = ["prepare", "--mode", task["id"], "--root", local_path(task["root"]),
               "--configs", local_path(task["configs"]), "--out", scratch]
        if task["reuse"]:
            cmd += ["--reuse", *task["reuse"]]
        launch([("prepare", cmd, "")], logs, lock)
        verify_index(scratch, task, commit)
        seal(scratch / "index.sha256.json", {"run_plan": file_hash(scratch / "run_plan.json")})
        scratch.rename(out)
    require(load_json(out / "index.sha256.json") == {"run_plan": file_hash(out / "run_plan.json")},
            "冻结总计划变更")
    verify_index(out, task, commit)
    if cached:
        verify_inputs(out, task)
    return "cached" if cached else "success"


def worker_files(out, label, stage, count):
    folder = out / label / stage / "workers"
    return [folder / f"worker_{i}" / name for i in range(count)
            for name in ("run_manifest.json", "states.jsonl")]


def reserved_gpu(label):
    return ["1", "2", "3"] if "32b" in label else ["0", "1", "2", "3"]


def remaining_cost(out, labels, stage):
    """按待跑的臂数外推秒数，已确认的分片前缀只扣一次。"""
    from . import supplement as s
    costs = {}
    for label in labels:
        plan = s.load_plan(out, label, stage)
        gpus = reserved_gpu(label)
        require(plan["gpus"] == gpus and plan["memory"] == (0.85 if len(gpus) == 3 else 0.75),
                "GPU 映射或显存比例有变")
        folder = out / label / stage
        files = worker_files(out, label, stage, len(gpus))
        if check_seal(folder / "checked.json", out, files):
            continue
        arms = 0
        for i in range(len(gpus)):
            states = s.assigned(plan, i)
            worker = folder / "workers" / f"worker_{i}"
            done = []
            if worker.exists() and any(p.name != ".lock" for p in worker.iterdir()):
                done = s.read_checkpoint(worker, plan, i, states)
            arms += sum(len(s.required(state, stage)) for state in states[len(done):])
        costs[label] = REFERENCE_SECONDS[label] * arms / (22*(s.LABELS[label]["degraded"]+100))
    return costs


def workers(name, out, stage, logs, lock, window, report):
    from . import supplement as s
    labels = s.SMOKE if stage == "smoke" else s.LABELS
    costs = remaining_cost(out, labels, stage)
    if not costs:
        return "cached"
    if isinstance(window, ExclusiveApproval):
        if name not in window.tasks:
            raise Blocked(f"{name} 未获本次四卡独占授权")
        end = None
    else:
        end = window_end(window, name) - 60
    elapsed = estimated = 0
    for label, expected in costs.items():
        ratio = max(1, elapsed / estimated) if estimated else 1
        forecast = (sum(costs.values()) - estimated) * ratio
        report(stage, "running", label=label, remaining_seconds=round(forecast))
        if end is not None and time.time() + forecast >= end:
            raise Blocked(f"{label} 预计超出获准窗口，需另约时段")
        plan = s.load_plan(out, label, stage)
        if end is not None and time.time() + forecast >= end:
            raise Blocked("读取计划后剩余窗口不足")
        folder = out / label / stage
        jobs = []
        for i, gpu in enumerate(plan["gpus"]):
            args = ["worker", "--stage", stage, "--label", label, "--worker", i, "--out", out, "--execute"]
            if (folder / "workers" / f"worker_{i}").exists():
                args.append("--resume")
            jobs.append((f"{stage}-{label}-{i}", args, gpu))
        start = time.monotonic()
        launch(jobs, logs, lock, end)
        elapsed += time.monotonic() - start
        estimated += expected
        # 当场核验全部工作进程及复现门槛，失败时不启动同一实验的下个检查点。
        _, info = s.merge_agent(out, plan)
        seal(folder / "checked.json", hashes(out, worker_files(out, label, stage, len(jobs))))
        report(stage, "verified", label=label, count=info["count"], seconds=round(time.monotonic()-start, 2))
    return "success"


def merge(out, stage, logs):
    from . import supplement as s
    index = load_json(out / "run_plan.json")
    labels = s.SMOKE if stage == "smoke" else s.LABELS
    for label in labels:
        require(check_seal(out / label / stage / "checked.json", out,
                           worker_files(out, label, stage, len(reserved_gpu(label)))),
                f"{label} 缺已验分片")
    files = [stage+".json"]
    if stage == "full":
        files.append("outcomes.jsonl")
    receipt = out / (stage+".checked.json")
    if check_seal(receipt, out, [out / f for f in files]):
        return "cached"
    scratch = logs / ("merge-"+stage)
    scratch.mkdir()
    with (scratch / "merge.log").open("x") as log, redirect_stdout(log):
        summary = s.merge(out, stage, destination=scratch)
    require(summary == load_json(scratch / files[0]) and summary["status"] == "completed"
            and summary["version"] == index["version"] == s.VERSION
            and summary["stage"] == stage and summary["plan"] == s.sha(index)
            and summary["agents"].keys() == set(labels), "合并回执不完整")
    mode = index["mode"]
    frozen = index["observations"]
    expected = frozen["strata"]["smoke"] if stage == "smoke" else frozen["total"]
    measured = summary["observations"]["total"]
    require(all(measured[k] == expected[k] for k in expected if k != "same_input")
            and measured["same_input"].get("history") == expected["same_input"].get("history"),
            "合并观测诊断与冻结计划不符")
    for label in labels:
        counts = s.LABELS[label]
        n = counts["stable"] if mode == "A" else counts["degraded"] + 100
        require(summary["agents"][label]["count"] == (10 if stage == "smoke" else n),
                f"{label} 合并数不符")
    if stage == "full":
        outcomes = scratch / "outcomes.jsonl"
        require(summary["outcomes_sha256"] == file_hash(outcomes), "正式明细摘要不符")
        keys, rows = [], []
        with outcomes.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                rows.append(row)
                keys.append(tuple(row[k] for k in ("agent", "dataset", "sample_id", "turn")))
        require(s.fingerprint(keys) == s.HASHES[mode], "正式明细覆盖不符")
        require(summary["observations"] == s.observations.report(rows), "观测诊断与明细不符")
        for r in rows:
            identity = r["identity"]
            require(s.observations.compatible(identity["content"], identity["display"])
                    and s.observations.compatible(identity["display"], identity["tokens"])
                    and identity["distinct"] is (identity["display"] == identity["tokens"] == "distinct"),
                    "可区分标记错误")
        check_estimates(summary["estimates"], rows, mode)
        check_estimates(summary["distinct_estimates"], [r for r in rows if r["identity"]["distinct"]], mode)
    for file in reversed(files):
        publish(scratch / file, out / file)
    seal(receipt, hashes(out, [out / f for f in files]))
    return "success"


def check_estimates(estimates, rows, mode):
    """两套估计分别重计目标和每个提示的共同有效分母，空组也须保留。"""
    from . import supplement as s
    groups = ("S",) if mode == "A" else ("D", "S")
    require(all(len(r["group"]) == 2 and all(g in groups for g in r["group"]) for r in rows),
            "正式估计含未知原组")
    names = {"T-F"} if mode == "A" else {"T-F", "T-N", "N-O", "F-N"}
    expected = set()
    for i, view in enumerate(("raw", "sem")):
        for group in groups:
            selected = [r for r in rows if r["group"][i] == group]
            for weight in (("equal", "weighted") if mode == "B" and group == "S" else ("equal",)):
                name = f"{view}_{group}_{weight}"
                expected.add(name)
                block = estimates[name]
                require(block["target"] == len(selected) and block["invalid"] == sum(not r["valid"] for r in selected),
                        "正式估计组别或分母不符")
                if mode == "A":
                    common = sum(r["valid"] and not any(r["leaks"].values()) for r in selected)
                    require(block["reflect_minus_review"]["n_states"] == common, "两种长度共同分母不符")
                for method, (_, filler) in zip(s.METHODS, s.pairs(mode)):
                    require(block[method]["alias_hits"] == sum(r["leaks"][filler] for r in selected),
                            "别名命中数不符")
                    for subset in ("all", "no_alias"):
                        n = sum(r["valid"] and (subset == "all" or not r["leaks"][filler]) for r in selected)
                        results = block[method][subset]
                        require(results.keys() == names and all(v["n_states"] == n and
                                (v["estimate"] is None) == (n == 0) for v in results.values()),
                                "正式配对估计缺项或共同分母不符")
    require(estimates.keys() == expected, "正式估计组别不符")


def cpu(task, dest, logs):
    kind = task["kind"]
    path = local_path(task["input"])
    receipt = dest / "checked.json"
    result = dest / "result.json"
    source_hash = file_hash(path)
    if kind in ARCHIVES:
        require(source_hash == ARCHIVES[kind].SHA256, "作者包摘要不符")
    if receipt.exists():
        require(load_json(receipt) == {"input": source_hash, "result": file_hash(result)}, "复算输入或结果已变")
        return "cached"
    if kind == "scores":
        from .supplement import check_scores
        data = check_scores(path)
    else:
        data = ARCHIVES[kind].audit(path)
    write_json(logs / "result.json", data)
    publish(logs / "result.json", result)
    seal(receipt, {"input": source_hash, "result": file_hash(result)})
    return "success"


def steps(task, dest, logs, lock, window, commit, report):
    if task["id"] not in ("A", "B"):
        yield "audit", lambda: cpu(task, dest, logs)
        return
    out = dest / "paired"
    yield "prepare", lambda: prepare(task, dest, logs, lock, commit)
    for stage in ("smoke", "full"):
        yield stage, lambda stage=stage: workers(task["id"], out, stage, logs, lock, window, report)
        yield "merge_"+stage, lambda stage=stage: merge(out, stage, logs)


def run_task(task, dest, logs, lock, window, commit, report):
    work = list(steps(task, dest, logs, lock, window, commit, report))
    results = {}
    failed = None
    for step, execute in work:
        if failed:
            report(step, "skipped", prerequisite=failed)
            results[step] = "skipped"
            continue
        report(step, "running")
        try:
            if not results:
                check_task(task, dest.parent)
                if isinstance(window, ExclusiveApproval) and task["id"] in REGISTERED_PLANS:
                    verify_registered(task, dest)
                dest.mkdir(exist_ok=True)
                seal(dest / "task.json", task)
            results[step] = execute()
            report(step, results[step])
        except KeyboardInterrupt:
            report(step, "interrupted")
            raise
        except Exception as error:
            failed = step
            results[step] = "blocked" if isinstance(error, Blocked) else "failed"
            with (logs / "error.log").open("x", encoding="utf-8") as log:
                traceback.print_exc(file=log)
            report(step, results[step], reason=str(error))
    return results


def run_queue(args, tasks, *, exclusive=None):
    base = args.out.resolve()
    if args.resume:
        require((base / "queue.json").is_file(), "恢复必须指定原队列目录")
    else:
        base.mkdir(parents=True)
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal(base / "queue.json", {"commit": args.commit, "root": str(base)})
        attempt = base / "attempts" / uuid4().hex
        attempt.mkdir(parents=True)
        write_json(attempt / "tasks.json", {"tasks": tasks})
        summary = {}
        window = None
        if args.execute_gpu and exclusive is not None:
            window = exclusive
            write_json(attempt / "exclusive.json", dict(mode="exclusive", registration=REGISTRATION,
                                                       tasks=list(window.tasks), exclusive_confirmed=True))
            write_json(attempt / "scheduler.json", dict(scheduler_commit=window.scheduler_commit,
                                                       execution_commit=args.commit))
        elif args.execute_gpu:
            window = attempt / "window.json"
            try:
                write_json(window, load_json(args.window))
            except (OSError, ValueError) as error:
                print("窗口不可读，继续 CPU 项", error, flush=True)
        print("本次记录", attempt, flush=True)
        with (attempt / "events.jsonl").open("x", encoding="utf-8") as events:
            for task in tasks:
                name = task["id"]
                logs = attempt / name
                logs.mkdir()

                def report(step, status, **details):
                    event = dict(time=datetime.now(timezone.utc).isoformat(), task=name,
                                 step=step, status=status, **details)
                    line = json.dumps(event, ensure_ascii=False)
                    events.write(line+"\n")
                    events.flush()
                    os.fsync(events.fileno())
                    print(line, flush=True)

                summary[name] = run_task(task, base / name, logs, lock.fileno(), window, args.commit, report)
        write_json(attempt / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return int(any(value not in ("success", "cached") for steps_done in summary.values()
                       for value in steps_done.values()))


def main(argv=None, *, scheduler_commit=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="独立核验的完整发布提交号")
    parser.add_argument("--dry-run", action="store_true", help="仅检查任务表、作者包摘要与输入文件是否在位")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute-gpu", action="store_true")
    resource = parser.add_mutually_exclusive_group()
    resource.add_argument("--window", type=Path, help="本地已批准四卡时段与预登记号")
    resource.add_argument("--exclusive", type=Path, help="限双发布树入口，已确认的四卡独占授权文件")
    args = parser.parse_args(argv)
    if args.exclusive or scheduler_commit:
        if not (args.exclusive and scheduler_commit and args.resume and (args.execute_gpu or args.dry_run)):
            parser.error("独占恢复须用 scripts/resume_supplement.py、--resume、--exclusive 和 --execute-gpu 或 --dry-run")
    elif args.execute_gpu != bool(args.window):
        print("缺 --execute-gpu 或 --window，仅执行可用的 CPU 项", file=sys.stderr)
        args.execute_gpu = False
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    try:
        require(args.commit == git_output("rev-parse", "HEAD") and re.fullmatch("[0-9a-f]{40}", args.commit),
                "提交号不符")
        require(not git_output("status", "--porcelain", "--", "work2", "configs",
                               "scripts/report_retrieval_deployment.py"), "运行代码或配置目录有未提交更改")
        tasks = check_table(load_json(args.config))
        exclusive = exclusive_approval(args.exclusive, scheduler_commit) if args.exclusive else None
        if exclusive:
            base = args.out.resolve()
            require(load_json(base / "queue.json") == {"commit": args.commit, "root": str(base)},
                    "独占须恢复原提交和原绝对 OUT")
        if args.dry_run:
            status = 0
            for task in tasks:
                try:
                    check_task(task, args.out.resolve(), dry=True)
                    if exclusive and task["id"] in REGISTERED_PLANS:
                        verify_registered(task, args.out.resolve() / task["id"])
                    print(task["id"], "静态预检通过")
                except Exception as error:
                    print(task["id"], "静态预检失败", error)
                    status = 1
            return status
        return run_queue(args, tasks, exclusive=exclusive)
    except KeyboardInterrupt:
        return 130
    except (ValueError, TypeError, KeyError, OSError, AttributeError, subprocess.SubprocessError) as error:
        parser.error(str(error))


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
