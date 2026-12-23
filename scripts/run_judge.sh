#!/usr/bin/env bash
# AS3 part C: one language-model judge rescoring the finished main runs. Protocol: research/AS3_PROTOCOL.md section 5.
# Guide: docs/AS3_FACTORY_GUIDE.md. Needs no retrieval service. The judge is the local Qwen2.5-32B-Instruct used before.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-help}
shift || true
py=${U1_PYTHON:-python}
items=${JUDGE_ITEMS:-outputs/judge/items}
local_cfg=${JUDGE_LOCAL:-configs/local.u1_qwen25_32b_inst.json}
gpus=${JUDGE_GPUS:-1,2,3}
mem=${JUDGE_GPU_MEM:-0.85}
if ! command -v "$py" >/dev/null 2>&1; then printf '%s\n' 'Python 不存在；请设置 U1_PYTHON。' >&2; exit 1; fi
judge() { "$py" -m work2.judge run --items-dir "$items" --local "$local_cfg" --gpus "$gpus" --gpu-memory-utilization "$mem" "$@"; }
case "$mode" in
  collect)  # collect [--human-items F --human-labels F1 F2 --human-key F --fields JSON]
    "$py" -m work2.judge collect --u1-root "${AS3_ROOT:-outputs/u1}" --output "$items" "$@" ;;
  smoke)    judge --run-dir outputs/judge/smoke --smoke ;;
  run)
    grep -q '"status": "completed"' outputs/judge/smoke/run_manifest.json 2>/dev/null || { echo '先跑 smoke。' >&2; exit 1; }
    judge --run-dir outputs/judge/run ;;
  summary)  "$py" -m work2.judge analyze --items-dir "$items" --run-dir outputs/judge/run --output "${1:-outputs/paper/judge}" ;;
  *) printf '%s\n' 'judge 用法: collect [人工标签参数] | smoke | run | summary [输出目录]'
     printf '%s\n' '环境变量：U1_PYTHON JUDGE_ITEMS JUDGE_LOCAL JUDGE_GPUS JUDGE_GPU_MEM。详见 docs/AS3_FACTORY_GUIDE.md' ;;
esac
