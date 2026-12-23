#!/usr/bin/env bash
# AS3 part A (reflection fillers, prompts without the protocol sentence, rewordings; 14 agents). Inference only.
# Part B (sampling, 10 agents) goes through scripts/run_as3s.sh, which sets AS3_KIND=as3s and calls this script.
# Protocol: research/AS3_PROTOCOL.md. Guide: docs/AS3_FACTORY_GUIDE.md. Retrieval must be the 4-card deployment of the sources.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-help}
shift || true
kind=${AS3_KIND:-as3}
py=${U1_PYTHON:-${AC_PYTHON:-python}}
root=${AS3_ROOT:-outputs/u1}
case "$kind" in
  as3)  agents="v03_3b_ppo v03_3b_grpo zs_llama32_3b v01_7b_ppo v03_7b_ppo v03_7b_grpo v03_7b_it_grpo zs_qwen25_7b stepsearch_7b research_7b v03_14b_ppo v03_14b_it_grpo v03_32b_grpo research_32b"
        smoke_agents="v03_3b_ppo zs_llama32_3b stepsearch_7b research_7b" ;;
  as3s) agents="v03_3b_grpo zs_llama32_3b v01_7b_ppo v03_7b_ppo v03_7b_it_grpo zs_qwen25_7b stepsearch_7b research_7b v03_14b_it_grpo research_32b"
        smoke_agents="v03_3b_grpo zs_llama32_3b stepsearch_7b research_7b" ;;
  *) echo "AS3_KIND 只能是 as3 或 as3s" >&2; exit 1 ;;
esac
if ! command -v "$py" >/dev/null 2>&1; then printf '%s\n' 'Python 不存在；请设置 U1_PYTHON。' >&2; exit 1; fi
step() { printf '\n==== %s [%s] %s ====\n' "$(date '+%m-%d %H:%M')" "$1" "$2"; }
variant_of() {
  "$py" -c "import json,sys
v={a['label']:a['prompt_variant'] for f in ('configs/u1x_agents.json','configs/u1l_agents.json') for a in json.load(open(f))['agents']}
print(v.get(sys.argv[1],'bounded'))" "$1"
}
resources() {  # same as AS2: 32B on GPUs 1-3 at 0.85 beside the 4-card retrieval, the others on all four at 0.75
  case "$1" in
    *32b*) gpus=${AS_GPUS_32B:-1,2,3}; mem=${AS_GPU_MEM_32B:-0.85} ;;
    *)     gpus=${AS_GPUS:-0,1,2,3};     mem=${AS_GPU_MEM:-0.75} ;;
  esac
}
known() { case " $agents " in *" $1 "*) ;; *) echo "$1 不在本实验的智能体名单里：$agents" >&2; exit 1 ;; esac; }
setup() {  # setup LABEL: paths, resources and the frozen plan
  label=$1; known "$label"; v=$(variant_of "$label"); d=$root/$label; local_cfg=configs/local.u1_${label}.json; protocol=configs/${kind}_${v}.json
  for f in "$local_cfg" "$protocol" "$d/sources/sources.jsonl" "$d/pcr/states.jsonl" "$d/pcr/run_manifest.json"; do
    [[ -f "$f" ]] || { echo "缺文件 $f（$label）" >&2; exit 1; }
  done
  resources "$label"
  if [[ ! -f "$d/${kind}_plan/plan.json" ]]; then   # every degraded state of the main run and 100 stable states; no wrong ones
    "$py" -m work2.pcr prepare --sources "$d/sources/sources.jsonl" --protocol "$protocol" --select-from "$d/pcr" \
      --stable-sample 100 --wrong-sample 0 --output "$d/${kind}_plan"
  fi
}
ready() {  # ready LABEL [extra as3_check arguments]
  setup "$1"; shift
  step "$label" "$kind 自检"
  "$py" -m work2.as3_check ready --label "$label" --kind "$kind" --u1-root "$root" --local "$local_cfg" --gpus "$gpus" \
    --gpu-memory-utilization "$mem" --output "$d/${kind}_check.json" "$@"
}
execute() {  # execute OUT [--smoke]
  local out=$1; shift
  local extra=("$@")
  if [[ -d "$out" ]]; then extra+=(--resume); fi
  "$py" -m work2.pcr run --plan-dir "$d/${kind}_plan" --run-dir "$out" --protocol "$protocol" --local "$local_cfg" \
    --gpus "$gpus" --gpu-memory-utilization "$mem" --on-control-mismatch record ${extra[@]+"${extra[@]}"}
}
smoke_one() {
  setup "$1"
  if [[ ! -f "$d/${kind}_smoke/states.jsonl" ]]; then
    ready "$1"
    step "$label" "$kind 冒烟（GPU $gpus，显存 $mem）"
    execute "$d/${kind}_smoke" --smoke
  fi
  "$py" -m work2.as3_check repro --smoke --label "$label" --kind "$kind" --u1-root "$root" --output "$d/${kind}_smoke_repro.json"
}
run_one() {
  setup "$1"
  if [[ ! -f "$d/$kind/states.jsonl" ]]; then
    ready "$1"
    step "$label" "$kind 正式运行（$v 格式，GPU $gpus，显存 $mem）"
    execute "$d/$kind"
  fi
  "$py" -m work2.as3_check repro --label "$label" --kind "$kind" --u1-root "$root" --output "$d/${kind}_repro.json"
}
past_deadline() {  # AS3_DEADLINE="2026-12-26 08:00": start no further agent after this time
  [[ -n "${AS3_DEADLINE:-}" ]] && (( $(date +%s) >= $(date -d "$AS3_DEADLINE" +%s) ))
}
case "$mode" in
  test)   "$py" -m unittest discover -s tests -q ;;
  check)  # all agents, or the ones named; reports every agent before failing
    failed=""
    for a in ${@:-$agents}; do ( ready "$a" ) || failed="$failed $a"; done
    [[ -z "$failed" ]] || { echo "自检不通过：$failed" >&2; exit 1; }
    echo "自检全部通过。" ;;
  smoke)  for a in ${@:-$smoke_agents}; do smoke_one "$a"; done; echo "冒烟全部通过。" ;;
  run)    run_one "${1:?缺少智能体标签}" ;;
  all)
    for a in $smoke_agents; do
      grep -q '"ok": true' "$root/$a/${kind}_smoke_repro.json" 2>/dev/null || { echo "先跑 smoke：$a 还没有通过的冒烟记录" >&2; exit 1; }
    done
    for a in $agents; do
      if past_deadline; then echo "已过 AS3_DEADLINE，不再启动新的智能体；之后重跑同一条命令即可接着跑。"; exit 0; fi
      run_one "$a"
    done
    echo "$kind 全部完成。" ;;
  status)
    for a in $agents; do
      if [[ -f "$root/$a/$kind/states.jsonl" ]]; then echo "$a 完成"
      elif [[ -d "$root/$a/$kind" ]]; then echo "$a 进行中或中断：$(cat "$root/$a/$kind"/workers/worker_*/states.jsonl 2>/dev/null | wc -l) 个状态"
      else echo "$a 未开始"; fi
    done ;;
  summary) "$py" -m work2.as3 --u1-root "$root" --output "${1:-outputs/paper/as3}" ;;
  *) printf '%s\n' "$kind 用法: test | check [标签…] | smoke [标签…] | run 标签 | all | status | summary [输出目录]"
     printf '%s\n' '环境变量：U1_PYTHON AS_GPUS AS_GPU_MEM AS_GPUS_32B AS_GPU_MEM_32B AS3_DEADLINE。详见 docs/AS3_FACTORY_GUIDE.md' ;;
esac
