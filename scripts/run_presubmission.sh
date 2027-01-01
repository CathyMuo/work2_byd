#!/usr/bin/env bash
# 自然失败 CPU 复算优先。RAG-Gym 以已经登记的版本独立执行。
set -u

usage() {
    cat <<'HELP'
用法：bash scripts/run_presubmission.sh --u1-root U1_ROOT --out OUT
可选：--rag-repo WORKTREE --rag-out RAG_OUT --assets LOCAL_JSON
      --rag-stage preflight|pilot|full --batch 真实资源批号
RAG 默认先做 preflight。pilot 和 full 均须显式选择并获批单卡。
退出掩码 1 表示 CPU 复算未齐，2 表示 RAG 阶段未齐，3 表示两项均未齐。
HELP
}

u1_root= out= rag_repo= rag_out= assets= batch= stage=preflight
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
    esac
    if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then usage >&2; exit 64; fi
    case "$1" in
        --u1-root) u1_root=$2 ;;
        --out) out=$2 ;;
        --rag-repo) rag_repo=$2 ;;
        --rag-out) rag_out=$2 ;;
        --assets) assets=$2 ;;
        --rag-stage) stage=$2 ;;
        --batch) batch=$2 ;;
        *) usage >&2; exit 64 ;;
    esac
    shift 2
done
if [[ -z "$u1_root" || -z "$out" ]]; then usage >&2; exit 64; fi
case "$stage" in preflight|pilot|full) ;; *) usage >&2; exit 64 ;; esac

repo=$(cd "$(dirname "$0")/.." && pwd -P) || exit 64
python_bin=$(command -v "${PY:-python3}") || exit 64
if [[ "$python_bin" != /* ]]; then python_bin="$PWD/$python_bin"; fi
u1_root=$(realpath -m -- "$u1_root") || exit 64
out=$(realpath -m -- "$out") || exit 64
if [[ -n "$rag_repo" ]]; then rag_repo=$(realpath -m -- "$rag_repo") || exit 64; fi
if [[ -n "$rag_out" ]]; then rag_out=$(realpath -m -- "$rag_out") || exit 64; fi
if [[ -n "$assets" ]]; then assets=$(realpath -m -- "$assets") || exit 64; fi
if [[ "$out/" == "$u1_root/"* || ( -n "$rag_out" && "$rag_out/" == "$u1_root/"* ) ]]; then
    echo '新输出路径须位于历史 U1 目录之外' >&2
    exit 64
fi
mkdir -p -- "$out" || exit 64

rc=0
# 每次新建 CPU 导出目录。已有 GPU OUT 沿用，同一次小试的结果可续跑。
audit=$(mktemp -d -- "$out/cpu-XXXXXXXX") || exit 64
if ! (
    cd "$repo" &&
    "$python_bin" -B -m work2.u1n_pairs --u1-root "$u1_root" --output "$audit/result"
); then
    rc=$((rc | 1))
fi
printf 'CPU 汇总：%s\n' "$audit/result/u1n_pairs.json"

rag() {
    local ref=4726fd15e98fa1bccd5d5eefeda0340775262d75 actual
    if [[ -z "$rag_repo" && -z "$rag_out" && -z "$assets" && "$stage" == preflight ]]; then
        echo 'RAG-Gym 未安排，本次仅执行 CPU'
        return 0
    fi
    if [[ -z "$rag_repo" || -z "$rag_out" || -z "$assets" ]]; then
        echo 'RAG-Gym 缺少指定工作树、稳定 OUT 或本地资产清单' >&2
        return 2
    fi
    actual=$(git -C "$rag_repo" rev-parse HEAD) || return 2
    if [[ "$actual" != "$ref" ]]; then
        echo 'RAG-Gym 工作树与预登记启动版本不符' >&2
        return 2
    fi
    cd "$rag_repo" || return 2
    local -a cmd=("$python_bin" -B -m work2.published --task rag --out "$rag_out" --assets "$assets")
    "${cmd[@]}" --stage preflight || return 2
    if [[ "$stage" == preflight ]]; then return 0; fi
    if [[ -z "$batch" || -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
        echo '真实运行须填写资源批号，并只暴露一张获准 GPU' >&2
        return 2
    fi
    if [[ "$stage" == full && ! -s "$rag_out/rag/pilot.json" ]]; then
        echo '先单独完成小试并复核预算，再显式运行 full' >&2
        return 2
    fi
    local source dpo
    source=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$assets") || return 2
    dpo=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["adapter"])' "$assets") || return 2
    "$python_bin" -B -m work2.published.adapter_check --source "$source" || return 2
    "$python_bin" -B -m work2.published.token_check --source "$source" --adapter "$dpo" || return 2
    "${cmd[@]}" --stage "$stage" --batch "$batch" --arms RNFU || return 2
}

if ! (rag); then rc=$((rc | 2)); fi
printf '独立任务退出掩码 %s\n' "$rc"
exit "$rc"
