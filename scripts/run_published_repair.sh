#!/usr/bin/env bash
# 连续队列。第一个任务失败也会执行第二个，分项掩码与 Python 入口一致。
set -u
if [[ $# -lt 3 ]]; then
    echo '参数 OUT ASSETS preflight|pilot|full [实际资源批号] [CUA分支目录]' >&2
    exit 64
fi
out=$1
assets=$2
through=$3
batch=${4:-}
packet=${5:-}
case "$through" in
    preflight|pilot|full) ;;
    *) echo '阶段不合法' >&2; exit 64 ;;
esac
cd "$(dirname "$0")/.." || exit 64
python_bin=${PY:-python3}
base=("$python_bin" -B -m work2.published --out "$out")
cua=()
if [[ -n "$packet" ]]; then
    cua=(--cua-package "$packet")
fi
rc=0
"${base[@]}" --stage preflight --task cua "${cua[@]}" || rc=1
for stage in preflight pilot full; do
    if ! "${base[@]}" --task rag --stage "$stage" --assets "$assets" --batch "$batch"; then
        rc=$((rc | 2))
        break
    fi
    [[ $stage == "$through" ]] && break
done
echo "队列退出掩码 $rc，分别核查 cua/ 与 rag/ 下对应阶段的状态文件"
exit "$rc"
