# 投稿前四天｜厂内一次执行指南

只排两件事。第一优先用 CPU 核老 U1N 自然失败逐状态配对。它直接检验结论能否延伸到没有人为打乱顺序的失败。唯一 GPU 候选是 RAG-Gym 检索中核查的同历史等长扩展。两条线可并行，任一缺件都继续另一条。按数据、版本、覆盖和工期取舍，不能按差值方向取舍。两者均不设置为投稿前提。

| 相对窗口 | 执行和交付 |
|---|---|
| 距投稿约四天，今天 | 立即查老 U1N 原件并运行 CPU 核验。同时确认 RAG 旧 OUT、基座许可、固定资产和现成索引。条件齐才用获批单卡跑前 32 题 |
| 约三至两天 | 先交 CPU 摘要。用实测卡时、覆盖和保真判断能否做完同版 1,000 题含小试。不能按时完成就只交小试和缺项 |
| 距投稿 24 小时 | 截止接收本次可入稿证据，留给双语修订和附件核验。未齐的结果另列，保留断点。这个时间点不用于强杀进程 |

既有 A/B/C 若完成就跳过。未完项按[原指南](SUPPLEMENT_FACTORY_GUIDE.md)在旧版本和原 OUT 续接，逐项记录状态。勿串成遇错即停的命令。新任务不走 CUADebug 队列，不开 GUI，不重跑 U1N、AS1 或历史模型，不用替代模型。不要把额外工作塞进旧输出目录。

## 快速执行

在当前发布仓运行 [连续脚本](../scripts/run_presubmission.sh)。先把本地路径设为环境变量。只做 CPU 时只需 `U1` 和 `RUNS`。GPU 路线先按第 2 节核验现有 Llama 和作者 DPO，再准备 `RG`、`GPU_OUT` 与 `ASSETS`。

```bash
export U1="${U1:?先设置原 outputs/u1 的绝对路径}"
export RUNS="${RUNS:?先设置历史输出之外的运行目录}"
bash scripts/run_presubmission.sh --u1-root "$U1" --out "$RUNS"
```

要同时核两项，用下列参数 **替代** 上一条 CPU 命令。默认只执行 CPU 和 GPU 资产预检。需要开小试时，先设置实际资源批号和获批的单张 GPU，再显式指定 `pilot`。

```bash
queue=(--u1-root "$U1" --out "$RUNS" --rag-repo "$RG" --rag-out "$GPU_OUT" --assets "$ASSETS")
bash scripts/run_presubmission.sh "${queue[@]}"
```

已核准小试的执行者可从同样的参数直接走下列入口。用已批准的单卡设置 `CUDA_VISIBLE_DEVICES` 后再执行。

```bash
bash scripts/run_presubmission.sh "${queue[@]}" --rag-stage pilot --batch "${BATCH:?先设置实际资源批号}"
```

脚本先出 CPU 路径，再独立执行已选 RAG-Gym 阶段。退出掩码 1 为 CPU 未齐、2 为 RAG 未齐、3 为两项均未齐。小试与全量使用同一个 `GPU_OUT`。全量按下文实测预算核准后显式运行。CPU 每次写进新的 `RUNS/cpu-*/result/`，第 3 节回传时用实际打印的结果目录设置 `CPU_OUT`。

## 1. 当前发布版只做 CPU

在已批准的同步环境快进，运行中的旧目录不要切分支。无网络环境使用已核验的本地发布副本。禁用强推、重置和在厂内改协议。停在错误版本时先核实再运行。

```bash
git status --short --branch
git pull --ff-only origin feat/credit-testbed
git rev-parse HEAD
export NEW="$(git rev-parse --show-toplevel)"
export PY="$(command -v python3)"
export RELEASE=4726fd15e98fa1bccd5d5eefeda0340775262d75
export U1="${U1:?先设置原 outputs/u1 的绝对路径}"
export CPU_OUT="${CPU_OUT:?先设置新建 CPU 输出目录的绝对路径}"
cd "$NEW"
"$PY" -B -m unittest discover -s tests -p test_u1n_pairs.py
cpu_rc=0
"$PY" -B -m work2.u1n_pairs --u1-root "$U1" --output "$CPU_OUT" || cpu_rc=$?
printf 'U1N 退出码 %s\n' "$cpu_rc"
```

仅使用本仓原读入函数。核查 [旧 AS1/U1N 指南](AS1_U1N_FACTORY_GUIDE.md)及[厂内修订清单](ACL_MAIN_REVISION_FACTORY_GUIDE.md)中原 14 个智能体。无需 AS1、模型、检索器或 GPU。每个 `$U1/<label>/` 下查 `u1n/{states.jsonl,run_manifest.json,run_plan.json}`、`u1n_plan/plan.json` 和 `sources/sources.jsonl`。只读原件，不执行输入里的命令，不读取清单里任意外部路径。若源轨迹已归档，用冻结摘要对照原存档，按标准相对布局提供只读副本或链接，不改原目录。

- 旧 `work2.as1u1n.analyze` 要求 AS1 与 U1N 都可用。单独核验调用 `paper_h1.agent_rows`、`pcr_analysis.derive`、`paper_robust.boot`，沿用 `as1u1n.AGENTS/NATURAL`。核清单完成态、文件哈希、重复、计划键和两次原样续写。按旧规则剔除原样重放不一致状态，单报数目。
- 每行键为智能体、数据集、题 ID、检索轮次。按原顺序重放的 `clean_a.em` 定初错和初对，不按首次换序或另一条源轨迹分组。旧 `natural_block` 在 raw 与 sem 都用同一 `y0`，启发式仅可能改分支终局。主结果锁存档 raw EM，不从文本重新打分、不填零。sem 只列诊断计数。该分析区别于两序均错、换序后退化及每题一次策略。
- 初错看修复，初对看额外损害，全体看净准确率差。复查 review 对 neutral、反思 reflect 对 neutral_reflect，各自再对首次换序 perm_1。四格始终按终局正误计，`prompt_only` 是仅提示正确。修复和净差为提示减对照，额外损害取反。按数据集分层、同一题的跨智能体所有轮次整簇重抽 2,000 次，种子 42。配对区间供复核，稿件维持点估计。
- 退出 0 即 `review_required`，仍须项目核验。要求完整 14 项、11,428 初错、6,064 初对，原始 EM 三率依次 4.95%、5.83%、5.41%。从未舍入计数独立核两组相对首次换序的 −0.46、+0.42 个百分点、相对填充的 +0.62、+1.31 及填充比。不得用已舍入率反推数对。若不吻合，报告实值并排查组别、评分与版本，不迁就旧数。
- 退出 2 时先检查有无 `u1n_pairs.json`。存在则为诊断结果，核 `agents` 中逐智能体缺件、异常、剔除、源摘要和 `display_checks`。缺状态或清单、摘要冲突、非法臂或重复会隔离整项。只有来源旁证缺失时可保留已核状态作诊断。其余项照算，不能当完整面板。参数或文件系统问题可能没有结果，排除后用新 CPU_OUT 重读，不覆盖旧文件。仅凭汇总、缺配对或缺来源时维持原稿限制。

## 2. 固定发布版只做 RAG-Gym

### 2.1 先核基座，复用现有的官方 Llama

**推荐核验现有 Llama-3.1-8B-Instruct。** 登记的主策略用 [Meta 基座](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) 加[作者 HotpotQA DPO LoRA](https://huggingface.co/RAG-Gym/ReSearch-HotpotQA-DPO/tree/240691a96951b10e4474a9920fd235dd2b6c1d2c)，子问答单独用未合并的同版基座。复用一份基座文件，运行时仍分别加载两套模型。BGE v1.5 与 BM25/HNSW 只做检索。任何臂都不用 Qwen3-8B，也不另开模型实验。CPU 复算无需上述资产。

[本地核对工具](../scripts/prepare_llama_base.py)只读模型字节，在当前新发布版执行，不放入已登记工作树。它不下载、不解包、不导入模型。仅凭模型名、分片名和架构无法确认版本。按[官方固定清单](../configs/llama31_8b_instruct.files.json)核四个分片、索引、模型配置、生成配置和三份分词器文件，共十个文件。普通文件比 Git blob 标识。公开树遮挡了 LFS 内容摘要，分片用本地实算 SHA-256 生成标准 Git LFS v1 指针，再比指针长度和公开 Git blob 标识。模型须有合法使用权限。

```bash
export NEW="$(git rev-parse --show-toplevel)"
export PY="$(command -v python3)"
export RELEASE=4726fd15e98fa1bccd5d5eefeda0340775262d75
export LLAMA="${LLAMA:?先指定实际基座目录的绝对路径，HF 缓存选具体 snapshots 版本目录}"
"$PY" -I -B "$NEW/scripts/prepare_llama_base.py" --model-dir "$LLAMA"
```

核对回执的 `status=base_verified` 和 `revision=0e9e39f249a16976918f6564b8830bc894c89659`。这一步不写配置或启动推理。任何文件缺失、LFS 指针、同名异版、量化或已合并权重均不能替代；拒绝时先报告差异，不伪填版本号。现有 OUT **只做原基座的只读核对**，继续使用原配置文件、同一绝对路径、同一已登记提交和原 OUT，跳过下一段。若原绑定与固定版本不符，停下报告，勿改锁或重跑。

### 2.2 仅全新 OUT 准备本地配置

先确认没有同批已启动的 OUT。准备仓外资产草稿，或复用已有的未冻结草稿。新建草稿示例见下。用本地编辑器填写其他路径、已核实的来源和使用许可，保留模板中的基座占位，下一步自动填入。厂内不得自行修改登记或审批。

```bash
export DRAFT="${DRAFT:?指定本地草稿 JSON 的绝对路径}"
export ASSETS="${ASSETS:?指定尚不存在的新资产 JSON 绝对路径}"
cp -n "$NEW/configs/published_assets.example.json" "$DRAFT"
```

<a id="rag-asset-paths"></a>

**填写 `adapter`、`bge` 和 `chunks`**。在 `DRAFT` 中填三个不同的本地绝对目录，表中所列文件直接平铺在对应目录下。预检报缺项时，先核对已有副本的路径和目录层级，排除软链接、缓存根目录和 LFS 指针。仅按已批准的渠道和许可准备缺件，核实来源后保留模板的固定版本。

| 路径字段与固定发布页 | 用途和目录内的关键文件 | 版本字段与固定值 |
|---|---|---|
| `adapter` · [RAG-Gym/ReSearch-HotpotQA-DPO](https://huggingface.co/RAG-Gym/ReSearch-HotpotQA-DPO/tree/240691a96951b10e4474a9920fd235dd2b6c1d2c) | Llama 主策略加载的作者 DPO LoRA，保持未合并。放 `adapter_config.json`、`adapter_model.safetensors`（约 604 MB）和原配 `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json` | `adapter_revision` = `240691a96951b10e4474a9920fd235dd2b6c1d2c` |
| `bge` · [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a) | 检索嵌入模型。核对 `config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json` 和 `vocab.txt` | `bge_revision` = `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| `chunks` · [RAG-Gym/wiki_hotpotqa](https://huggingface.co/datasets/RAG-Gym/wiki_hotpotqa/tree/2b6bd8eaa166c815466b5cc9f1a3bbc34f40d288/chunk) | 检索语料。填 `wiki_hotpotqa/chunk/` 这一层，直接含 156 个分片（`AA.jsonl` 至 `FZ.jsonl`）。评测问答文件另放在 `source` 下 | `corpus_revision` = `2b6bd8eaa166c815466b5cc9f1a3bbc34f40d288` |

`source` 固定在 `97ce17e498746b5d0c14a4f587e7c92753f5ecc2`，保留 `dataset/hotpotqa/hotpot_dev_fullwiki_v1.json`。两套索引须使用上述同版分块。`lucene` 填 BM25 索引目录（含 `segments_*`），`dense` 填用上述 BGE 构建的 FAISS HNSW 内积索引目录（含 `faiss.index` 和 `metadatas.jsonl`），勿填 BGE 权重目录。核对分块顺序和建库记录的 `index_recipe_sha256`，详见[固定版资产表](https://github.com/CathyMuo/work2_byd/blob/4726fd15e98fa1bccd5d5eefeda0340775262d75/docs/PUBLISHED_REPAIR_FACTORY_GUIDE.md)。四天内缺合格索引就暂缓 GPU，不赶建大库，CPU 任务独立继续。

若上一步回执为 `flat_ready=true`，直接复用，零复制。只有 `flat_ready=false` 且确认允许复制时，先设置 `FLAT` 为仓外全新绝对路径。HF 缓存链接及带 README.md、无后缀许可证等不兼容布局均需这个步骤。目标父目录须存在，至少有 16,069,722,669 字节加 256 MiB 可用空间。只将十个推理文件物化为普通文件，授权材料仍须按许可保存，原目录不变。

```bash
prepare=("$PY" -I -B "$NEW/scripts/prepare_llama_base.py" --model-dir "$LLAMA" --assets-in "$DRAFT" --assets-out "$ASSETS")
# 直接复用时不要设置 FLAT。只有明确需要新目录时才设置 FLAT。
if [ -n "${FLAT:-}" ]; then prepare+=(--materialize "$FLAT"); fi
"${prepare[@]}"
```

必须看到 `config_created=true` 和 `flat_ready=true` 才使用这份副本。仅更新 `base` 与 `base_revision`，不会替你同意许可、准备适配器或批准用卡。目标已存在时拒绝，禁止用旧文件冒充新结果。回执的 `gpu_preflight=not_run` 表示尚未通过运行资产预检。

### 2.3 回到登记版预检、小试和续跑

从新版本仓读取本指南，实际 RAG 命令始终在登记发布版工作树中执行。优先查现有 OUT 的 `published.json`、`rag/plan.json`、`rag/assets.lock.json` 和已有状态。已有 OUT 使用原绝对路径、原提交、原资产和原环境续跑，原目录仍有执行者时只观察。已跑完的阶段直接验收，不能为新版指南重生成。若发现其他 SHA 或不明旧目录，保留现场并报告，不拼接、不自动新开批次。

```bash
cd "$NEW"
export RG="${RG:?先设置登记版工作树路径}"
export GPU_OUT="${GPU_OUT:?先设置旧 OUT 或新任务的固定 OUT}"
export ASSETS="${ASSETS:?先设置已核本地资产 JSON 路径}"
if [ ! -e "$RG" ]; then
  git worktree add --detach "$RG" "$RELEASE"
fi
git -C "$RG" rev-parse HEAD
git -C "$RG" status --short
if [ -f "$GPU_OUT/published.json" ]; then cat "$GPU_OUT/published.json"; fi
cat "$RG/configs/published_release.json"
```

核对 HEAD 为上述 40 位值、工作树干净、登记 `W2-EXT-20270101-01` 已签发。保留同一个 OUT，CPU_OUT 与 GPU_OUT 必须分离。若首次准备本地配置，按[固定版指南第 2 节](https://github.com/CathyMuo/work2_byd/blob/4726fd15e98fa1bccd5d5eefeda0340775262d75/docs/PUBLISHED_REPAIR_FACTORY_GUIDE.md)从示例填写。上轮预填的登记号不变，厂内不签发。只按当地审批准备资源。

```bash
run_rag() (
  cd "$RG" || exit 64
  test "$(git rev-parse HEAD)" = "$RELEASE" || exit 64
  "$PY" -B -m work2.published --task rag --out "$GPU_OUT" "$@"
)
pre_rc=0
run_rag --stage preflight --assets "$ASSETS" || pre_rc=$?
printf 'RAG 预检退出码 %s\n' "$pre_rc"
cat "$GPU_OUT/rag/preflight.status.json"
```

缺件即报具体项。优先复用已冻结、同语料同版本的 BM25 和 BGE HNSW 索引。若无合格索引，本轮默认不从头下载或重建约 34 GB 级语料库。基座授权、原 LoRA、分词器、原 QA、语料、索引、依赖、可用单卡任一缺失都不要开生成。按固定指南先做无权重 `adapter_check`、`token_check`。以下在同一终端执行。只有本次预检成功、两项检查通过、批准持卡且尚需小试时启动 pilot。原小试中断则原命令续跑，已完成阶段不重复启动。

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?先设置获批的单张 GPU 编号}"
export BATCH="${BATCH:?先设置实际资源批号}"
rag_checks() (
  cd "$RG" || exit 64
  source_dir=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["source"])' "$ASSETS") || exit 2
  dpo_dir=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["adapter"])' "$ASSETS") || exit 2
  "$PY" -B -m work2.published.adapter_check --source "$source_dir" || exit 2
  "$PY" -B -m work2.published.token_check --source "$source_dir" --adapter "$dpo_dir"
)
pilot_rc=0
if [ "$pre_rc" = 0 ] && rag_checks; then
  run_rag --stage pilot --assets "$ASSETS" --batch "$BATCH" --arms RNFU || pilot_rc=$?
  printf '小试退出码 %s\n' "$pilot_rc"
  cat "$GPU_OUT/rag/pilot.status.json"
fi
```

沿用[签发协议](https://github.com/CathyMuo/work2_byd/blob/4726fd15e98fa1bccd5d5eefeda0340775262d75/research/PUBLISHED_REPAIR_PROTOCOL.md)。只做 R 原核查、N 同历史空槽、F 完整输入等长、U 清历史重启。O 不排。初答正误不触发分支。目标是检索中暂答到终局的纠错与损害，不写作已发表答后修复率复算。

核小试 32 题、主三臂有效父至少 10、初错及初对各至少 2、两层分别至少 95% 配齐，U 单列但须完成。核登记版实际输入、保真、失败原因及资源，不按效果方向做决定。全量包括原 32 题，共 1,000 题，沿同一计划复用断点。完整初错至少 100、初对至少 50，两层覆盖各至少 95%。缺件、错误或覆盖不足时回传诊断，不换模型、不调口径、不追样本。

**排期建议，非登记判据。** 用一张卡的实际持卡墙钟，计入启动、等待、断点重算，调度器账单优先。保守用小试全流程小时数乘 968/32，再留 30% 波动和至少 2 小时核验。下例填距收证窗口的小时数，已先从投稿剩余时长扣除 24 小时。若卡时或墙钟不足，不启动全量。已有进度按实际剩余题数估算。

```bash
"$PY" - "${PILOT_HOURS:?32 题实际单卡小时}" "${HOURS_TO_EVIDENCE:?距收证剩余小时}" "${GPU_HOURS_LEFT:?获批剩余卡时}" "${ITEMS_LEFT:-968}" <<'PY_BUDGET'
import sys
pilot, available, gpu = map(float, sys.argv[1:4])
remaining = int(sys.argv[4])
assert pilot > 0 and available >= 0 and gpu >= 0 and 0 <= remaining <= 968
cost = pilot * remaining / 32 * 1.30
print("预计卡时", round(cost, 2), "含核验所需小时", round(cost + 2, 2),
      "排期可容纳", cost <= gpu and cost + 2 <= available)
PY_BUDGET
```

仅在小试、版本、保真、资源和收证时间都合格时运行。中断后原命令、原目录续跑。禁止绕过检查或为了四天窗口硬杀进程。

```bash
run_rag --stage full --assets "$ASSETS" --batch "$BATCH" --arms RNFU
run_rag --stage report --scope full
```

## 3. 分项回传

CPU 可先交，不等 GPU。新建空的回传目录，只收以下匿名汇总。RAG 只到小试时选 pilot；有全量时另核 full。报告重算如与生成汇总不符，保留两者并报告，不作通过。无 RAG 结果就只报缺项，跳过对应命令。

```bash
export RETURN="${RETURN:?先设置全新匿名汇总目录的绝对路径}"
mkdir -m 700 "$RETURN"
if [ -f "$CPU_OUT/u1n_pairs.json" ]; then cp -n "$CPU_OUT/u1n_pairs.json" "$RETURN/"; fi
for scope in pilot full; do
  if [ -f "$GPU_OUT/rag/$scope.json" ]; then
    run_rag --stage report --scope "$scope" || printf '%s 待查\n' "$scope"
    cp -n "$GPU_OUT/rag/$scope.json" "$GPU_OUT/rag/audit_$scope.json" "$RETURN/"
  fi
done
ls -l "$RETURN"
```

人工核查后另报两条任务的提交、状态、可用覆盖、缺件、实际卡时和版本差异。不发送题目、逐题键、输入、轨迹、清单原件、资产路径、批号、密钥或完整日志。经项目独立复核后才决定是否进正文。
