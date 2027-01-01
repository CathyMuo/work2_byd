# 厂内 Claude Code｜已发表修复研究复核与同历史扩展

四天投稿窗口先读[四天执行指南](PRESUBMISSION_FACTORY_GUIDE.md)。准备新配置时直接查 [`adapter`、`bge`、`chunks` 目录与版本对照表](PRESUBMISSION_FACTORY_GUIDE.md#rag-asset-paths)。RAG-Gym 使用独立的 `4726fd15e98fa1bccd5d5eefeda0340775262d75` 工作树与原 OUT。下面涉及模型运行的命令须在该工作树中执行。

**有现成 Llama 时**，先在当前发布版按[四天指南第 2 节](PRESUBMISSION_FACTORY_GUIDE.md)运行[基座核对工具](../scripts/prepare_llama_base.py)。登记固定 Llama-3.1-8B-Instruct 基座，主策略加载作者 DPO LoRA，子问答独立加载同版未合并基座。BGE 与 BM25 仅检索，不换 Qwen3-8B。只有全新任务才生成新配置副本，原 OUT 使用原配置、原路径与原提交。核实基座不能代替授权、适配器、分词器、语料和索引预检。四天内缺合格索引默认不从头建库。

项目预登记号 **`W2-EXT-20270101-01` 已签发**。先核对[冻结协议](../research/PUBLISHED_REPAIR_PROTOCOL.md)和[登记记录](../configs/published_release.json)。先做 32 题小试，小试通过版本、覆盖和恢复核验，且实际资源批准范围足以覆盖预计开销时，可在同一版本继续到 1,000 题。厂内不改代码、协议、登记或旧工件，只填真实资源批号和本地资产信息。以下命令从发布仓根目录运行。独立于[旧 A/B/C 队列](SUPPLEMENT_FACTORY_GUIDE.md)，已完成的旧任务不重跑。不要把新 OUT 放进旧 OUT。

## 1. 快进和 CPU 验收

仅在获准更新的环境快进，离线环境使用已核对的同版副本。先检查分支、工作树和已批准的发布提交。保留旧作业的工作树，运行期间不切版本。下列更新命令仅由厂内在批准的同步路径执行，实验入口自身不联网。

```bash
git status --short --branch
git branch --show-current
git pull --ff-only origin feat/credit-testbed
git rev-parse HEAD
cat configs/published_release.json
export PY="$(command -v python3)"
export BASE="$(pwd)/outputs/published-$(git rev-parse --short=12 HEAD)"
export OUT="$BASE/real"
export ASSETS="$(pwd)/configs/local.published.json"
"$PY" -B -m unittest discover -s tests -p test_published.py
"$PY" -B -m work2.published --out "$OUT" --task cua --stage cpu
"$PY" -B -m work2.published --out "$BASE/synthetic" --task rag --stage synthetic
cat "$OUT/cua/tables.json" "$OUT/cua/rerun.json"
cat "$BASE/synthetic/rag/pilot.json"
```

要求当前分支为 `feat/credit-testbed` 且无本地代码修改。版本不对、工作树脏、历史分叉时停止更新，不能强制重置。标准库入口建议 Python 3.11 或 3.12。CPU 结果须见两个切点各 144，20→43、18→37，差 +15.97、+13.19 个百分点。即使表核算成功，真实 GUI 重跑仍是 `blocked`。合成冒烟使用字符 ID、模拟检索和模拟回答，只验证链路。应有 32 个父记录、`mode=synthetic`、`eligible_for_review=false`，禁止作为真实覆盖或性能回传。

## 2. 先准备本地资产

仅用已批准的资源准备通道下载和验收。权重、许可、账号和语料均留在厂内，禁止在本仓存放。不要执行上游训练、自动构建或下载脚本。准备一个已核准、无网络的 Python 环境和本地 Java。参照[上游依赖说明](https://github.com/RAG-Gym/RAG-Gym/blob/97ce17e498746b5d0c14a4f587e7c92753f5ecc2/requirements.txt)，核 PyTorch、Transformers、PEFT、Accelerate、safetensors、python-liquid、NumPy、FAISS CPU、Pyserini 和相容 JDK。依赖不齐记录缺项，不自动装包。CPU 模板核验与正式生成应使用相同分词器和聊天模板版本。

```bash
cp -n configs/published_assets.example.json "$ASSETS"
cat configs/published_repair.json
```

将本地 JSON 中七个路径换成已物化的绝对目录，不用软链接。不要把整个 HF 缓存根目录当模型目录。项目已预填固定版本，先核验实际来源，确认全部许可证及使用范围后才将 `licenses_accepted` 设为 true。版本、适配器权重或输入不符须反馈，不自行更改固定配置。

| 配置键 | 来源和必要内容 |
|---|---|
| `source` | [RAG-Gym 固定 Git 工作树](https://github.com/RAG-Gym/RAG-Gym/tree/97ce17e498746b5d0c14a4f587e7c92753f5ecc2)，保留本地 Git 对象和 `dataset/hotpotqa/hotpot_dev_fullwiki_v1.json`。核 HEAD、源码摘要、原 47,454,698 字节验证文件和 Git blob。不要改成 CSV |
| `adapter` | [DPO 固定版本](https://huggingface.co/RAG-Gym/ReSearch-HotpotQA-DPO/tree/240691a96951b10e4474a9920fd235dd2b6c1d2c)。只放 adapter_config.json、adapter_model.safetensors、tokenizer.json、tokenizer_config.json、special_tokens_map.json。权重 604,006,176 字节，程序核固定 SHA-256。排除训练状态和 training_args.bin |
| `base` | [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659)，需访问许可。基座与子问答共享这一版本的来源，分别加载。保留 config、generation_config、完整 safetensors 及其分片索引、分词器 JSON 和特殊符号配置。剔除其他格式和插件 |
| `bge` | [BGE-Base 英文 v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a)，平铺模型配置、safetensors、词表和分词器。直接使用本地 Transformer、CLS 和归一化，不加载自定义模块 |
| `chunks` | [wiki_hotpotqa 固定版本的 chunk 目录](https://huggingface.co/datasets/RAG-Gym/wiki_hotpotqa/tree/2b6bd8eaa166c815466b5cc9f1a3bbc34f40d288/chunk)。仅 156 个 JSONL，字段含 id、title、content、contents，ID 如 AA_0。预检比对固定文件名清单摘要，逐文件内容摘要写入本次 `assets.lock.json` |
| `lucene`、`dense` | 本地 Lucene BM25 索引目录、含 faiss.index 与 metadatas.jsonl 的 HNSW 内积目录。固定同一分块、行号与 BGE 版本。只接受来源可靠且审过的本地索引。填写对应建库记录的 `index_recipe_sha256`。原作者同版预建索引未核，必须披露本地重建 |

模型目录为专用平铺目录，只放推理所需 JSON、safetensors、txt、jinja。下载分片不得为指针。上游动态下载、输出求值、在线 API 与插件入口都不调用。仅从固定摘要源码中选取状态转移、检索融合、原模板、子问答和评分定义。Python 层另禁网络连接，仍须在厂内网络隔离环境中运行，包括 Java 子进程。

### 缺索引时单独建库

只在获准且有足够本地磁盘与内存时做。新建库目录须为空。先填 `source, chunks, bge` 并核许可证。程序在本地调用 Pyserini 和本地 BGE。建库成本单列。需要持有向量分片缓存和完整 HNSW 图，预留至少两份 `文档数 × 768 × 4` 字节向量空间，另加图、语料、元数据和 Lucene。CPU 可能耗时很长。

```bash
export INDEX="$BASE/index"
"$PY" -B -m work2.published.build_index --assets "$ASSETS" --out "$INDEX" --device cpu
sha256sum "$INDEX/recipe.json"
```

需要 GPU 建库时，须先有项目签发和真实资源批准，改用新 INDEX，单卡可见，参数换成 `--device cuda --batch "$BATCH"`。同一命令可续跑已核的向量分片，未完成的 Lucene 或最终图需重建。将生成的 `$INDEX/lucene`、`$INDEX/dense` 绝对路径和 recipe 摘要写回本地配置。若已有合格本地索引，跳过建库，保留原建库记录及对应摘要。不得把缺失的索引替换为在线检索或随机后端。

### 无模型检查与文件冻结

```bash
SOURCE=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$ASSETS")
DPO=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["adapter"])' "$ASSETS")
"$PY" -B -m work2.published.adapter_check --source "$SOURCE"
"$PY" -B -m work2.published.token_check --source "$SOURCE" --adapter "$DPO"
"$PY" -B -m work2.published --out "$OUT" --task rag --stage preflight --assets "$ASSETS"
cat "$OUT/rag/preflight.status.json"
```

先确认双路融合、状态、评分、完整模板 R/F 长度相同且 N 较短。文件预检 `scope=files_only` 只表示资产和依赖清点通过，不保证显存、索引内容或真实生成通过。先用新版本准备工具核基座字节，BGE 来源提交及语料版本由准备方核实，程序再冻结实际字节供恢复；不能由本地摘要推断历史作者版本。清单可能有私有路径，勿回传。登记待签发时停在这里。

## 3. 连续执行、小试与全量

项目侧签发时须确认生成尚未开始，在登记文件单独记录 `status=issued`、冻结代码的完整祖先提交 `source_commit`、协议字节摘要 `protocol_sha256` 及是否允许小试达标后继续全量的 `allow_full`。厂内不得自行签发或改开关。若只放行小试就只跑 pilot。版本变更一律新 OUT，旧 OUT 由原版工作树恢复。为同批次无损续跑，应在签发时确定是否条件放行全量。

```bash
export BATCH="${BATCH:?先设置为实际资源批号}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?先设置为获准的一张 GPU 的编号}"
bash scripts/run_published_repair.sh "$OUT" "$ASSETS" pilot "$BATCH"
cat "$OUT/rag/pilot.status.json"
cat "$OUT/rag/pilot.json"
```

连续脚本先做 CUADebug 表核算与重跑预检，再独立核 RAG 资产，成功才跑指定阶段。无 GUI 恢复入口时脚本可返回 1，同时 RAG 已正常完成。退出掩码 1 为 CUADebug 未齐，2 为 RAG 未齐，3 为两项均未齐，0 才是所请求层级全部完成。检查每项的 `*.status.json`，不能只看退出码。不要用 `&&` 或全局遇错退出把两项串断。只执行一个任务时直接用下节 Python 入口。

先小试前 32 题。核 `complete=true`、`coverage_gate=true`、解析异常、初错与初对、N/R/F 输入和真实费用。未匹配填充要看 `missing.no_exact_filler`。小试至少 10 个有效匹配，初错、初对各 2 个以上且两层分别达到 95%。全量另须 100 初错、50 初对且分别达到 95%。不能根据效果决定扩大、选题或改种子。

卡时按实际持卡墙钟乘卡数除 3,600，含初始化、等待和中断后的重算。优先使用调度器账单，按 `rag/history/`、`rag/batches/`、`metrics.resources` 交叉检查。小试 32 条原生路径，另加每个可分叉父状态 N/F/U 三条续写，最多 128 条，不等于 128 次模型调用。全量最多 4,000 条，O 另计。估算时用小试每题原生秒数乘 1,000，再加每个分叉父的其他臂秒数乘预计分叉数，保守取 1,000。或用各模块总预填 token 除预填吞吐，加生成 token 除解码吞吐，加未重叠等待和加载秒数。无吞吐或剩余额度不足就不启动全量。程序不设杀死长任务的总墙钟上限。

```bash
"$PY" -B -m work2.published --task rag --stage full --out "$OUT" --assets "$ASSETS" --batch "$BATCH"
"$PY" -B -m work2.published --task rag --stage report --scope full --out "$OUT"
```

已条件放行且资源覆盖最坏开销时，也可将连续脚本第三个参数改为 `full`，按预检、小试、全量顺序自动检查。程序先读取小试真实断点重新核门槛，不接受手填通过标记。旧任务若也须接续，按旧指南在旧版本与旧 OUT 单独执行，单独记录状态，再运行本队列。

## 4. 分支和恢复

```bash
"$PY" -B -m work2.published --task rag --stage pilot --arms parent --out "$OUT" --assets "$ASSETS" --batch "$BATCH"
"$PY" -B -m work2.published --task rag --stage pilot --arms RNF --out "$OUT" --assets "$ASSETS" --batch "$BATCH"
"$PY" -B -m work2.published --task rag --stage pilot --arms U --out "$OUT" --assets "$ASSETS" --batch "$BATCH"
"$PY" -B -m work2.published --task rag --stage report --scope pilot --out "$OUT"
```

上述是分步运行示例，已全跑时无需再做。R 原核查、N 原协议空槽、F 完整输入严格等长、U 无历史重启。可另用 `--arms O` 重排首次检索的同一批文档，仅作更早分叉的诊断，另记费用，不能替代 F。分步未齐时 `partial` 和返回码 2 属预期。全量分步将 stage 改 full，仍须先过完整小试。一次只允许一个执行者持有 OUT 锁。

同版本、同配置、同 OUT 重发原命令。逐题的父记录和各臂分别原子落盘，核计划、父键、真实输入、文件摘要和分支归属。已核通过的文件不覆盖。中断在单臂内部从该臂头重算，其他臂保留。遇到 `failed` 查看 `rag/errors.json` 的序号和步骤，排查持卡和本地环境。单轮累计三个主要执行错误暂停后续生成。缺件为 `blocked`，覆盖不足为 `below_gate`，都不能写作通过。断点校验失败时封存目录，禁止手改、删除或跨版本复制断点。report 从原子文件重算，无需加载模型。工作目录对其他人不可读，勿公开逐题工件。

## 5. 可选 CUADebug 文件接收

官方公开的初败轨迹不是本入口的输入包。先向作者核两表的 144 题映射、真实切点、两臂输入与逐题终局，或取得获批厂内分支的同等证据。以下是本项目自定的接收合同，不声称上游已有同名字段。只提供经核验的脱敏 JSON，不接收可执行程序、模型文件或压缩包。

- 目录严格含 `manifest.json, parents.json, outcomes.json, evidence.json` 四个普通文件。manifest 为对象，`schema` 取 `work2.cua.v1` 或新三臂的 `work2.cua.extension.v1`，`kind` 取 author、factory 或 synthetic。三臂禁止 author。`files` 为其余三个文件名到真实文件 SHA-256 的映射。使用小写十六进制。
- parents 为数组。每行仅含 `cut, task, attempt, step, snapshot, prefix, initial`。切点取 `root_before` 或 `continue_51`。每个提交的切点须有 144 个唯一任务，两个切点使用同一初败队列。step 是非负整数，后者为 51。initial 为布尔 false。其余四个标识均为受控证据摘要。父键为本仓 `work2.published.common.digest(父行)`。不得通过行序联结。
- outcomes 为数组。原两臂各行仅含 `parent, arm, success, input, terminal`，arm 取 control 或 full，success 为真实布尔判分，input、terminal 为输入与终局摘要。缺失臂不填行。新三臂 arm 取 R/N/F，另需完整渲染后的正整数 `tokens`、剩余步数 `budget` 和摘要 `visual_policy, protocol, decoder, restored_snapshot, history`。后两项必须匹配父快照、历史。原仅历史臂不能混进新三臂。
- evidence 为证明文件名义到摘要的对象，键为 `population, cut_policy, snapshot, model, history_prompt, full_prompt, score_rule, branch_provenance`。factory 另需 `osworld_image, virtualization, restore_test, execution_entry, bedrock_access, model_revision, permissions`。本地另存证据原件供复核。禁止存放凭据或其摘要，访问项只记授权证明文档的摘要。核查来源与完整性后才能使用，不能只凭自报字段宣称作者复算。

```bash
read -r -p '已核的分支包目录 ' PACKET
"$PY" -B -m work2.published --task cua --stage cpu --out "$BASE/packet" --cua-package "$PACKET"
cat "$BASE/packet/cua/paired.json"
```

也可在连续脚本第五个参数提供分支目录。可选 `--cua-proofs` 指向仅含上述七个恢复证明键的 JSON 子集，仅列已报和缺失项。真实恢复执行入口尚未核实，无论凭证是否齐全，`rerun.json` 均保持 blocked。若以后拿到确切入口，应先独立复核命令、模型和恢复一致性，再另行接入。不得拿合成包或替代模型升级资格。

## 6. 匿名聚合回传

只回传 `cua/tables.json`、`cua/rerun.json`、经来源复核的可选 `cua/paired.json`，以及合格阶段的 `rag/pilot.json`、`rag/full.json` 和对应 `rag/audit_*.json`。未达门槛也须如实回报覆盖及失败原因。小试与全量分别回传。人工补录版本差异和总卡时，去除批号、设备标识、厂内路径、账号、日志及任何可定位题目的材料。不要发送整个 OUT、rows、plan、assets.lock、hardware、batches、history、原始错误输出、题目、模型文件或 API 内容。项目侧独立验收后才判断入稿。

以下示例在已完成全量且刚运行 report 后执行。只有小试时将 SCOPE 改为 pilot。复制前复查内容，不自动外发。路径指向新目录，已存在时换新目录，不覆盖。

```bash
export SCOPE=full
"$PY" -B - "$OUT" "$SCOPE" <<'PY'
import json, pathlib, sys
out, scope = pathlib.Path(sys.argv[1]), sys.argv[2]
root = out / "rag"
def load(path):
    return json.loads(path.read_text(encoding="utf-8"))
r = load(root / (scope + ".json"))
audit = load(root / ("audit_" + scope + ".json"))
if r["mode"] != "public_extension" or r["metrics"] != audit["metrics"] or r["plan"] != audit["plan"]:
    raise SystemExit("来源或重算不一致，停止打包")
seconds = sum(x["elapsed_seconds"] for p in (root / "history").glob("*.json")
              if (x := load(p))["stage"] in ("pilot", "full"))
print("单卡进程时间折算小时，须对账", seconds / 3600)
dest = out / ("aggregate-" + scope)
dest.mkdir()
for path in [out/"cua"/"tables.json", out/"cua"/"rerun.json",
             root/(scope+".json"), root/("audit_"+scope+".json")]:
    if path.is_file():
        (dest/path.name).write_bytes(path.read_bytes())
print(dest)
PY
```

该时间包含进程内文件检查，遗漏被外部中断而未落状态的时间，不能替代真实持卡账单。原始失败日志只留厂内。仅有 CUADebug 时单独核查其 tables.json 与 rerun.json，无需等待 RAG。可选分支包经负责人核来源后另交聚合，不复制来源摘要清单。
