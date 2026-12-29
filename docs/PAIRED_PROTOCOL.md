# 两个独立的配对重放实验

厂内 Claude Code 从[连续执行指南](SUPPLEMENT_FACTORY_GUIDE.md)启动。下列命令用于独立核验和单步诊断，单步目录须与队列产物分开。

入口为 `python3 -m work2.supplement`，计划版本为 `paired_protocol_v1`。沿用 PCR 的原键、提示、渲染器、评分、贪心续写和分片算法。旧的 AS2、AS3 分组、命令、配置与默认臂保持原样。不要将新输出写入已有运行目录。

## 先做离线核查

在仓库根目录使用装有 NumPy 的 Python。合成测试用字节分词、固定生成器和假检索器。计分预检需要自备已冻结的六臂逐状态 CSV，仓库不附数据。

```bash
python3 -B -m unittest discover -s tests -p 'test_supplement.py'
python3 -B -m work2.supplement check --scores /path/to/state_outcomes.csv
```

CSV 列为 `agent,dataset,sample_id,turn,y0,raw,sem`，后两列均为六位 0/1 字符串，依次为 perm_1、perm_2、perm1_review、perm1_neutral、perm1_reflect、perm1_neutral_reflect。允许以 # 起头的注释。预检只验配置、分组、键与预期排列，不能据此抵扣生成。摘要按四元键排序，UTF-8 制表符分隔，十进制轮次，每行以 LF 结尾。顺序摘要另加两列零基索引串，用逗号分隔。

| 实验 | 固定 H1 入组 | 新生成目标 | 复用条件 |
|---|---|---|---|
| A | 14 个智能体的全部 12,671 个原序和 π₁ 都 EM 正确的状态 | π₁ 上复查与反思各一条协议填充，共 25,342 个位置 | 原抽样 1,400 个稳定状态分别验 AS2 复查、AS3 反思。均通过时剩 22,542 条 |
| B | 全部 1,634 个原序对而 π₁ 错的状态，加原抽样 1,400 个稳定状态 | 同一 π₂ 上两个提示、两个协议填充，共 12,136 条，另加 0–3,034 条 π₂ 无文本 | 仅允许同键同序 H1 的贪心 perm_2。采样的 s_perm2 不可代替 |

对每个智能体按原 `sha256(20261022:sample_id|turn)` 取前 100 个稳定状态。A 的 101–200 名额外复现 π₁ 和两个提示。原提示结局始终取 H1。B 的 π₂ 为 `permutations_for(...)[1]`，和原序、π₁ 均不同。在同一前缀、同一批文档、同一顺序和观测之后单独编码插入文本。两种填充用原 `fill_to` 匹配相应提示，保留原协议尾句。新臂均不加搜索预算。

## 冻结真实输入

此步只读本地材料，用本地分词器逐 token 重建所有目标前缀，不启动检索或模型推理。必须已有完整的 14 份 H1，在原环境中准备。以下命令各自使用全新目录。以下示范均默认重做全部目标，选择复用时在相应 **prepare** 命令末尾加 A 的 `--reuse as2 as3`（可只给其一）或 B 的 `--reuse perm_2`。在查看新结果前冻结策略。

```bash
python3 -B -m work2.supplement prepare --root outputs/u1 --mode A --out outputs/paired_A
python3 -B -m work2.supplement prepare --root outputs/u1 --mode B --out outputs/paired_B
```

- 每个 `<root>/<label>/` 需有 `sources/sources.jsonl`、`pcr_plan/plan.json`、`pcr/{run_plan.json,run_manifest.json,states.jsonl,workers/worker_*/run_manifest.json}`。选用 AS2、AS3 时相应的 `as2_plan/as2`、`as3_plan/as3` 同样需要完整原件。另需 `configs/local.u1_<label>.json`，可用 `--configs` 指定目录。缺件、摘要、原分组、解码设置、版本或已记录条件冲突均停止。不要编辑旧回执绕过检查。
- 沿用 PCR 资产标识。权重按元数据摘要与文件属性比对，语料和索引只有路径、大小和时间，不能证明内容逐字节相同。运行方仍须独立确认原模型、分词器、模板、索引、语料快照及部署，保留真实版本证据。仅有汇总、权重路径或未确认的旧环境不能视为同条件。
- 每个状态的计划将前缀、源、候选、各臂文档次序、观测、实际插入、拼接 token 摘要、余量、参考结局、来源和待生成臂绑定。旧臂没有单独保存输入 token 时按已核源和版本重建，再比对原臂元数据、观测摘要、长度、控制、计分与签名。对应提示和 π₁ 的旧续写必须复现。无合格旧行则补做。观测、签名等发生冲突时停止核查。别名命中只影响主分析，不影响是否已跑。
- 输出包含原题与内部结果，仅在原数据环境留存。记录 `run_plan.json` 的摘要和批准的资源窗口。冻结失败的目录不允许续作完整计划。

## 执行与中断

**只有 worker 加 --execute 才会接触实际检索和 GPU。** 以下为后续执行者的命令模板。应先独立登记并确认四分片检索、显存与授权。两个实验使用各自的 OUT。按计划逐智能体运行，冒烟只执行 v03_3b_ppo、zs_llama32_3b、stepsearch_7b、research_7b 四个智能体，每个数据集按上述哈希取两状态。A 从未抽样稳定组取，B 从自身队列取。每实验共 40 状态，每状态七臂。正式阶段仅在该实验冒烟合并合格后执行。

```bash
OUT=outputs/paired_A
LABEL=v03_3b_ppo
STAGE=smoke
I=0
GPU=0
CUDA_VISIBLE_DEVICES="$GPU" python3 -B -m work2.supplement worker --out "$OUT" --stage "$STAGE" --label "$LABEL" --worker "$I" --execute
```

每个标签要覆盖其 `plan.json` 的全部 `gpus`，I 为零基下标，GPU 取对应物理编号。32B 为 1、2、3，显存比例 0.85，其余为 0、1、2、3，比例 0.75。题号按数据集、题号排序，进程 i 负责 `question_ids[i::进程数]`，同题两轮和全部臂同进程。每进程先核四分片部署，重查至多 40 个源查询，再使用本地 vLLM、BF16、TP=1。服务与环境必须已备好，入口不会代为下载。

```bash
python3 -B -m work2.supplement merge --out "$OUT" --stage smoke
# 将 STAGE 改为 full，用上面的 worker 命令覆盖全部 14 个智能体及各自分片，然后运行
python3 -B -m work2.supplement merge --out "$OUT" --stage full
```

完整状态和检索调用一起写到 `<OUT>/<label>/<stage>/workers/worker_<i>/states.jsonl`，逐行同步，清单记录已确认行数和摘要。中断后用相同命令加 `--resume`。仅接受相同代码、计划、部署配置、分片和已确认的连续前缀。残行、冲突、缺臂、重键、异构断点、同查询漂移一律停止并保留现场。不要截断或覆盖旧文件。合并按智能体验收全部分片，双原样失配正式上限为 2%，复现率每个重复条件至少 99%，冒烟每个重复条件至多一处不同。基础设施失败不当作答错。冒烟不进入正式结果。

## 读数

`outcomes.jsonl` 保留四元键、原组、各臂 EM/H、复用和别名标记。`full.json` 给出合并与分智能体读数。估计值和区间用 0–1 比例刻度，乘 100 为百分点。题簇按数据集分层重抽 2,000 次，种子 42。主报 raw，sem 为原启发式敏感性。no_alias 仅剔除相应填充命中的状态，all 保留命中行，两者均剔除控制失配。全行 A 另报固定分母上下界。

- A 反思为主、复查为辅。稳定组报告填充正确率减提示正确率，正为提示额外损害。若区间下界大于零、上界小于 0.01，正差与小于一个百分点同时成立。两种长度的差中差取共同有效集。
- B 的 O、N、F、T 分别为 π₁ 无文本、π₂ 无文本、π₂ 填充和 π₂ 提示。同一对比集上给 N−O、F−N、T−F 和 T−N，退化组用原号，稳定组反号报损害。first 和 second 是按列名顺序的正确率，独赢数也按列名顺序。稳定样本另报各智能体原稳定数/100 加权值，H 组中由原退化组转入者权重为 1。每种提示都在自身有效集重算 N，不代入全组历史比例。
