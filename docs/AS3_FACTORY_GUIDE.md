# AS3 厂内执行指导

更新：2026-12-23　协议：`research/AS3_PROTOCOL.md`（运行前冻结）　脚本：`scripts/run_as3.sh`、`scripts/run_as3s.sh`、`scripts/run_judge.sh`、`scripts/summarize_outcome_breakdown.py`

| 顺序 | 内容 | 资源 | 估计用时 |
| --- | --- | --- | --- |
| 1. A 部分 `as3` | 反思提示换五种填充；两条提示去掉协议句；两条提示各两种新措辞。14 个智能体，贪心 | 4 卡 + 四卡检索 | 36 卡时，保守 45；四卡 9–11 小时 |
| 2. CPU 汇总 | 对已有结果再做九项统计 | 只用 CPU，**可以和第 1 步同时做** | 预计几十分钟，没有在真实数据上测过 |
| 3. C 部分裁判 | 用 Qwen2.5-32B-Instruct 给已有答案重新判分 | 3 卡，不需要检索 | 至多 4 卡时 |
| 4. B 部分 `as3s` | 其余十个智能体的采样解码 | 4 卡 + 四卡检索 | 29 卡时，保守 37；四卡 7–9 小时 |

**第 1 步最要紧。** 时间不够时按这个顺序做，做到哪一步就回传哪一步；四步互不依赖。用时由以前运行的速度折算，请回传实际用时。

## 0. 规则（同前）

- 不改代码、不改提示、不改显存比例；报错就停下回报，不要绕过。
- 不修改 `research/` 下的文件；运行期间不提交、不拉取代码。
- `configs/local*.json` 不提交。
- 一个部分全部跑完之前，不运行该部分的 `summary`。

## 1. 开跑前

```bash
cd /root/develop/workspace/work2_byd
export U1_PYTHON=/root/develop/persistent-miniconda3/envs/searchr1/bin/python
git status --short                      # 代码和 configs/as3* 不应有改动
git fetch origin && git merge --ff-only origin/feat/credit-testbed
git log --oneline -3                    # 记下提交号；应包含 "Add AS3" 开头的提交
bash scripts/run_as3.sh test            # 期望没有 FAIL / ERROR
ls configs/local.u1_*.json              # 14 个智能体都要有；C 部分另需 local.u1_qwen25_32b_inst.json
ls outputs/u1/*/pcr/states.jsonl | wc -l   # 不少于 14
```

合并提示不能快进时，停下，回传 `git status` 和 `git log --oneline -5`。

## 2. 恢复四卡检索服务

源轨迹用的是 **4 分片**检索。分片数等于检索服务启动时能看到的 GPU 数，所以必须四张卡都可见，并带 GPU 索引参数。11-25 之后启动的那个检索进程没有带这个参数，**不能用**，结果排序会不同。

先看现状：

```bash
$U1_PYTHON scripts/report_retrieval_deployment.py
```

`faiss_gpu_flag` 为 `true` 且 `visible_count` 为 4（或没有设置 `CUDA_VISIBLE_DEVICES`、机器正好四张卡），就不用重启。否则先确认没有别人在用，停掉旧进程，再按 AS1、AS2 时的原命令重启；原命令找不到时用：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 nohup $U1_PYTHON -m work2.launch_retriever \
  --local configs/local.u1_v03_3b_ppo.json --faiss-gpu > outputs/retriever_as3.log 2>&1 &
```

检索服务如果用的是另一个 Python 环境，换成那个环境的 Python。加载完成后每张卡常驻约 10 GiB。**不要改成单卡**：加载索引要约 32 GB 临时缓冲，单卡放不下。

## 3. A 部分

```bash
bash scripts/run_as3.sh check           # 自检，14 个智能体逐个报告；不加载模型
bash scripts/run_as3.sh smoke           # 4 个智能体，每个约 12 个状态
nohup bash scripts/run_as3.sh all > outputs/as3.log 2>&1 &
bash scripts/run_as3.sh status          # 随时看进度
```

- `check` 会先冻结每个智能体的状态计划（`as3_plan/`，正式运行沿用），再核对：源轨迹与主实验结果的哈希、各智能体状态数、前缀和插入文字能否逐 token 复现、抽 40 个查询与源轨迹比对、检索是否四分片、软件版本、显存。**全部通过才往下走**；不通过时会列出每一条原因，原样回报。
- `smoke` 最后应显示“冒烟全部通过。”，`all` 会检查这一点。
- `all` 每个智能体开跑前会再自检一次。32B 用 GPU 1、2、3，显存比例 0.85；其余用四张卡，0.75。
- **断了怎么办**：重新执行同一条 `all` 命令。已完成的智能体会跳过，没跑完的从断点接着跑。
- **只有一段时间能用卡**：在命令前加 `AS3_DEADLINE="2026-12-26 08:00"`。过了这个时间不再启动新的智能体，正在跑的那个会跑完。
- 单独跑一个：`bash scripts/run_as3.sh run v03_7b_ppo`。

14 个都完成后：

```bash
bash scripts/run_as3.sh summary         # 写 outputs/paper/as3/
```

**怎样算正常**：每个智能体合并时显示 `0 control mismatch(es)` 或很小的比例，`retrieval drift 0`；复现检查显示“通过”；`as3.md` 开头的门槛里 `decided` 为 `true`。

## 4. CPU 汇总（可以和第 3 步同时做）

```bash
$U1_PYTHON scripts/summarize_outcome_breakdown.py \
  --human-items  <盲标目录>/blind_items.jsonl \
  --human-labels <标注者1的标签文件> <标注者2的标签文件> \
  --human-key    <盲标目录>/blind_key.private.jsonl
```

- `<盲标目录>` 是 11 月 17 日那一轮的输出目录，里面有两人盲标用的 `blind_items.jsonl`；三个 `--human-*` 的路径以厂内实际位置为准。找不到标签文件就把三个参数都去掉，其余八项照常输出。
- 报“找不到字段”时，它会列出文件里现有的字段名。用 `--fields` 指定，例如 `--fields '{"answer": "实际字段名"}'`。
- 输出在 `outputs/paper/outcome_breakdown/`，只有计数、估计值、公开题号和 0/1 结果，没有题干和答案原文。
- 某一项失败不影响其他项，末尾会列出失败的部分，照实回传。要重跑时加 `--output` 换一个新目录。

请核对：

| 校验项 | 应得 |
| --- | --- |
| 析 2 第一行：D、S、W | 1,634、12,671、27,162 |
| 析 8：题数；全改 Yes 与自身判断的最终 EM | 1,323；约 0.2834 与 0.2661 |
| 析 8：全改 Yes 与自身判断之后的检索次数 | 约 0.860 与 1.080 |
| 析 9：边界状态数 | 238 |

析 8 有两列“自身判断”，请指出是哪一列对上，两列都照抄。对不上就写出两个值，不要改脚本去凑。

## 5. C 部分：裁判重新判分

不需要检索服务。默认用 GPU 1、2、3；检索已经停掉、四张卡都空时可以在命令前加 `JUDGE_GPUS=0,1,2,3`，`smoke` 和 `run` 要用同一个值。

```bash
bash scripts/run_judge.sh collect \
  --human-items  <盲标目录>/blind_items.jsonl \
  --human-labels <标注者1的标签文件> <标注者2的标签文件> \
  --human-key    <盲标目录>/blind_key.private.jsonl
bash scripts/run_judge.sh smoke         # 1,000 条，测速
bash scripts/run_judge.sh run
bash scripts/run_judge.sh summary       # 写 outputs/paper/judge/
```

- **人工标签在这一步是必需的**：没有它就无法验收，结果不能用。找不到就先不跑这一部分，回报即可。
- `collect` 打印的 `states` 应为 14,305；`human_directions` 里不应有 `unknown`，有就停下回报。
- `smoke` 会推算总卡时，超过 4 卡时会自己停下。
- 断了就重新执行同一条命令。

## 6. B 部分：采样

检索要求与 A 部分相同。

```bash
bash scripts/run_as3s.sh check
bash scripts/run_as3s.sh smoke
nohup bash scripts/run_as3s.sh all > outputs/as3s.log 2>&1 &
bash scripts/run_as3s.sh status
# 十个都完成后：
bash scripts/run_as3.sh summary outputs/paper/as3_ab
```

汇总会同时读 A、B 两部分和以前四个智能体的 `as2s`。

## 7. 停止条件

- 自检、冒烟或复现检查不通过：停下，回传原因全文。
- `RetrieverDriftError`：检索服务不是四分片那一套，回到第 2 节。
- `Cannot match ... token count`：停下，回报智能体和题号。新提示的等长只在模拟分词器上验证过，真实分词器由 `check` 核对。
- `agent not measurable`：该智能体剔除比例超过 2%。停下回报，不要删掉重跑。
- 显存不足：回传 `nvidia-smi` 和报错，不要改显存比例。

## 8. 回传

写成一个 docx，文件名带日期；表格和命令输出用等宽字体原样粘贴。数字照抄，不四舍五入。不写入密钥、账号、主机名、内网地址或个人绝对路径。

1. `git rev-parse HEAD`；每一步的开始和结束时间、实际用卡数。
2. A：`outputs/paper/as3/as3.md` 全文；`outcomes_a.csv` 作为文件附上，并写出它的 sha256。
3. CPU 汇总：`outputs/paper/outcome_breakdown/collected.md` 全文；`breakdown.json`、`policy_outcomes.csv`、`matched_outcomes.csv` 作为文件附上；第 4 节校验表的实际值。
4. C：`collect` 打印的内容；`outputs/paper/judge/judge.md` 全文。
5. B：`outputs/paper/as3_ab/as3.md` 全文；`outcomes_b.csv` 作为文件附上，并写出 sha256。
6. 检索服务的启动命令和 `outputs/retrieval_deployment_report.json`。
7. 没有跑的部分、报错和任何与本指导不符的操作。

`outputs/judge/`（含题干和答案）、盲标文件和标签不要回传。附件传不了时，先回传各个 `.md` 全文。
