# AS3 厂内补充回传指南

**不需要 GPU。** 请在上次运行 AS3 的厂内仓库根目录操作。只核对版本、校验并回传已有文件。仅在附件传不了时，才用 CPU 从已有结果计算第 3 节的三组数。不要启动检索、加载模型、重新采样、重判或重跑汇总。不要修改仓库、覆盖产物或推送。

## 1. 核对上次运行的版本

上次回传记录的运行提交为 `0fdb00506aac0ecda472a6856534ca96fd044b6b`，AS3 基准提交为 `9314f6fcb47efe82286db9ab86f0dbf9fb9b6484`。即使取到本指南后 HEAD 已变，也请保持下面的两个提交号不变。在交互式 Bash 中逐行执行，原样贴回三条命令及输出，空输出也请注明。

```bash
git log --oneline -5
git merge-base --is-ancestor 9314f6f 0fdb00506aac; echo $?
git diff --stat 9314f6f 0fdb00506aac -- work2 scripts configs research tests
```

第二条预期打印 `0`，表示基准提交是运行提交的祖先。第三条预期无输出，表示所列目录在两个提交间没有差异。请说明当时 HEAD 不同的原因和是否有未提交的本地改动，无法确认就写明。若第二条非零或命令报错，保留返回码和报错，不要改用当前 HEAD、补拉代码或重新合并。

**第三条列出差异时，请在相同范围内回传完整 diff**，保留文件名和全部改动行，不能只给统计或节选。过长可分段并标号。若涉及保密内容，暂停发送该部分并说明受限范围。

```bash
git --no-pager diff --no-ext-diff --no-textconv --binary 9314f6f 0fdb00506aac -- work2 scripts configs research tests
```

## 2. 回传八份原文件和校验结果

以下路径均相对仓库根目录。保留目录层级，尤其要分开两份同名的 `as3.json`。请直接附原文件，不要用表格软件另存或转换换行符。只传清单中的文件，勿打包整个输出目录。

| 来源 | 相对路径 | 内容 |
| --- | --- | --- |
| A 首次汇总 | `outputs/paper/as3/outcomes_a.csv` | 贪心逐状态结果 |
| A 首次汇总 | `outputs/paper/as3/as3.json` | A 汇总时的原始精度报告 |
| A+B 合并汇总 | `outputs/paper/as3_ab/outcomes_b.csv` | 14 个智能体的采样逐状态结果 |
| A+B 合并汇总 | `outputs/paper/as3_ab/as3.json` | 合并后的原始精度报告 |
| C 裁判汇总 | `outputs/paper/judge/judge.json` | 验收、计分与逐智能体统计 |
| CPU 再分析 | `outputs/paper/outcome_breakdown/breakdown.json` | 含逐智能体输出类型计数 |
| CPU 再分析 | `outputs/paper/outcome_breakdown/policy_outcomes.csv` | 逐题结果 |
| CPU 再分析 | `outputs/paper/outcome_breakdown/matched_outcomes.csv` | 配对逐题结果 |

原指南 `docs/AS3_FACTORY_GUIDE.md` 第 3、6 节的两次汇总都通过 `scripts/run_as3.sh` 调用 `work2/as3.py`，在各自的输出目录把 `as3.json` 写在 `as3.md` 旁边。首次使用默认目录，第二次指定 `outputs/paper/as3_ab`。两次都可能写出同名 CSV，请按上表取 A 的首次版本和 B 的合并版本。裁判和再分析路径分别见 `scripts/run_judge.sh`、`work2/judge.py` 和 `scripts/summarize_outcome_breakdown.py`。

先打印八份文件的 SHA-256，连同相对路径原样回传，便于接收后逐份复核。

```bash
sha256sum \
  outputs/paper/as3/outcomes_a.csv \
  outputs/paper/as3/as3.json \
  outputs/paper/as3_ab/outcomes_b.csv \
  outputs/paper/as3_ab/as3.json \
  outputs/paper/judge/judge.json \
  outputs/paper/outcome_breakdown/breakdown.json \
  outputs/paper/outcome_breakdown/policy_outcomes.csv \
  outputs/paper/outcome_breakdown/matched_outcomes.csv
```

再用上次回传第 9 节的四个 SHA-256 核对 CSV，贴回全部校验结果。四份 JSON 在该节没有历史哈希，保留本次实测值即可。

```bash
sha256sum -c - <<'SHA256'
9d9ec79c988c416914c9fb190ad3079ef695f1a00766bd04032efe4a821ba856  outputs/paper/as3/outcomes_a.csv
b36acb7301d8effeb5f2e4bcee0fe27b9563945c659c66b0711e1884644bc070  outputs/paper/as3_ab/outcomes_b.csv
f84a2b612d74ecbaf691740cde1a877dab393b3b059709ee84fd2d44409a106c  outputs/paper/outcome_breakdown/policy_outcomes.csv
8f9d6677154575b615cfd9f88aba281f804ba0bf2ba02603d4fc9836befea8da  outputs/paper/outcome_breakdown/matched_outcomes.csv
SHA256
```

缺文件、目录不同或哈希不符时，逐项报出预期路径、查到的实际相对路径、实测哈希或报错。无法定位就写“未找到”。不要用其他批次或同名文件顶替，不要重新生成。其余可核实的文件照常回传。

## 3. 附件传不了时，补贴三组数字

仍请回传版本核对和哈希结果。以下只用已有逐状态结果，标为补充分析。每项分别列 EM（`raw`）和 H（`sem`），按对应的主实验 `set_raw`、`set_sem` 区分稳定状态 S 和退化状态 D。逐行给出条件、口径、有效状态数、题数、点估计和 95% 区间上下界，单位用百分点，保留计算精度。

1. **反思对六种填充的未加权伤害差。** 在 A 的 14 个智能体上，每个 S 状态权重设为 1，分别算填充正确率减反思正确率。六行依次为主填充 `p2`、自然叙述 `prose`、加协议句 `protocol`、标点 `punct`、框架句 `syntax`、打乱词 `shuffled`。不要直接抄原汇总的加权值。
2. **去掉两个小型 GRPO 检查点后，去协议句的伤害差变化。** 从 A 中同时去掉 `v03_3b_grpo` 和 `v03_7b_grpo`，保留其余 12 个智能体。沿用 A 的 S 状态权重，复查、反思分别算“去掉协议句后的伤害差 − 原措辞的伤害差”。两边各用自己的等长填充，伤害差均为填充正确率减提示正确率。
3. **14 个智能体的贪心修复差减采样修复差。** 用 A 和合并版 B，按 `(agent, dataset, sample_id, turn)` 一一配对同口径 D 状态。复查、反思分别算“贪心（原提示 − 对应主填充）− 采样（原提示 − 对应主填充）”。采样每个条件取四次正确率，即正确次数除以 4。报告未配对数和重复键，有歧义的配对不要强行纳入。

按 `work2/as3.py` 的条件映射和剔除规则计算。CSV 第一行给出臂顺序，结果串按字符读取，保留前导零。所需臂缺失（`x`）或标入 `leaks` 时只从涉及该臂的对比剔除，报告剔除数。区间沿用按数据集分层、按题聚类的自助法，种子 42，重抽 2,000 次，同一题的所有智能体和轮次一起抽。每次在同一批样本上计算完整差值，取 2.5% 和 97.5% 分位数。不要相减两组区间端点。缺少必要数据时写明无法计算的项和原因。

## 4. 发送前检查

请把输出和异常说明放进带日期的补充回传文档。不要发送 `outputs/judge/` 下的任何文件、题干、答案、生成文本、盲标材料、标签、本地配置、密钥、账号、主机名、内网地址或个人绝对路径。裁判部分只取表中 `outputs/paper/judge/judge.json`。
