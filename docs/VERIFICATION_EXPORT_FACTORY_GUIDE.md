# 厂内任务：逐状态结果导出与 MR-Search 轮次长度

只读任务。**不需要 GPU，不重跑任何实验，不修改、不覆盖已有输出。** 两件事都只用 CPU 读已完成的运行记录。

## 一、步骤

```bash
git pull --ff-only origin feat/credit-testbed
python -m unittest discover -s tests -p "test_verification_exports.py" -v
python scripts/export_state_outcomes.py
python scripts/report_mrsearch_turn_lengths.py --tokenizer <本地 Qwen2.5 检查点目录>
```

- 请用当时做分析、装有 numpy 与 transformers 的 Python 环境，在保存实验输出的那份工作副本里运行。
- `--tokenizer` 给任一 Qwen2.5 检查点目录（含分词器文件即可，3B 与 7B 的分词器相同）；只做本地读取，不联网。
- 生成：`outputs/paper/state_outcomes/outcomes.csv` 与 `summary.md`，以及 `outputs/paper/mrsearch_turn_lengths/report.md`。

## 二、反馈

厂内 agent 写 `outputs/paper/state_outcomes/factory_feedback.md`，内容：

1. `summary.md` 与 `report.md` 全文；
2. 下面第三节的校验结果；
3. **`outcomes.csv` 本身**：约几 MB 的纯文本，请作为文件一并回传。若只能回传文字，就把它全文放在反馈文件末尾，并保留 `sha256`。

数字照抄脚本输出，不四舍五入、不倒推；对不上就写出两个值，不要改脚本去凑。不写入密钥、账号、主机名、内网地址或个人绝对路径。`outcomes.csv` 只含数据集名、题目 ID（公开数据集编号）、轮次和 0/1 结果，不含任何问题、答案或生成文本。

## 三、需要核对的校验值

| 编号 | 校验项（来自 `summary.md`） | 应得 |
| --- | --- | --- |
| V1-1 | `outcomes.csv` 行数 | 41,467 |
| V1-2 | `raw` 口径退化 / 稳定状态数 | 1,634 / 12,671 |
| V1-3 | `sem` 口径退化 / 稳定状态数 | 1,396 / 12,909 |
| V1-4 | `raw` 口径 review / reflect 修复率；各自填充 | 约 34.82% / 37.27%；31.82% / 33.60% |
| V1-5 | `raw` 口径 P1 修复率；`sem` 口径 P1 修复率 | 约 49.8%；约 51.3% |
| V2-1 | MR-Search 三个轮次的 token 数，及无内容轮次、再问轮次各自减反思轮次的差 | 照实回传；登记容差为 ±2 token |

V1-4、V1-5 是合并后按状态汇总的点估计，应与论文主表一致到小数点后两位。若 V2-1 的差超过 2，请在反馈里直接写明实际差值，不要调整任何文本。

## 四、内容说明

- V1：主面板 14 个智能体每个状态的结果，两种评分口径（`raw` = 逐臂精确匹配，`sem` = 预注册启发式），每种口径含 6 个臂（`perm_1`、`perm_2`、复查及其填充、反思及其填充）。用于在家服独立重算主表，同时可作为匿名发布数据的基础。
- V2：用已存入各运行 `run_manifest.json` 的 `user_turns` 重新计 token，不重新渲染、不重跑。
