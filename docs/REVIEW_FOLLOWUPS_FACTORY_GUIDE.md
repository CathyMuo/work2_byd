# 厂内任务：换序基线、两层退化状态与 MR-Search 配对区间汇总

只读任务。**不需要 GPU，不重跑任何实验，不修改、不覆盖已有输出。** 只用 CPU 从已经完成的 H1、五顺序、MR-Search 记录做汇总。

## 一、步骤

```bash
git pull --ff-only origin feat/credit-testbed
python -m unittest discover -s tests -p "test_summarize_review_followups.py" -v
python scripts/summarize_review_followups.py
```

请用当时做分析、装有 numpy 的 Python 环境，在保存着实验输出的那份工作副本里运行。脚本读取 `outputs/u1/<智能体>/pcr`、`as2l` 和 `outputs/u2/mr*_v03_*`，生成 `outputs/paper/review_followups/collected.md`（2000 次题聚类自助，种子 42，约一两分钟）。

## 二、反馈文件

由厂内 agent 写 `outputs/paper/review_followups/factory_feedback.md`：`collected.md` 全文原样放入，后面附下面的校验结果。数字照抄，不四舍五入、不倒推；对不上或抽取失败就照实写出两个值和报错，不要改脚本去凑。不写入密钥、账号、主机名、内网地址或个人绝对路径。

## 三、需要核对的校验值

“应得”来自已有回传，用来确认脚本读对了数据；区间与旧报告在小数位上略有差别属正常。

| 编号 | 校验项 | 应得 |
| --- | --- | --- |
| E1-1 | `sem` 口径、有五顺序记录的智能体（4 个）的退化状态数 | 416 |
| E1-2 | `sem` 口径四次换序都失败的比例 | 约 15.6% |
| E1-3 | `sem` 口径 P1（`perm_2`）修复率 | 约 53.6% |
| E1-4 | `sem` 口径另四种顺序（perm_2–perm_5）均值 | 约 50.9% |
| E2-1 | `raw` 口径退化状态数；其中边界（EM 退化而 H 稳定）层 | 1,634；238 |
| E2-2 | review、reflect 在两层“净增例数”之和（都修复/仅提示/仅填充/都未修复四格对应的“仅提示 − 仅填充”） | 49；60 |
| E3-1 | MR-Search 采样版（`mr_v03_7b_ppo`、`mr_v03_3b_ppo`）题数；首答错误子集 `reflect_minus_reask` | 1,325；约 +1.4 [0.6, 2.1]、+0.7 [−0.1, 1.3] |
| E3-2 | 门槛 `passes`；首回合格式失败率 `ep1_format_fail` 与反思后第二回合作答率 `ep2_answered_rate.reflect` | 请照实回传（门槛为至多 10% 与至少 80%） |

## 四、内容说明

- E1：同一批退化状态上给出三种“换序基线”——论文用的 P1（单取第二种顺序）、另四种顺序的均值、允许重复抽到原失败顺序的均值（perm_1 在退化状态上恒为 0），以及提示相对这些基线的配对差；并单列四次换序都失败的状态上提示与填充各自的修复率。
- E2：逐臂 EM 口径下，把退化状态分成“H 仍退化”和“边界”两层，给出提示相对填充的四格、净增例数、两层之差的区间，边界层按智能体与答案类型的分布，以及逐智能体的 EM 内容效应。
- E3：MR-Search 各运行的保真度门槛，以及全题、首答正确、首答错误三个子集上反思相对再问一次、无内容轮次和重新作答的配对差与区间。
