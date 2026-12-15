# 厂内任务：稳定状态分层与逐例四格汇总

只读任务。**不需要 GPU，不重跑任何实验，不修改、不覆盖已有输出。** 只用 CPU 从已经完成的 H1、AS2、ReSeek 记录做汇总。

## 一、步骤

```bash
git pull --ff-only origin feat/credit-testbed
python -m unittest discover -s tests -p "test_summarize_strata_fourway.py" -v
python scripts/summarize_strata_fourway.py
```

请用当时做分析的那个 Python 环境（需要 numpy），在保存着实验输出的那份工作副本里运行。脚本读取 `outputs/u1/<智能体>/pcr`、`as2`、`as2_plan` 和 `outputs/u2/reseek*`，生成 `outputs/paper/strata_fourway/collected.md`。

## 二、反馈文件

由厂内 agent 写 `outputs/paper/strata_fourway/factory_feedback.md`：`collected.md` 全文原样放入，后面附下面的核对结果。数字照抄，不四舍五入、不倒推；对不上或抽取失败就照实写出两个值和报错，不要改脚本去凑。不写入密钥、账号、主机名、内网地址或个人绝对路径。

## 三、需要核对的校验值

| 编号 | 校验项 | 应得 |
| --- | --- | --- |
| C1-1 | 启发式口径稳定状态样本数 | 1,638（双稳定 1,400 + 转入 238；双稳定每个智能体 100） |
| C1-2 | 加权后总数 | 12,909 |
| C1-3 | “现用混合样本”下：review 相对 P2 的额外损害 | 0.0464 |
| C1-4 | “现用混合样本”下：额外损害内部减之后 | −0.029 |
| C2-1 | `sem` 口径退化状态数；review、reflect 修复中也被其填充修复的比例 | 1,396；0.570、0.565 |
| C2-2 | `raw` 口径退化状态数 | 1,634 |

C1-3、C1-4 是点估计的校验，区间与原报告略有差别属正常（自助法实现不同）。

## 四、内容说明

- C1：这批稳定状态由两层组成，一层按哈希抽样（两种评分口径下都稳定，每个智能体固定取数），一层全部纳入（仅启发式口径下稳定）。脚本给出分层结果，并按各层总数重加权到全部稳定状态。
- C2：`raw` 口径下提示与其填充逐例的“都修复 / 仅提示 / 仅填充 / 都未修复”四格。
- C3：ReSeek 各分支在给定判断之后是否又发起检索。
