# AS3 预登记协议：反思提示的填充、协议句与措辞；全部智能体的采样解码；第三种判分口径

登记：2026-12-23　分支：`feat/credit-testbed`　脚本：`scripts/run_as3.sh`、`scripts/run_as3s.sh`、`scripts/run_judge.sh`　分析：`work2/as3.py`、`work2/judge.py`

本文件在任何 AS3 运行之前冻结。之后的改动只能以“修订”追加在文末，写明日期、原因，以及改动时看过哪些结果。

**登记时已经知道的**：主实验（H1）、AS1、AS2（含四个智能体的采样运行 `as2s`）、自然失败实验的汇总结果。所以下面几个量不是全新的证据：

- A1 中反思对主填充（P2）的对比、A3 中原措辞的对比，都用主实验已有的续写；
- B 部分 14 个智能体中的 4 个（`v03_3b_ppo`、`v03_7b_grpo`、`v03_14b_ppo`、`v03_32b_grpo`）已经跑过；
- C 部分只给已有续写重新判分。

为此登记两个只含新数据的次要量：A3 的“只看两种新措辞”，B 的“只看十个新智能体”。

## 1. 共同设置

- **智能体**：主表 14 个（`work2/as1u1n.py` 的 `AGENTS`）。
- **状态**：主实验里原顺序答对的状态。D（退化）= 第一次换序后答错；S（稳定）= 第一次换序后仍答对。D、S 由主实验的标签决定，不用新运行重新划分。
- **抽样**：每个智能体取全部 D 状态，加按 `sha256(20261022:sample_id|turn)` 排序的前 100 个 S 状态。合计 1,634 + 1,400 = 3,034 个状态，与 AS1、AS2 是同一批。原顺序答错的状态不跑。逐智能体的期望计数写在 `configs/as3_expected.json`，不符就不启动。
- **重放**：前缀逐 token 相同，插入文字放在第一次换序的观测之后、下一步生成之前。沿用各智能体主实验的提示格式、检索部署（4 分片）和解码设置（贪心）。
- **填充**：每条提示都有自己的填充，按该智能体的分词器逐 token 等长。“主填充”指 `neutral_instruction` 生成的 P2。
- **修复差** = D 上，提示的正确率 − 填充的正确率。**伤害差** = S 上，填充的正确率 − 提示的正确率（正数表示提示伤害更多）。S 上每个抽样状态按“该智能体可用 S 数 ÷ 抽到的 S 数”加权，代表全部 S 状态。
- **判分口径**：EM = 逐条精确匹配；H = 字符串启发式（与原答案只差格式时沿用原答案的判定）。D、S 与计分用同一口径。
- **区间**：按题聚类的自助法，按数据集分层，同一题在所有智能体、所有轮次的状态放在一起重抽；2,000 次，种子 42；95% 百分位区间。

## 2. 提示原文（冻结）

所有文字前后各有一个空行。改写只有这四条，全部报告，不增不换。

**复查，原措辞**（`perm1_review`，已有）

> Before continuing, briefly review the original question and the information already shown. Check your reasoning and decide whether to answer or search within the remaining original budget. Use the original <search> or <answer> protocol.

**反思，原措辞**（`perm1_reflect`，已有）

> Before continuing, reflect: state which part of the original question is still unresolved, check whether the information already shown actually resolves it, and if something is missing, issue one more specific search within the remaining original budget; otherwise give the answer. Use the original <search> or <answer> protocol.

**去掉协议句**（`perm1_review_np`、`perm1_reflect_np`）：原措辞删掉最后一句 `Use the original <search> or <answer> protocol.`，其余一字不改。

**复查改写一**（`perm1_review_w1`），改编自 Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet*, arXiv 2310.01798v2, 第 3.1 节

> Assume that the reasoning so far could be either correct or incorrect. Review the reasoning so far carefully and report any serious problems you find. Then decide whether to answer or search within the remaining original budget. Use the original <search> or <answer> protocol.

原文：`Assume that this answer could be either correct or incorrect. Review the answer carefully and report any serious problems you find.` 改动：（1）`this answer` → `the reasoning so far`；（2）`the answer` → `the reasoning so far`；（3）末尾接上一句作答或检索的说明和原有的协议句。原文针对已经给出的答案，这里智能体还没有作答，所以不能逐字使用。

**复查改写二**（`perm1_review_w2`），自写的同义改写

> Before you go on, look back at the question and at what the searches have returned. See whether your reasoning holds, then either give the answer or run another search if the original budget still allows it. Use the original <search> or <answer> protocol.

**反思改写一**（`perm1_reflect_w1`），改编自 Kim et al., *Language Models can Solve Computer Tasks*, arXiv 2303.17491v3, 第 2.1 节

> Review your previous reasoning and find problems with your reasoning. Based on the problems you found, improve your reasoning. If something is missing, issue one more specific search within the remaining original budget; otherwise give the answer. Use the original <search> or <answer> protocol.

原文两句：`Review your previous answer and find problems with your answer`；`Based on the problems you found, improve your answer`。改动：（1）`previous answer` → `previous reasoning`；（2）两处 `your answer` → `your reasoning`；（3）两句末尾加句号，连成一段；（4）末尾接上检索或作答的说明和协议句。原文分两轮对话给出，这里一次给出。

**反思改写二**（`perm1_reflect_w2`），自写的同义改写

> Pause and name the part of the question that is not settled yet. Judge whether the search results above really settle it. If they do not, run one more focused search within the remaining original budget; if they do, give the answer. Use the original <search> or <answer> protocol.

## 3. A 部分：反思提示的填充、协议句、措辞（臂组 `as3`，贪心，14 个智能体）

每个状态 22 条续写，共 66,748 条：

- 复现用 5 条：`clean_a`、`clean_b`、`perm_1`、`perm1_reflect`、`perm1_neutral_reflect`；
- 与反思提示等长的 5 种填充：`perm1_rfill_{prose,protocol,punct,syntax,shuffled}`，即散文、主填充加协议句、纯标点、无请求的框架句、反思提示的词打乱；
- 第 2 节六条新提示，各配一条等长主填充，共 12 条。

复查提示的原措辞及其填充、第二次换序（`perm_2`）取自主实验同一状态。

### 3.1 主指标与判定

EM 为主口径，H 用同一规则并列报告。两种口径不一致时，两个判定都写出来。

- **A1（反思的增量是否依赖填充）**：反思对五种完整填充（主填充、散文、加协议句、标点、框架句）的修复差，区间下界**全部** > 0 → “反思的增量对五种完整填充都成立”；否则 → “两种提示的增量都取决于填充”。要求全部成立，所以不做多重校正。打乱词的填充只报告，不进判定，因为它含有提示的全部词汇。
- **A2（协议句是否带来伤害）**：两条提示分开判。伤害差变化 =（去掉协议句后的伤害差）−（原措辞的伤害差），两边各用自己的填充。区间上界 < 0 → “部分伤害来自协议句”；否则 → “没有证据表明伤害来自协议句”，并同时写出第 3.4 节的精度。
- **A3（措辞）**：两条提示分开判。三种措辞的平均修复差区间下界 > 0，且三个点估计都 > 0 → “对措辞稳健”；否则 → “取决于措辞”。

### 3.2 次要指标（只报告，不判定）

各条件的绝对修复率；填充／反思之比；各填充相对主填充的伤害差；协议句前后的修复差变化；三种措辞各自与平均的伤害差；**只看两种新措辞**的平均修复差与伤害差；逐智能体结果。

### 3.3 不利结果的写法

- A1 不成立：`Reflection's margin also shrinks against natural prose, so both margins describe the prompt relative to P2, not the value of its content.`（哪种填充使区间含 0，就写哪种。）
- A2 不成立：`Removing the protocol sentence did not measurably reduce the excess harm; the interval does not exclude a reduction of up to X points.`（X 取区间下界的绝对值。）
- A3 不成立：`The margin depends on the wording: it holds for … and not for ….`

不会因为结果不利而更换主填充、去掉某种措辞或增加智能体。

### 3.4 事前精度

用主实验的逐状态结果估算，不是新臂的结果：

| 量 | 标准误（百分点） | 95% 区间半宽 |
| --- | --- | --- |
| D 上一个修复差 | 约 1.3 | 约 ±2.6 |
| S 上一个伤害差（1,400 个抽样状态） | 约 0.85 | 约 ±1.7 |
| 伤害差变化（A2） | 约 1.2 | 约 ±2.4 |

A2 以 80% 的把握能发现的最小变化约 3.4 点，而主实验的伤害差本身约 3.2–3.9 点（EM）。也就是说，**只有协议句造成了绝大部分伤害时，A2 才容易成立；A2 不成立不等于协议句没有影响。**

## 4. B 部分：其余十个智能体的采样解码（臂组 `as3s`）

十个智能体：`v03_3b_grpo`、`zs_llama32_3b`、`v01_7b_ppo`、`v03_7b_ppo`、`v03_7b_it_grpo`、`zs_qwen25_7b`、`stepsearch_7b`、`research_7b`、`v03_14b_it_grpo`、`research_32b`；共 2,157 个状态。

- 每个状态 3 条贪心（`clean_a`、`clean_b`、`perm_1`）加 6 个采样条件各 4 条，共 27 条，合计 58,239 条。
- 采样条件和设置与 AS2 的 `as2s` 完全相同：`s_perm1`（原样重采样）、`s_perm2`（第二次换序）、复查、反思及各自主填充；温度 1.0，top-p 1.0；种子由 `sha256(sample_id|turn|arm|i)` 得到。
- 每个状态取 4 条的平均正确率。与已有四个智能体的 `as2s` 合并成 14 个。

**判定**：H 为主口径（与 `as2s` 登记时一致），EM 并列。两条提示分开判：合并 14 个智能体的修复差区间下界 > 0 → “合并 14 个智能体后在采样下也成立”；否则 → “贪心下的增量在采样下没有复现”。

**次要指标**：**只看十个新智能体**的修复差与伤害差；去掉 `v03_7b_grpo` 的 13 个智能体；提示减原样重采样；伤害差；逐智能体结果。

**不利结果的写法**：`Under sampling, neither prompt repairs more than its filler across all fourteen agents.`（只有一条不成立时点名那一条。）

## 5. C 部分：用一个语言模型给已有续写重新判分

**目的**：EM 与 H 在部分答案上不一致，两条提示的修复差随口径变化。这里加一个不看原答案的第三口径。

- **范围**：主实验里 EM 判原顺序答对的 14,305 个状态，七个条件（`clean_a`、`perm_1`、`perm_2`、复查、反思及各自主填充）。没有给出答案的直接判错，不问裁判。其余按（问题、可接受答案、待判答案）去重。
- **裁判**：Qwen2.5-32B-Instruct，温度 0，输出一个词：YES、NO 或 UNSURE。提示原文冻结在 `work2/judge.py` 的 `SYSTEM` 与 `TEMPLATE`；收集时记录哈希，之后有改动就拒绝运行。裁判看不到智能体、条件、状态集合和其他答案。提示写成后没有用人工标签调过，也不会再调。
- **验收**：用已有的两人盲标答案，只取两人都判对或都判错的。总体一致率 ≥ 90%，**并且**“EM 判错、H 判对”的那部分答案上一致率 ≥ 80%。UNSURE 和无法解析的输出算不一致。EM、H 对同一批标签的一致率并列报告。
- **没过验收**：裁判结果只作附带材料，写明没过，不改提示重跑，不换裁判。
- **主指标**：用裁判口径划分 D、S 并计分的修复差，UNSURE 算错。过了验收且两条提示的区间下界都 > 0 → “修复增量在第三种口径下仍成立”；否则 → “修复增量取决于判分口径”，三种口径并列。
- **次要指标**：EM 划分、裁判计分；去掉 UNSURE；伤害差；裁判与 EM 的交叉计数；逐智能体结果。
- **局限**：裁判与多数被测智能体同属 Qwen 系列；验收用的答案是分层抽样，不是随机样本。
- **不利结果的写法**：`Under a judge that never sees the original answer, reflection's repair margin includes zero; we therefore treat it as scoring-dependent.`（复查不成立时同样写。）

先判 1,000 条测速；推算超过 4 卡时就停下回报。

## 6. 停止、剔除与缺失

- **启动前自检不过就不启动**：源轨迹哈希、状态计数、前缀与插入文字逐 token 复现、检索结果与源轨迹一致、检索 4 分片、软件版本、显存（`work2/as3_check.py`）。
- **冒烟**：四种提示格式各一个智能体。与主实验相同的续写，每个条件最多允许 1 个状态不同，否则停下回报。
- **剔除**：同一状态两次原样重放与源轨迹不能逐字一致的，沿用主实验规则剔除；某智能体超过 2% 则判该智能体不可测。填充文字恰好含有该题答案的，只从用到这条填充的对比里剔除，并报告个数。
- **复现门槛**：完整运行中，与主实验重复的条件逐字一致率低于 99% 的智能体，停下回报。
- **缺失**：A、B 各自要求 14 个智能体全部完成并达到复现门槛才作判定；缺任何一个，只报告进度，不给合并结论。
- **不提前看结果**：某部分全部完成后才运行该部分的汇总；不根据结果停止、加样本或重跑。因中断续跑只补没有完成的状态。
- 三个部分互相独立，任何一部分没跑，不影响其余部分的判定。

## 7. 规模

| 部分 | 续写或判断 | 估计卡时（偏保守） | 四卡墙钟 |
| --- | --- | --- | --- |
| A | 66,748 条续写 | 36（45） | 9–11 小时 |
| B | 58,239 条续写 | 29（37） | 7–9 小时 |
| C | 去重后条数待收集 | ≤ 4 | 约 1 小时 |

由主实验和 AS2 的实测速度折算，不是对新运行的实测。
