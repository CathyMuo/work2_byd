# HumanEval 失败后修复与同题重抽的离线复算

**独立扩展入口**　[CUADebug 表核算和 RAG-Gym 同历史扩展](PUBLISHED_REPAIR_FACTORY_GUIDE.md)使用全新输出目录。无需重跑旧 A/B/C。真实生成前核对项目登记状态。

本项为 C1。厂内按[连续执行指南](SUPPLEMENT_FACTORY_GUIDE.md)运行，另见 [C2 同候选对照](KIM_REPAIR.md)。

来源是 Olausson 等的 [ICLR 2024 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/9ddc141bdbf9d1db510cefff56c586ad-Paper-Conference.pdf) 和作者提交 `fcda7a193a732d89fc1f610074c719682228fbc4` 的 [普通整理版](https://github.com/theoxo/self-repair/blob/fcda7a193a732d89fc1f610074c719682228fbc4/paper/data/humaneval/humaneval-data.tar.bz2)。按数据使用条件自备实际归档，28,384,964 字节，SHA-256 为 `3c06d3c11166d3f5e08341721004de6bb3201bfb0c8e53b2154c49609f669e68`。Git LFS 指针和调试版均不能替代。仓库不附带数据。

在仓库根目录运行，参数为本地文件路径。仅用 Python 标准库，无下载。先校验压缩字节，再在内存中流式解析 UTF-8 JSONL。遇未知或缺失成员、重复题键、分母不符、缺修复或无效测试结果即退出，不发布部分组。绝不执行候选程序或作者代码。

```bash
python3 -I -B work2/humaneval_repair.py /path/to/humaneval-data.tar.bz2
python3 -B -m unittest discover -s tests -p 'test_humaneval_repair.py'
```

## 计分

每个文件分别按题和初始尝试位置识别父节点，禁止跨文件按行配对。初答按作者的 `binary` 或 `fault == "passed"` 判通过，修复按 `binary`。每条初错 i 取修复列表第一条，R 为其成功标志。这是平行候选的记录顺序。题内 n 个初始程序中有 p 个通过，则无放回另抽一个 j≠i 的成功期望 Q=p/(n−1)。所有初错等权，r 和 q 分别是 R 和 Q 的均值，差为 r−q，相对减少为 q/r，r 为零时记 null。相对减少可超过 100%，表示重抽期望超过修复。方向不参与选择设置、任务或终点。

JSON 的 `enumerated_ordered_pairs` 为枚举所有 (i,j) 的联合次数，每个初错贡献 n−1 次。这些比较不独立，不能把次数当作实际重试次数。ChatGPT 有 40 和 50 两种池大小，直接按枚举次数平均会改变权重。`task_uniform_sensitivity_pct` 先均匀选题、均匀选初答，条件于失败，再均匀选一条修复或重抽其他初答。`extra_tokens_mean` 只算追加生成，修复含解释。保留全部五组，各 164 题，初错均可匹配，表中率为百分数、差为百分点。

| 文件设置 | 首条修复通过/初错 | r | q | 差 | 相对减少 |
|---|---:|---:|---:|---:|---:|
| chatgpt | 479/2087 | 22.95 | 26.36 | −3.41 | 114.86 |
| codellama+chatgpt | 846/4287 | 19.73 | 14.27 | +5.47 | 72.30 |
| codellama+gpt4 | 1651/4287 | 38.51 | 14.27 | +24.24 | 37.05 |
| codellama | 385/4287 | 8.98 | 14.27 | −5.29 | 158.88 |
| gpt4 | 623/1257 | 49.56 | 37.67 | +11.89 | 76.01 |

原作者[已比较独立采样](https://github.com/theoxo/self-repair/blob/fcda7a193a732d89fc1f610074c719682228fbc4/paper/analysis/sample-and-estimate.py)。这里重新表达条件修复和预算比较，不指控原文漏报对照。带加号的设置涉及不同模型，三个 Code Llama 设置共用初答池。同题重抽舍弃失败历史，且无等长安慰剂。GPT-4 仍有正增益，不能解释为严格双对照的因果效应。

另一个边界例是 [Reflexion 的 HotpotQA 记录](https://github.com/noahshinn/reflexion/tree/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs)。共同初错 62 题、首次重试两臂齐全 61 题，反思独赢 6、原生独赢 0、双对 0，扣原生重试没有减少。此例来自另一批记录，不由本入口计算。
