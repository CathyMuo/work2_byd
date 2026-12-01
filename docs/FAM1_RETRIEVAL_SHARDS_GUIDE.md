# FAM1 检索分片数核对指南（厂内，只读，约 5 分钟）

目的：论文附录需要写明各智能体的源轨迹与重放所用的检索部署（FAISS 索引分成几个 GPU 分片）。现有记录只写了「四卡部署」，没有留下可核对的分片数，所以需要厂内给出出处。**本步骤只读，不启动、不停止、不改动任何服务，不跑模型。**

## 背景（为什么分片数重要）

上游检索器带 `--faiss_gpu` 启动时，会把索引按分片方式切到「启动时对该进程可见的全部 GPU」上（`index_cpu_to_all_gpus`，`shard=True`）。所以：**分片数 = 检索器启动时可见的 GPU 数**。分片数不同会改变并列得分的排序，因此论文要求每个智能体的源轨迹与全部重放使用同一种部署。

## 步骤

1. 拉取最新代码（只拉取，不要在跑实验期间提交）：

```bash
git pull
```

2. 运行单元测试（无 GPU）：

```bash
python -m unittest discover -s tests -p "test_retrieval_deployment.py" -v
```

3. 若检索服务当前**仍在运行**，在厂内机器上执行：

```bash
python scripts/report_retrieval_deployment.py
```

结果同时写入 `outputs/retrieval_deployment_report.json`（体积很小，直接回传这个文件的内容即可）。其中：
- `cuda_visible_devices` / `visible_count`：检索进程启动时可见的 GPU，后者即分片数；
- `faiss_gpu_flag`：是否带了 `--faiss_gpu`（为 `false` 表示索引在 CPU 上，没有 GPU 分片）；
- `gpus_holding_memory`：该进程当前实际占用显存的 GPU 编号（用于交叉验证）。

4. 无论服务是否仍在运行，请另外**用文字回答**下面 4 个问题（请依据启动命令、启动脚本或启动日志，不要凭记忆）：

   1. 主表 14 个智能体的源轨迹与重放，检索器是用几张 GPU 启动的（`CUDA_VISIBLE_DEVICES` 取值）？
   2. FAM1 的 9 个智能体（4 个 Llama-3.2-3B、4 个 Qwen2.5-3B、R1-Searcher Llama-3.1-8B）与题集 E，检索部署与第 1 项是否完全相同？中途有没有重启或换过 GPU 数？
   3. 提示式 Qwen2.5-32B 的源轨迹与重放用了几张 GPU 的检索部署（论文目前写作 2 个分片；请确认）？
   4. 上述每一项的依据是什么（启动命令原文、日志文件名与行、还是只是记忆）？

## 回传

- 回传 `outputs/retrieval_deployment_report.json` 的内容和上面 4 个问题的回答。
- 找不到依据的项直接写「无依据」，**不要估计或补写**。
- 若检索服务已关闭，报告里 `retriever_processes_found` 为 0 属正常，此时只回答第 4 步的问题。
