# Terminal Agent Post-Training — GPU-Poor Edition

面向 GPU 资源有限、希望亲手构建 LLM / Agent 项目的同学，基于 TermBench 终端文件操作任务，走通教师轨迹生成与清洗、SFT 冷启动、强化学习、在线蒸馏及统一评测流程。

**为什么叫 GPU-Poor Edition？** 算力预算有限，也可以用小模型完成一套可检查、可比较的 Agent 后训练实验。本项目使用 0.8B 学生和 9B 教师，已记录的 verl 实验运行在双 RTX A6000（每卡 48GB）上；这就是本版本实际验证过的硬件条件，更低显存或单卡配置仍需另行适配验证。项目定位为个人学习与研究实践。

**Task:** 多轮调用 Bash 完成文件查找、文本处理和复合操作，使用任务 checker 检查最终文件状态。  
**Stack:** Qwen3.5-0.8B / 9B · PyTorch · verl · FSDP2 · vLLM · LoRA · bubblewrap · Linux。  
**Benchmark:** [TermBench / maruthisai25/rlhf](https://github.com/maruthisai25/rlhf)，不是 Terminal-Bench。

## 模型权重

权重托管于 Hugging Face：**[truezfy/terminal-agent-post-training-gpu-poor-edition](https://huggingface.co/truezfy/terminal-agent-post-training-gpu-poor-edition)**。GitHub 保存实验代码、配置、指标与图表，不保存模型文件。仓库按方法提供 7 个子目录：`sft_verl_2gpu_v1`、`grpo_2gpu_v1`、`dr_grpo_2gpu_v1`、`dapo_2gpu_v1`、`opd_2gpu_v1`、`self_distill_2gpu_v1`、`opd_then_dapo_2gpu_v1`。这些是 LoRA 合并后的完整学生权重，不包含 9B 教师。7 组权重已全部上传，并与源文件逐一核对大小和 SHA-256；文件校验值见 [model_manifest.json](results/model_manifest.json)。

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer

repo = "truezfy/terminal-agent-post-training-gpu-poor-edition"
method = "opd_then_dapo_2gpu_v1"
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=method)
model = AutoModelForImageTextToText.from_pretrained(
    repo, subfolder=method, dtype="auto"
)
```

模型说明及适用范围见 [Model Card](docs/MODEL_CARD.md)。完整训练仍需下文列出的外部任务环境、轨迹和模板。

## verl 双 A6000 实验结果

80 道单操作开发题、48 道复合开发题；每题采样 4 次。平均单次成功率为成功次数除以总尝试次数，pass@4 是四次中至少成功一次的题目比例。均为采样指标，不是贪心解码成绩。

| 方法 | 单操作平均单次 | 单操作 pass@4 | 复合平均单次 | 复合 pass@4 |
|---|---:|---:|---:|---:|
| 0.8B Base | 45.63% | 78.75% | 26.04% | 56.25% |
| 9B 教师 | 100.00% | 100.00% | 97.40% | 100.00% |
| SFT | 97.50% | 100.00% | 72.40% | 95.83% |
| SFT → GRPO | 96.88% | 100.00% | 80.21% | 97.92% |
| SFT → Dr.GRPO | 96.88% | 100.00% | 77.60% | 97.92% |
| SFT → DAPO 适配 | 99.38% | 100.00% | 86.98% | 95.83% |
| SFT → OPD | 98.75% | 100.00% | 86.98% | 100.00% |
| SFT → 特权信息自蒸馏 | 96.56% | 100.00% | 77.60% | 100.00% |
| SFT → OPD → DAPO | 99.06% | 100.00% | **95.31%** | **100.00%** |

![verl evaluation](figures/verl_results.png)

复合题中，SFT 为 139/192 次成功，OPD→DAPO 为 183/192 次，后者 48 题各至少成功一次。这是探索性开发集结果：开发集曾用于训练数据配比，审计发现 37 条训练/开发 instruction 文本相同（环境文件不同）；只有单次训练，方法预算不同。结果不代表独立盲测泛化，不能据此归因某个算法组件。

## 数据与方法

- **数据：** 432 道训练题（320 单操作、112 复合）；9B 教师生成 674 条候选轨迹，经执行检查、完整性过滤及任务内精确去重保留 654 条，覆盖 431 题。基于开发错误类别加权后有放回抽样 654 条 SFT 记录，覆盖 341 题。
- **冷启动：** Qwen3.5-0.8B、LoRA rank 16 / alpha 32。verl SFT 全局 batch 8，实际消费 648 条、81 步，学习率 1e-4；仅对模型动作计算损失。
- **强化学习：** GRPO、Dr.GRPO 和 DAPO 任务适配分别从相同 SFT 起点训练 50 步，每步 8 条有效轨迹。DAPO 使用原始 checker 正误做动态组过滤和补采，额外使用非对称裁剪、token 聚合及软超长惩罚。候选轨迹成本不相等。
- **蒸馏：** OPD 使用在线学生轨迹和冻结 9B 教师完整词表 reverse KL；自蒸馏使用冻结的 SFT 0.8B 教师，教师额外看到训练题 checker。这是带特权信息的对照，不能视为与 OPD 只改变了教师大小。
- **verl 工程：** 双 A6000，FSDP2 actor 与两份 TP=1 vLLM rollout；工具观察不计入模型动作损失。评测通过原 HF harness 完成，温度 0.7、top-p 0.9、top-k 20，4 个种子，每轮最多 384 新 token、最多 6 次工具调用。

![training loss](figures/training_loss.png)

各方法的 loss 定义、尺度及采样分布不同，不能按曲线高低比较性能。图表、表格和训练指标均由 `results/verl/` 的已记录文件生成：

```bash
python -m pip install matplotlib
python scripts/build_results.py
```

详细实验配置见 [VERL_CAMPAIGN.md](docs/VERL_CAMPAIGN.md)。

## 代码与复现范围

服务器绝对路径已改为环境变量，入口通过 shell 语法检查和原训练环境中的 Hydra 配置加载检查。配置、训练、权重导出和发布步骤见 [REPRODUCE.md](docs/REPRODUCE.md)。`code/` 依赖独立获取的 TermBench 环境和任务、模型权重、教师轨迹及 assistant-mask 聊天模板；这些外部输入尚未随包分发，因此还不是完整的一键复现发布。

Docker 镜像已通过 [GitHub Actions 构建和依赖导入检查](https://github.com/truezfy/terminal-agent-post-training-gpu-poor-edition/actions/runs/47676845390) 并发布到 GHCR，已验证可匿名访问。使用固定 digest 拉取：

```bash
docker pull ghcr.io/truezfy/termbench-verl-a6000@sha256:12aca5222e53ca11921e75112664c02a96a8c92c5c8f9203c20e3ca6774d7f1b
```

镜像没有内置模型或上游任务数据，需要按 [复现说明](docs/REPRODUCE.md) 挂载。镜像尚未完成双 GPU 训练验证；实际记录的双 A6000 实验使用原生 Python 环境。

`code/termbench_verl/dapo_trainer.py` 包含基于 Apache-2.0 的 [verl-recipe DAPO](https://github.com/verl-project/verl-recipe/tree/6ecbb61a846f5acb7d21ae37fcfe44b9a0ff9b62/dapo) 修改，保留文件版权头与 [Apache 许可](code/APACHE-2.0-verl-recipe.txt)。上游 TermBench 的公开仓库未发现明确许可；本包不附带其源代码或任务数据，且本地适配代码引用其接口。公开发布适配代码前，请核实其授权和派生代码的发布权限；仓库当前未附整体许可证。

## 限制与来源

- 本项目中未确认模型实际发生 reward hacking；发现重命名 checker 仅核对文件存在状态等潜在漏洞，不能等同于已观察到作弊。
- 结果均来自可执行 checker；指标高不能证明真实生产环境的安全性或泛化性能。
- 参考：[TermBench](https://github.com/maruthisai25/rlhf)、[verl](https://github.com/volcengine/verl)、[DAPO](https://github.com/BytedTsinghua-SIA/DAPO)、[Dr.GRPO](https://github.com/sail-sg/understand-r1-zero)。
