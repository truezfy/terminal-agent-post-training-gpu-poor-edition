# Terminal Agent Post-Training — GPU-Poor Edition

给显卡不多、想自己做一遍 Agent 后训练的同学参考。用两张 A6000，训练一个 0.8B 模型在终端里完成文件查找、文本处理和多步操作，再比较几种强化学习与蒸馏方法。

任务来自 [TermBench](https://github.com/maruthisai25/rlhf)（不是 Terminal-Bench）。学生是 Qwen3.5-0.8B，教师是 9B；训练用 **verl + FSDP2 + LoRA**，训练中的轨迹采样用 **vLLM**，最终评测用同一套 HF harness 和任务 checker。

## 做了什么

- 让 9B 在训练题上生成轨迹，经过执行检查、完整性过滤和去重，674 条候选保留 654 条，再按错误类别调整采样比例。
- 先做一轮 SFT，再从同一个起点分别跑 GRPO、Dr.GRPO、DAPO、OPD 和自蒸馏，最后试了 OPD → DAPO。SFT 81 步，后续每个阶段 50 步。
- 记录 loss、采样开销和失败案例。DAPO 加了动态补采；OPD 用冻结 9B 教师的完整词表 reverse KL；自蒸馏的教师是冻结的 SFT 模型，额外看到训练题 checker。

## 结果

80 道单操作题、48 道复合题，每题采样 4 次。“平均成功率”按全部尝试计算；pass@4 表示四次中至少成功一次的题目比例。

| 方法 | 单操作平均成功率 | 单操作 pass@4 | 复合平均成功率 | 复合 pass@4 |
|---|---:|---:|---:|---:|
| 0.8B Base | 45.63% | 78.75% | 26.04% | 56.25% |
| 9B 教师 | 100.00% | 100.00% | 97.40% | 100.00% |
| SFT | 97.50% | 100.00% | 72.40% | 95.83% |
| SFT → GRPO | 96.88% | 100.00% | 80.21% | 97.92% |
| SFT → Dr.GRPO | 96.88% | 100.00% | 77.60% | 97.92% |
| SFT → DAPO（任务适配） | 99.38% | 100.00% | 86.98% | 95.83% |
| SFT → OPD | 98.75% | 100.00% | 86.98% | 100.00% |
| SFT → 自蒸馏（特权信息） | 96.56% | 100.00% | 77.60% | 100.00% |
| SFT → OPD → DAPO | 99.06% | 100.00% | **95.31%** | **100.00%** |

![实验结果](figures/verl_results.png)

这些是开发集上的单次实验：开发错误用于调整训练采样，训练和开发有 37 条指令文本重叠（环境文件不同），各方法采样预算也不完全相同。适合用来学习流程，不能当成独立盲测或严格的算法排名。

## 权重和代码

- **[Hugging Face 权重](https://huggingface.co/truezfy/terminal-agent-post-training-gpu-poor-edition)**：7 组最终学生模型，均已合并 LoRA，不含 Base、9B 教师和中间 checkpoint。[加载示例](docs/MODEL_CARD.md) · [SHA-256](results/model_manifest.json)
- **[实验配置](docs/VERL_CAMPAIGN.md)**：超参数、各方法实现和训练记录。[原始指标](results/verl/) · [loss 曲线](figures/training_loss.png)
- **[运行说明与 Docker](docs/REPRODUCE.md)**：环境配置、训练、导出和评测入口。镜像已通过构建与依赖导入检查，尚未验证 GPU 训练；任务环境、轨迹和 mask 模板需单独准备，目前不是一键复现包。

更低显存或单卡配置尚未验证。数据许可和 checker 的已知限制见[补充说明](docs/REPRODUCE.md#来源与限制)。
