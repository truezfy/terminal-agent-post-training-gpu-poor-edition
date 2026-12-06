# 双 A6000 verl 实验记录（2026-12-06）

训练与九组四次采样评测已完成。学生为 Qwen3.5-0.8B，在线蒸馏教师为 Qwen3.5-9B；使用两张 RTX A6000、BF16、LoRA rank 16、alpha 32。依赖版本：verl 0.9.1、vLLM 0.25.1、PyTorch 2.11.0+cu130、Transformers 5.10.4、PEFT 0.22.0、Ray 2.60.1。

## 训练配置

- **SFT**：verl SFTTrainer、FSDP2、自定义多轮 assistant mask；654 条固定抽样记录，global batch 8，尾批丢弃后实际消费 648 条，81 步、1 epoch；学习率 1e-4、cosine、warmup 10、LoRA dropout 0。
- **RL**：FSDP2 actor，双 vLLM TP=1 rollout；GRPO、Dr.GRPO、DAPO 从同一 SFT checkpoint 开始，均训练 50 步；每步两题、每题四条轨迹，学习率 2e-5、warmup 5。
- **Dr.GRPO**：关闭组内标准差归一化，使用固定分母 1024。
- **DAPO 适配**：token-mean、clip higher 0.28；按原始 checker 成功率过滤全对/全错组，最多补采 40 个候选 batch；模型输出 token 在 768 之后逐渐增加惩罚，到 1024 达 -1。控制循环基于 verl-recipe commit `6ecbb61a846f5acb7d21ae37fcfe44b9a0ff9b62` 适配。
- **OPD**：学生在线 rollout，冻结 9B 教师计算完整词表 reverse KL；每步 8 题、每题 1 条，50 步。每个 actor rank 各有一份教师，学生使用 FSDP2。工具观察作为上下文，不计入动作损失；教师和学生词表必须一致。
- **特权自蒸馏**：冻结 SFT 0.8B 教师，只有教师额外看到训练题 checker。教师能力和上下文均与 9B OPD 不同。
- **OPD→DAPO**：从本次 OPD 最终 checkpoint 继续进行 50 步 DAPO 适配，另计 OPD 训练成本。

多轮 response 的 1024 token 上限包含工具观察；每题最多 6 次工具调用。各方法每步有效轨迹数相同不代表候选生成成本相同，不能据此认定等算力。

## 评测协议

使用原 HF TermBench harness 和任务 checker；80 道单操作、48 道复合开发题。每个模型每题 4 次采样，seed=0/1/2/3，temperature=0.7、top-p=0.9、top-k=20、repetition penalty=1.05、每轮最多 384 新 token、最多 6 次工具调用、thinking 关闭。

汇报首轮采样通过率、四次平均单次成功率、经验 pass@4、四次成功数分布及四次全错题号；首轮是采样，不是贪心结果。开发集曾用于训练类别配比，已知存在训练/开发 instruction 文本重叠；不可视为独立盲测。每种方法只有一次训练。

评测汇总及逐步训练指标见 `results/verl/`；表格和图可以通过 `scripts/build_results.py` 从记录重建。运行路径现通过环境变量传入，实际执行仍依赖外部任务、模型、轨迹数据及模板。详见 REPRODUCE.md。
