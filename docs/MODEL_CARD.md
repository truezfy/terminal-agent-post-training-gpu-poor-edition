---
base_model: Qwen/Qwen3.5-0.8B
license: apache-2.0
language:
- en
tags:
- agent
- reinforcement-learning
- tool-use
- verl
---

# Terminal Agent Post-Training — GPU-Poor Edition

“GPU-Poor Edition” is for students and developers with limited GPU resources who want to build a hands-on LLM/agent post-training project. It uses a 0.8B student and a 9B teacher to explore trajectory cleaning, SFT, reinforcement learning, online distillation and consistent evaluation. The recorded verl experiments used two RTX A6000 GPUs with 48 GB each; single-GPU or lower-memory reproduction has not been validated for this release.

Code, experiment configurations, loss curves and evaluation tables: [truezfy/terminal-agent-post-training-gpu-poor-edition on GitHub](https://github.com/truezfy/terminal-agent-post-training-gpu-poor-edition).

Seven merged Qwen3.5-0.8B checkpoints from a two-A6000 terminal-agent post-training experiment. Subdirectories: `sft_verl_2gpu_v1`, `grpo_2gpu_v1`, `dr_grpo_2gpu_v1`, `dapo_2gpu_v1`, `opd_2gpu_v1`, `self_distill_2gpu_v1`, `opd_then_dapo_2gpu_v1`. Training used LoRA; these are merged full-model exports. The frozen 9B teacher is not included.

In the 48-task composite development split, with four sampled attempts per task, SFT had 139/192 successes (72.40%), and OPD followed by DAPO had 183/192 (95.31%). Observed pass@4 was respectively 46/48 and 48/48. This is not a held-out independent test: development categories informed data sampling, 37 training/development instructions overlap in text, runs use different compute budgets, and each method has only one training run. The development set is small and generated from templates. Results are not evidence of general terminal-agent safety or real-world reliability.

Load with a Transformers release supporting Qwen3.5 and the appropriate subfolder:

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
repo = 'truezfy/terminal-agent-post-training-gpu-poor-edition'
subfolder = 'opd_then_dapo_2gpu_v1'
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=subfolder)
model = AutoModelForImageTextToText.from_pretrained(repo, subfolder=subfolder, dtype='auto')
```

These models produce shell commands: evaluate them only in an appropriately isolated environment. The original base model's license and terms apply. The associated research code and benchmark harness are separately licensed or subject to their own upstream terms.
