# Portable configuration and publication

The server-specific paths have been removed. This package still needs external inputs: a TermBench checkout/harness, task files, teacher trajectories with tools/messages, the assistant-mask chat template, and model weights. These are intentionally not copied into the image. Exact original-data reproduction is not available until those inputs and their redistribution permissions are resolved.

## Configuration

```bash
export CUDA_VISIBLE_DEVICES=0,1  # select GPUs allocated to you
export TERMBENCH_ROOT=/path/to/termbench-checkout
export TERMBENCH_TASK_ROOT="$TERMBENCH_ROOT/tasks"
export TERMBENCH_BASE_MODEL=/path/to/Qwen3.5-0.8B
export TERMBENCH_SFT_DATA=/path/to/train_sampled.jsonl
export TERMBENCH_SFT_TEMPLATE=/path/to/masked_template.jinja
export TERMBENCH_TEACHER=/path/to/Qwen3.5-9B
export PYTHONPATH="$PWD/code:$TERMBENCH_ROOT:${PYTHONPATH:-}"
```

The benchmark root must implement the same task and checker behavior as the recorded run. Merely downloading current upstream is not guaranteed equivalent: our local experiment used bubblewrap and other local harness adaptations. Verify its sandbox before executing generated commands. The custom mask template must return correct assistant token masks; do not substitute a template that also trains on tool observations.

```bash
python code/prepare_data.py --task-root "$TERMBENCH_TASK_ROOT" --out "$PWD/code/data"
bash code/run_sft.sh
python code/export_checkpoint.py --checkpoint code/runs/sft_2gpu_v1/checkpoints/global_step_81 \
  --base "$TERMBENCH_BASE_MODEL" --output "$PWD/models/sft"
bash code/run_method.sh grpo "$PWD/models/sft"
bash code/run_method.sh dr_grpo "$PWD/models/sft"
bash code/run_method.sh dapo "$PWD/models/sft"
bash code/run_method.sh opd "$PWD/models/sft"
# For self-distillation, explicitly select the frozen SFT teacher:
TERMBENCH_TEACHER="$PWD/models/sft" bash code/run_method.sh self_distill "$PWD/models/sft"
# Export OPD first, then use its merged weights as the DAPO starting model.
bash code/run_method.sh dapo "$PWD/models/opd" opd_then_dapo_2gpu_v1
python code/eval_checkpoint.py --model "$PWD/models/sft" --out "$PWD/evaluation/sft"
```

The example RL commands are independent branches, not a request to execute them all without exporting each checkpoint. Use the export script with the correct initialization model for each branch. Never merge an adapter into a different base. Dependencies recorded in the experiment are in VERL_CAMPAIGN.md; a Docker build is a separate environment and needs a GPU smoke test before claiming equivalent training behavior.

## Container

```bash
docker build -t termbench-verl-a6000:dev .
```

The base image is `vllm/vllm-openai:v0.25.1`. Override `--build-arg VLLM_IMAGE=...` for a trusted mirror. [Build 47676845390](https://github.com/truezfy/terminal-agent-post-training-gpu-poor-edition/actions/runs/47676845390) passed source checks and container imports of verl, Transformers, PyTorch and vLLM, then published the image. Anonymous registry access was verified. This is not a GPU training validation. The original environment additionally used a locally built causal-conv1d 1.7.0; the image does not yet include that compiled kernel, so equal throughput is not claimed.

```bash
IMAGE=ghcr.io/truezfy/termbench-verl-a6000@sha256:12aca5222e53ca11921e75112664c02a96a8c92c5c8f9203c20e3ca6774d7f1b
docker pull "$IMAGE"
docker run --rm --entrypoint python "$IMAGE" -c 'import verl, transformers, torch, vllm; print(torch.__version__, transformers.__version__)'
```

The matching immutable source tag is `bf236e3c3179470592d90b2fbab03d6d50472f4d`. Model weights are downloaded separately, for example:

```bash
hf download truezfy/terminal-agent-post-training-gpu-poor-edition --include 'opd_then_dapo_2gpu_v1/*' --local-dir models
```

On Linux with NVIDIA Container Toolkit, mount model and benchmark inputs at chosen paths and pass the environment variables above. Store outputs on an explicit writable volume. The default container runtime may block nested bubblewrap namespaces; test that configuration before training. Do not remove sandboxing or enable unrestricted privileges merely to make the smoke test pass. The host with two A6000s used for recorded training did not run Docker.

## Hugging Face

Authenticate on the host holding the weights (`hf auth login`, or a secure HF_TOKEN environment variable), then:

```bash
python scripts/upload_models.py --models-root /path/to/exported-models \
  --repo-id truezfy/terminal-agent-post-training-gpu-poor-edition
```

The script uploads seven final checkpoint folders, not the teacher/base checkpoints, temporary exports, or local path marker files. It validates all source directories before repository creation. No token is stored in source code.

## GitHub and image registry

Create the GitHub repository after authenticating, then push this directory. The manual `container.yml` workflow builds an image, performs an import check and publishes an immutable commit-tagged image to GitHub Container Registry (GHCR). It does not perform a GPU training test. GHCR uses GitHub credentials; no Docker Hub account is required for this publication route. Public package visibility must be checked after publication.

Code and recorded results: https://github.com/truezfy/terminal-agent-post-training-gpu-poor-edition . Model checkpoints: https://huggingface.co/truezfy/terminal-agent-post-training-gpu-poor-edition . Container build status is available under the GitHub repository's Actions tab; a successful build and import check does not establish GPU training equivalence.

## 来源与限制

`code/termbench_verl/dapo_trainer.py` 改自 Apache-2.0 的 [verl-recipe DAPO](https://github.com/verl-project/verl-recipe/tree/6ecbb61a846f5acb7d21ae37fcfe44b9a0ff9b62/dapo)，保留了版权头、修改说明和 [Apache 许可](../code/APACHE-2.0-verl-recipe.txt)。上游 TermBench 仓库未发现明确许可，本仓库不分发其源代码和任务数据；获取、修改及再分发时需自行核实授权。本仓库未附整体许可证。

实验未确认实际发生 reward hacking。发现过重命名 checker 只检查文件存在状态等潜在漏洞，但这不等于已经观察到模型利用漏洞。成功率来自任务 checker，不能据此判断生产环境的可靠性。

各方法的 loss 定义和采样分布不同，不能通过 loss 曲线的高低比较方法效果。重新生成结果表和曲线：`python -m pip install matplotlib`，然后 `python scripts/build_results.py`。

方法参考：[verl](https://github.com/volcengine/verl)、[DAPO](https://github.com/BytedTsinghua-SIA/DAPO)、[Dr.GRPO](https://github.com/sail-sg/understand-r1-zero)。
