#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to your allocated GPUs}"
GPUS=${GPUS:-2}
STEPS=${STEPS:-50}
RUN_NAME=${RUN_NAME:-grpo_2gpu}
PY=${PYTHON:-python}
: "${TERMBENCH_ROOT:?Set TERMBENCH_ROOT to the TermBench checkout}"
: "${TERMBENCH_MODEL:?Set TERMBENCH_MODEL to the starting model}"
export PYTHONPATH="$PWD:$TERMBENCH_ROOT:${PYTHONPATH:-}"
export TERMBENCH_TASK_ROOT=${TERMBENCH_TASK_ROOT:-$TERMBENCH_ROOT/tasks}
export TERMBENCH_SANDBOX_ROOT=${TERMBENCH_SANDBOX_ROOT:-/tmp/termbench-verl}
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "runs/$RUN_NAME"
"$PY" -m "${ENTRY_MODULE:-verl.trainer.main_ppo}" \
 data.train_files="${TERMBENCH_DATA_DIR:-$PWD/data}/train.parquet" \
 data.val_files="${TERMBENCH_DATA_DIR:-$PWD/data}/dev.parquet" \
 data.train_batch_size=2 data.max_prompt_length=1024 data.max_response_length=1024 \
 data.dataloader_num_workers=0 +data.apply_chat_template_kwargs.enable_thinking=false \
 algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false \
 actor_rollout_ref.model.path="$TERMBENCH_MODEL" \
 +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
 actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
 'actor_rollout_ref.model.target_modules=".*language_model.layers.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$"' \
 actor_rollout_ref.model.use_remove_padding=false \
 actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=2e-5 \
 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
 actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.entropy_coeff=0 \
 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.temperature=1.0 \
 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=50 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.3 actor_rollout_ref.rollout.enforce_eager=true \
 actor_rollout_ref.rollout.max_model_len=2048 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
 actor_rollout_ref.rollout.multi_turn.enable=true actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
 actor_rollout_ref.rollout.multi_turn.max_assistant_turns=7 actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
 actor_rollout_ref.rollout.multi_turn.max_tool_response_length=1500 \
 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.agent.default_agent_loop=termbench_agent \
 actor_rollout_ref.rollout.agent.agent_loop_config_path="$PWD/config/agent.yaml" \
 trainer.use_v1=false trainer.n_gpus_per_node="$GPUS" trainer.nnodes=1 trainer.total_training_steps="$STEPS" \
 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=10 trainer.max_actor_ckpt_to_keep=2 \
 trainer.rollout_data_dir="$PWD/runs/$RUN_NAME/rollouts" \
 trainer.project_name=termbench_verl trainer.experiment_name="$RUN_NAME" \
 trainer.default_local_dir="$PWD/runs/$RUN_NAME/checkpoints" \
 'trainer.logger=[console]' "$@" 2>&1 | tee "runs/$RUN_NAME/train.log"
