#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to your allocated GPUs}"
: "${TERMBENCH_ROOT:?Set TERMBENCH_ROOT to the TermBench checkout}"
: "${TERMBENCH_BASE_MODEL:?Set TERMBENCH_BASE_MODEL}"
: "${TERMBENCH_SFT_DATA:?Set TERMBENCH_SFT_DATA}"
: "${TERMBENCH_SFT_TEMPLATE:?Set TERMBENCH_SFT_TEMPLATE}"
export PYTHONPATH="$PWD:$TERMBENCH_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN_NAME=${RUN_NAME:-sft_2gpu_v1}
mkdir -p "runs/$RUN_NAME"
"${TORCHRUN:-torchrun}" --standalone --nproc_per_node=2 -m verl.trainer.sft_trainer \
 model.path="$TERMBENCH_BASE_MODEL" \
 +model.override_config.attn_implementation=sdpa model.use_remove_padding=false \
 model.lora_rank=16 model.lora_alpha=32 \
 'model.target_modules=".*language_model.layers.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$"' \
 engine.strategy=fsdp2 engine.fsdp_size=2 engine.use_torch_compile=false \
 data.train_files="$TERMBENCH_SFT_DATA" \
 data.custom_cls.path="$PWD/termbench_verl/sft_data.py" data.custom_cls.name=MaskedTrajectoryDataset \
 data.pad_mode=no_padding data.max_length=2048 data.train_batch_size=8 \
 data.micro_batch_size_per_gpu=1 data.use_dynamic_bsz=false data.num_workers=0 \
 optim.lr=1e-4 optim.lr_scheduler_type=cosine optim.lr_warmup_steps=10 \
 trainer.total_epochs=1 trainer.seed=0 trainer.n_gpus_per_node=2 \
 trainer.project_name=termbench_verl trainer.experiment_name="$RUN_NAME" \
 trainer.default_local_dir="$PWD/runs/$RUN_NAME/checkpoints" \
 trainer.save_freq=20 trainer.max_ckpt_to_keep=2 'trainer.logger=[console]' "$@" \
 2>&1 | tee "runs/$RUN_NAME/train.log"
