#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
METHOD=${1:?method}; BASE=${2:?initial model}; NAME=${3:-${METHOD}_2gpu_v1}
export TERMBENCH_METHOD="$METHOD" ENTRY_MODULE=termbench_verl.main
export TERMBENCH_MODEL="$BASE"
export GPUS=${GPUS:-2} STEPS=${STEPS:-50} RUN_NAME="$NAME"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to your allocated GPUs}"
opts=(actor_rollout_ref.model.path="$BASE" trainer.total_epochs=100
 actor_rollout_ref.actor.optim.lr_warmup_steps=5
 actor_rollout_ref.actor.fsdp_config.fsdp_size=2
 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean)
case "$METHOD" in
 grpo) ;;
 dr_grpo) opts+=(algorithm.norm_adv_by_std_in_grpo=false actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm actor_rollout_ref.actor.loss_scale_factor=1024);;
 dapo) opts+=(actor_rollout_ref.actor.loss_agg_mode=token-mean actor_rollout_ref.actor.clip_ratio_high=0.28
 '+algorithm.filter_groups={enable:true,metric:termbench_raw_accuracy,max_num_gen_batches:40}');;
 opd|self_distill) opts+=(actor_rollout_ref.actor.loss_agg_mode=token-mean
   data.train_batch_size=8 actor_rollout_ref.rollout.n=1 actor_rollout_ref.actor.ppo_mini_batch_size=8);;
 *) exit 2;;
esac
bash run_grpo.sh "${opts[@]}" "${@:4}"
