#!/usr/bin/env bash
# [rl-kernel/h3 fork only] MiniMax H3 T2VA LoRA FlowGRPO, G7 R/P arm: RL-Kernel actor + stock rollout.
#
# The R/R script (run_minimax_h3_t2va_lora_v1_rl_kernel_rr.sh) with the rollout side made stock, to tell which
# side a train/rollout mismatch comes from (G7). Differences from the R/R arm, all on purpose:
#   * RL_KERNEL_H3_ARM=rp: the actor is the rl_kernel_h3 grid with RL-Kernel's strict transition, as in R/R;
#     the rollout is stock vLLM-Omni (its own DiT and vLLM LoRA layers, upstream's transition, the stock
#     worker extension, enforce_eager at the stock arm's default);
#   * LoRA sync: the stock adapter sync (IPC, remove_lora + add_lora). The grid exports its shards and every
#     actor rank rebuilds the whole LoRA in peft's Diffusers names (verl_omni/integrations/rl_kernel/mixed.py,
#     checked by re-cutting); the first base-weight sync is skipped (the rollout loaded the same base);
#   * the rollout still records the rlk_h3_* per-step digests (strict mode), so the grid's old-log-prob replay
#     reports rollout_corr/rlk_{velocity,mean}_mismatch against the stock rollout; upstream's
#     rollout_corr/logprob_abs_diff_{mean,max} is the log-prob gauge;
#   * rollout replicas of the actor's TP size only (no TP1 x DP8 cut).
# Workload, rewards, seeds and the actor grid are the R/R script's.
#
# Required: MODEL_PATH, DATA_DIR, IMAGEBIND_MODEL_PATH, RL-Kernel importable (RL_KERNEL_ROOT).
set -x

export WANDB_MODE=${WANDB_MODE:-offline}
export RL_KERNEL_H3_MODE=strict
export RL_KERNEL_H3_ARM=rp
# Per-version LoRA shard directories (never /tmp: cleared between jobs and refused by the hook).
export RL_KERNEL_H3_SYNC_DIR=${RL_KERNEL_H3_SYNC_DIR:-/dev/shm/rlk-h3-lora-sync}
if [[ -n "${RL_KERNEL_ROOT:-}" ]]; then
    export PYTHONPATH="$RL_KERNEL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
python3 -c "import rl_engine.models.minimax_h3.transition" || {
    echo "RL-Kernel (rl_engine) is not importable; set RL_KERNEL_ROOT" >&2
    exit 1
}

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the MiniMax-H3 FL2VA pipeline directory}
DATA_DIR=${DATA_DIR:?set DATA_DIR to the directory with train.parquet and test.parquet}
CLAP_MODEL_PATH=${CLAP_MODEL_PATH:-laion/larger_clap_general}
IMAGEBIND_MODEL_PATH=${IMAGEBIND_MODEL_PATH:?set IMAGEBIND_MODEL_PATH to imagebind_huge.pth}
ACTOR_CONFIG_PATH=${ACTOR_CONFIG_PATH:-$(dirname "$MODEL_PATH")/transformer}
NUM_GPUS=${NUM_GPUS:-8}
ACTOR_TP=${ACTOR_TP:-${ROLLOUT_TP:-4}}
ACTOR_DP=${ACTOR_DP:-$((ACTOR_TP == 4 ? 1 : NUM_GPUS / ACTOR_TP))}
ACTOR_CP=${ACTOR_CP:-$((NUM_GPUS / (ACTOR_TP * ACTOR_DP)))}
ROLLOUT_TP=${ROLLOUT_TP:-$ACTOR_TP}
case "$ACTOR_TP x $ACTOR_CP x $ACTOR_DP" in
    "4 x 2 x 1" | "4 x 1 x 2" | "2 x 1 x 4" | "1 x 1 x 8") ;;
    *)
        echo "the actor grid TP$ACTOR_TP x CP$ACTOR_CP x DP$ACTOR_DP is not one of 4x2x1, 4x1x2, 2x1x4, 1x1x8" >&2
        exit 1
        ;;
esac
# Rollout replicas of the actor's TP size, or, for the TP1 x DP8 actor, of TP2 or TP4 (the actor replicas
# hold the whole LoRA and export the rollout's cut): a TP1 replica (whole DiT and text encoder) does not
# fit on a GPU next to a TP1 actor.
if ((NUM_GPUS != 8 || ROLLOUT_TP != ACTOR_TP)); then
    echo "the R/P run takes 8 GPUs and rollout replicas of the actor's TP size ($ACTOR_TP)" >&2
    exit 1
fi
# One GPU per replica: vLLM-Omni's default there is the in-process executor; keep the worker process.
ROLLOUT_EXECUTOR=${ROLLOUT_EXECUTOR:-$([[ $ROLLOUT_TP == 1 ]] && echo mp)}
rollout_executor=()
if [[ -n "$ROLLOUT_EXECUTOR" ]]; then
    rollout_executor=("+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.distributed_executor_backend=$ROLLOUT_EXECUTOR")
fi
# NNODES > 1 (an external Ray cluster, RAY_ADDRESS set): the GPUs split evenly over the nodes and each rollout
# replica stays inside one node (vLLM-Omni TP over NVLink).
NNODES=${NNODES:-1}
if ((NNODES <= 0 || NUM_GPUS % NNODES != 0 || (NUM_GPUS / NNODES) % ROLLOUT_TP != 0)); then
    echo "NUM_GPUS ($NUM_GPUS) must split evenly over NNODES ($NNODES) nodes, each a multiple of ROLLOUT_TP ($ROLLOUT_TP)" >&2
    exit 1
fi
TEXT_ENCODER_TP=${TEXT_ENCODER_TP:-$ROLLOUT_TP}
# The stock arm's rollout flag (the recipe leaves enforce_eager at the rollout default).
ENFORCE_EAGER=${ENFORCE_EAGER:-False}
# The recipe's FA3 pair needs Hopper (vLLM-Omni refuses FLASH_ATTN_3_HUB off cc 9.x); on B200 (cc 10.0)
# pass ACTOR_ATTN_BACKEND=native ROLLOUT_ATTN_BACKEND=TORCH_SDPA, the pair verl-omni accepts there.
ACTOR_ATTN_BACKEND=${ACTOR_ATTN_BACKEND:-_flash_3_varlen_hub}
ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-FLASH_ATTN_3_HUB}
# vLLM-Omni loads the release's video_vae through its auto_map (modeling code shipped with the checkpoint)
# only with trust_remote_code; ROLLOUT_TRUST_REMOTE_CODE=True allows it (as the upstream MLU H3 recipe does).
ROLLOUT_TRUST_REMOTE_CODE=${ROLLOUT_TRUST_REMOTE_CODE:-False}
REWARD_DEVICE=${REWARD_DEVICE:-cuda}
REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-8}
TRAIN_PROMPTS=${TRAIN_PROMPTS:-4}
ROLLOUT_N=${ROLLOUT_N:-4}
MINI_BATCH_PROMPTS=${MINI_BATCH_PROMPTS:-2}
ASPECT_RATIO=${ASPECT_RATIO:-16:9}
HEIGHT=${HEIGHT:-256}
WIDTH=${WIDTH:-384}
# The recipe's 121 frames: H3 serves 4-15 s at 24 fps (17n+5 frames), so 33 (1.4 s) is refused.
NUM_FRAMES=${NUM_FRAMES:-121}
INFER_STEPS=${INFER_STEPS:-10}
SAVE_FREQ=${SAVE_FREQ:--1}
LOGGER=${LOGGER:-'["console"]'}

train_path=$DATA_DIR/train.parquet
test_path=$DATA_DIR/test.parquet

script_path=$(readlink -f "$0")
script_name=$(basename "$script_path" .sh)
repo_root=$(dirname "$script_path")
while [[ "$repo_root" != "/" && ! -f "$repo_root/LICENSE" ]]; do
    repo_root=$(dirname "$repo_root")
done
if [[ ! -f "$repo_root/LICENSE" ]]; then
    echo "Unable to locate repo root from $script_path: no LICENSE found" >&2
    exit 1
fi

output_dir=${OUTPUT_DIR:-$repo_root/outputs/$script_name}
checkpoint_dir=$output_dir/checkpoints
run_timestamp=$(date +"%Y%m%d_%H%M")
log_file=$output_dir/logs/$run_timestamp/${NODE_RANK:-0}.log
mkdir -p "$checkpoint_dir" "$(dirname "$log_file")"
exec > >(tee -a "$log_file") 2>&1

h3_lora_targets="['to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2']"

python3 -m verl_omni.trainer.main_diffusion_v1 \
    diffusion/model_engine=rl_kernel_h3 \
    data.train_files=$train_path \
    data.val_files=$test_path \
    data.train_batch_size=$TRAIN_PROMPTS \
    data.val_max_samples=128 \
    data.max_prompt_length=1024 \
    data.truncation=error \
    data.seed=42 \
    algorithm.adv_estimator=flow_grpo \
    algorithm.global_std=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.config_path=$ACTOR_CONFIG_PATH \
    actor_rollout_ref.model.algorithm=flow_grpo \
    actor_rollout_ref.model.transformer_subfolder=transformer \
    actor_rollout_ref.model.attn_backend=$ACTOR_ATTN_BACKEND \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    actor_rollout_ref.model.target_modules="$h3_lora_targets" \
    actor_rollout_ref.model.fsdp_layer_prefixes="['transformer_blocks.','token_refiner.refiner_blocks.']" \
    actor_rollout_ref.actor.strategy=rl_kernel_h3 \
    actor_rollout_ref.actor.rl_kernel_h3.tp=$ACTOR_TP \
    actor_rollout_ref.actor.rl_kernel_h3.cp=$ACTOR_CP \
    actor_rollout_ref.actor.rl_kernel_h3.dp=$ACTOR_DP \
    actor_rollout_ref.actor.rl_kernel_h3.rollout_tp=$((ROLLOUT_TP == ACTOR_TP ? 0 : ROLLOUT_TP)) \
    actor_rollout_ref.actor.optim.lr=3e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_PROMPTS \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.rollout_attn_backend=$ROLLOUT_ATTN_BACKEND \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=$ROLLOUT_TRUST_REMOTE_CODE \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
    actor_rollout_ref.rollout.text_encoder_tp_size=$TEXT_ENCODER_TP \
    actor_rollout_ref.rollout.enforce_eager=$ENFORCE_EAGER \
    actor_rollout_ref.rollout.step_execution=False \
    "${rollout_executor[@]}" \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.agent.num_workers=$((NUM_GPUS / ROLLOUT_TP)) \
    actor_rollout_ref.rollout.agent.default_agent_loop=minimax_h3_diffusion_single_turn_agent \
    actor_rollout_ref.rollout.max_prompt_embed_length=1024 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.pipeline.height=$HEIGHT \
    actor_rollout_ref.rollout.pipeline.width=$WIDTH \
    actor_rollout_ref.rollout.pipeline.aspect_ratio=${ASPECT_RATIO} \
    actor_rollout_ref.rollout.pipeline.num_frames=$NUM_FRAMES \
    actor_rollout_ref.rollout.pipeline.frame_rate=24 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=$INFER_STEPS \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=1024 \
    +actor_rollout_ref.rollout.pipeline.output_type=np \
    actor_rollout_ref.rollout.algo.noise_level=0.8 \
    actor_rollout_ref.rollout.algo.sde_type=cps \
    actor_rollout_ref.rollout.algo.sde_window_range='[0,8]' \
    actor_rollout_ref.rollout.algo.sde_window_size=3 \
    actor_rollout_ref.rollout.algo.sde_contiguous=True \
    actor_rollout_ref.rollout.algo.sde_window_seed=42 \
    +ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_MODE=strict \
    +ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_ARM=rp \
    +ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_SYNC_DIR=$RL_KERNEL_H3_SYNC_DIR \
    reward.num_workers=$REWARD_NUM_WORKERS \
    reward.reward_model.enable=False \
    reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi \
    reward.custom_reward_function.name=_multi_reward_placeholder \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    "+reward.reward_functions.clap.path=$repo_root/verl_omni/utils/reward_score/clap.py" \
    '+reward.reward_functions.clap.name=compute_score' \
    '+reward.reward_functions.clap.weight=1.0' \
    '+reward.reward_functions.clap.required=true' \
    "+reward.reward_functions.clap.device=$REWARD_DEVICE:0" \
    "+reward.reward_functions.clap.model_name_or_path=$CLAP_MODEL_PATH" \
    "+reward.reward_functions.imagebind.path=$repo_root/verl_omni/utils/reward_score/imagebind.py" \
    '+reward.reward_functions.imagebind.name=compute_score' \
    '+reward.reward_functions.imagebind.weight=1.0' \
    '+reward.reward_functions.imagebind.required=true' \
    "+reward.reward_functions.imagebind.device=$REWARD_DEVICE:1" \
    "+reward.reward_functions.imagebind.model_name_or_path=$IMAGEBIND_MODEL_PATH" \
    '+reward.reward_functions.imagebind.mode=audio_video' \
    reward.aggregation=weighted_sum \
    trainer.logger="$LOGGER" \
    trainer.project_name=flow_grpo \
    trainer.experiment_name=minimax_h3_t2va_lora_v1_rl_kernel_rp_g7 \
    trainer.default_local_dir=$checkpoint_dir \
    trainer.validation_data_dir=$output_dir/validation_data \
    trainer.rollout_data_dir=$output_dir/rollout_data \
    trainer.rollout_data_save_freq=1 \
    trainer.video_fps=24 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.n_gpus_per_node=$((NUM_GPUS / NNODES)) \
    trainer.nnodes=$NNODES \
    trainer.save_freq=$SAVE_FREQ \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.total_epochs=15 \
    trainer.total_training_steps=$TOTAL_TRAINING_STEPS \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync "$@"
