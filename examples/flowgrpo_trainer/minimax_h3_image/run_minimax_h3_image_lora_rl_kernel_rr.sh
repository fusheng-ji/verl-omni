#!/usr/bin/env bash
# [rl-kernel/h3-image fork only] MiniMax H3 Image LoRA FlowGRPO, R/R arm (RL-Kernel actor and rollout).
#
# run_minimax_h3_image_lora.sh with these differences, all on purpose:
#   * RL_KERNEL_H3_IMAGE_MODE=strict in every process: the actor and rollout run RL-Kernel's strict
#     H3-Image transformer and CPS transition, the rollout records per-SDE-step input / velocity /
#     prev_sample_mean digests and the actor compares its replay with them (rollout_corr/rlk_*,
#     rollout_corr/rr_gate_pass);
#   * actor engine rl_kernel_h3_image (RL-Kernel's TP grid over the NUM_DEVICES actor ranks, verl DP = 1),
#     selected with the Hydra group diffusion/model_engine=rl_kernel_h3_image; the recipe's
#     actor.fsdp_config.* overrides are dropped (the engine refuses offload);
#   * rollout: the recipe's vLLM-Omni replicas with the worker extension RLKernelH3ImageOmniWorkerExtension,
#     which frees the engine DiT and binds RL-Kernel's strict loop on the first weight sync; the LoRA goes
#     from the actor grid to the replicas through /dev/shm (sync_hook.py), not vLLM's LoRA layers.
# Everything else is the recipe's: 512x512, 8 prompts x n=4, mini-batch 4, LoRA r64/alpha128 on the six
# targets, lr 1e-4, CPS noise 0.8, SDE window 2 in [0, 5], six PDD steps, rollout TP2, jpeg reward.
# Deviations (the engine's): no LoRA on the two token-refiner blocks; RL-Kernel's own LoRA A draw.
#
# Required as for the recipe (MODEL_PATH, TRAIN_FILES, VAL_FILES), plus RL-Kernel importable: set
# RL_KERNEL_ROOT to its checkout (it is put on PYTHONPATH of every process).
set -euo pipefail

python -c 'from importlib.metadata import version; from packaging.version import Version; assert Version(version("diffusers")) >= Version("0.43.0"), "H3 Image FlowGRPO requires diffusers>=0.43.0"'

: "${MODEL_PATH:?Set MODEL_PATH to the native MiniMax-H3-Image release}"
: "${TRAIN_FILES:?Set TRAIN_FILES to a prompt parquet file}"
: "${VAL_FILES:?Set VAL_FILES to a validation parquet file}"
export RL_KERNEL_H3_IMAGE_MODE=strict
# Per-version LoRA files (never /tmp: cleared between jobs and refused by the hook).
export RL_KERNEL_H3_IMAGE_SYNC_DIR=${RL_KERNEL_H3_IMAGE_SYNC_DIR:-/dev/shm/rlk-h3i-lora-sync}
if [[ -n "${RL_KERNEL_ROOT:-}" ]]; then
    export PYTHONPATH="$RL_KERNEL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
python -c "import rl_engine.models.minimax_h3.transition, rl_engine.validation.models.h3_image_parallel" || {
    echo "RL-Kernel (rl_engine) is not importable; set RL_KERNEL_ROOT" >&2
    exit 1
}
ACTOR_PATH=${ACTOR_PATH:-$MODEL_PATH/transformer_diffusers}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/minimax_h3_image_flowgrpo_rl_kernel_rr}
NUM_DEVICES=${NUM_DEVICES:-4}
ROLLOUT_TP=${ROLLOUT_TP:-2}
# The grid's attention (fa4 or h3_full) and LoRA products (ieee or fast); the rollout runs the same.
RLK_ATTENTION=${RLK_ATTENTION:-fa4}
RLK_LORA_GEMM=${RLK_LORA_GEMM:-ieee}
# Requests of one prompt layout per actor grid pass (the 4 samples of a prompt): 1 for one per pass.
RLK_ROW_BATCH=${RLK_ROW_BATCH:-4}
if ! [[ "$NUM_DEVICES" =~ ^[1-9][0-9]*$ && "$ROLLOUT_TP" =~ ^[1-9][0-9]*$ && "$RLK_ROW_BATCH" =~ ^[1-9][0-9]*$ ]] || (( NUM_DEVICES % ROLLOUT_TP != 0 )); then
    echo "NUM_DEVICES, ROLLOUT_TP and RLK_ROW_BATCH must be positive integers, NUM_DEVICES divisible by ROLLOUT_TP." >&2
    exit 1
fi
rlk_extension=verl_omni.integrations.rl_kernel_h3_image.rollout.RLKernelH3ImageOmniWorkerExtension

python -m verl_omni.trainer.main_diffusion_v1 \
    diffusion/model_engine=rl_kernel_h3_image \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    trainer.device=cuda \
    algorithm.adv_estimator=flow_grpo \
    algorithm.global_std=True \
    "data.train_files=$TRAIN_FILES" \
    "data.val_files=$VAL_FILES" \
    data.train_batch_size=8 \
    data.val_max_samples=16 \
    data.max_prompt_length=512 \
    data.truncation=error \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    "actor_rollout_ref.model.config_path=$ACTOR_PATH" \
    actor_rollout_ref.model.algorithm=flow_grpo \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    'actor_rollout_ref.model.target_modules=[to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2]' \
    'actor_rollout_ref.model.fsdp_layer_prefixes=[transformer_blocks.,token_refiner.refiner_blocks.]' \
    actor_rollout_ref.actor.strategy=rl_kernel_h3_image \
    "actor_rollout_ref.actor.rl_kernel_h3_image.attention=$RLK_ATTENTION" \
    "actor_rollout_ref.actor.rl_kernel_h3_image.lora_gemm=$RLK_LORA_GEMM" \
    "actor_rollout_ref.actor.rl_kernel_h3_image.row_batch=$RLK_ROW_BATCH" \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_grpo \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP" \
    "actor_rollout_ref.rollout.text_encoder_tp_size=$ROLLOUT_TP" \
    "actor_rollout_ref.rollout.agent.num_workers=$((NUM_DEVICES / ROLLOUT_TP))" \
    actor_rollout_ref.rollout.agent.default_agent_loop=minimax_h3_diffusion_single_turn_agent \
    "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.worker_extension_cls=$rlk_extension" \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.max_num_seqs=1 \
    actor_rollout_ref.rollout.max_prompt_embed_length=512 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.pipeline.height=512 \
    actor_rollout_ref.rollout.pipeline.width=512 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=6 \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=512 \
    +actor_rollout_ref.rollout.pipeline.output_type=pt \
    actor_rollout_ref.rollout.algo.sde_type=cps \
    actor_rollout_ref.rollout.algo.noise_level=0.8 \
    actor_rollout_ref.rollout.algo.sde_window_size=2 \
    'actor_rollout_ref.rollout.algo.sde_window_range=[0,5]' \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=6 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    +ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_IMAGE_MODE=strict \
    "+ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_IMAGE_SYNC_DIR=$RL_KERNEL_H3_IMAGE_SYNC_DIR" \
    reward.num_workers=1 \
    reward.reward_model.enable=False \
    reward.custom_reward_function.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility \
    reward.custom_reward_function.name=compute_score \
    'trainer.logger=[console]' \
    trainer.project_name=flow_grpo \
    trainer.experiment_name=minimax_h3_image_rl_kernel_rr \
    "trainer.default_local_dir=$OUTPUT_DIR/checkpoints" \
    "trainer.validation_data_dir=$OUTPUT_DIR/validation" \
    "trainer.n_gpus_per_node=$NUM_DEVICES" \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-5}" \
    "$@"
