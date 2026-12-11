# SPDX-License-Identifier: Apache-2.0
"""RL-Kernel R/R arm of the MiniMax-H3-Image FlowGRPO LoRA recipe (fork branch ``rl-kernel/h3-image-rr`` only).

The stock recipe (``examples/flowgrpo_trainer/minimax_h3_image/run_minimax_h3_image_lora.sh``) runs a
vLLM-Omni rollout (DiT TP2) and an FSDP2 Diffusers actor; their log-probs agree to about 1e-3, not bit
for bit. With ``RL_KERNEL_H3_IMAGE_MODE=strict`` this package replaces both transformers with RL-Kernel's
strict MiniMax-H3-Image transformer (RFC #738) on TP grids, so the actor replays the rollout's SDE steps
bit for bit:

* ``strict_model``: the strict image transformer (``h3_image_step.StrictImageTransformer``) with this TP
  rank's weight shards only, read from the release's safetensors, on ``h3_image_parallel``'s grid
  forward (the canonical-grid bytes on any TP size), with LoRA (``GridTraining``);
* ``rollout``: the vLLM-Omni worker extension. It binds #884's strict image loop
  (``h3_image_omni.install_h3_image_omni``) into the recipe's FlowGRPO pipeline, runs the SDE window
  on RL-Kernel's CPS transition and records per-step digests of the velocity and of the transition
  mean (``digests``);
* ``engine``: the ``rl_kernel_h3_image`` actor engine (TP grid over the actor ranks, verl DP = 1).
  Its old-log-prob pass replays every SDE step and counts the digest mismatches; those are the R/R
  gate (``rollout_corr/rlk_*``);
* ``sync_hook``: the LoRA sync from the actor's TP shards to the rollout's binding.

Off mode (the default) changes nothing: the hooks in upstream files are inert unless the mode is
``strict``.
"""

from verl_omni.integrations.rl_kernel_h3_image.common import MODE_ENV, strict_mode

__all__ = ["MODE_ENV", "strict_mode"]
