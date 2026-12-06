# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the ``diffusion/model_engine=rl_kernel_h3`` Hydra group and the trainer metric hook."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass

import verl_omni
from verl_omni.integrations.rl_kernel.engine.config import (
    RLKernelH3DiffusionActorConfig,
    RLKernelH3EngineConfig,
    RLKernelH3OptimizerConfig,
)

CONFIG_DIR = Path(verl_omni.__file__).resolve().parent / "trainer" / "config"
REPO = CONFIG_DIR.parents[2]
FORK_YAMLS = [
    "diffusion/model_engine/rl_kernel_h3.yaml",
    "diffusion/actor/rl_kernel_h3_actor.yaml",
    "diffusion/ref/rl_kernel_h3_ref.yaml",
    "diffusion/engine/diffusion_rl_kernel_h3.yaml",
    "optim/rl_kernel_h3.yaml",
]


def _compose(*overrides: str):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=list(overrides))


def test_model_engine_group_builds_rl_kernel_h3_actor():
    cfg = _compose(
        "diffusion/model_engine=rl_kernel_h3",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.optim.lr=3e-4",
        "actor_rollout_ref.actor.optim.weight_decay=0.0001",
    )
    assert cfg.actor_rollout_ref.actor.strategy == "rl_kernel_h3"
    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    assert isinstance(actor, RLKernelH3DiffusionActorConfig)
    assert isinstance(actor.engine, RLKernelH3EngineConfig) and actor.engine is actor.rl_kernel_h3
    assert actor.engine.strategy == "rl_kernel_h3"
    assert (actor.engine.tp, actor.engine.cp) == (4, 2)
    assert actor.engine.strict_boundaries is False and actor.engine.refiner_lora is True
    assert actor.engine.param_offload is False and actor.engine.forward_only is False
    assert isinstance(actor.optim, RLKernelH3OptimizerConfig)
    assert actor.optim.lr == pytest.approx(3e-4) and actor.optim.weight_decay == pytest.approx(1e-4)
    assert actor.optim.lr_scheduler_type == "constant" and actor.optim.clip_grad == 1.0

    ref = omega_conf_to_dataclass(cfg.actor_rollout_ref.ref)
    assert isinstance(ref, RLKernelH3DiffusionActorConfig) and ref.engine.forward_only is True


def test_the_launcher_overrides_of_every_layout_compose():
    """The overrides run_minimax_h3_t2va_lora_v1_rl_kernel_rr.sh passes for a layout (plain keys, no ``+``)
    must exist in the engine yaml: here the TP1 x DP8 actor with rollout replicas of TP2."""
    engine = "actor_rollout_ref.actor.rl_kernel_h3"
    cfg = _compose(
        "diffusion/model_engine=rl_kernel_h3",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        f"{engine}.tp=1",
        f"{engine}.cp=1",
        f"{engine}.dp=8",
        f"{engine}.rollout_tp=2",
    )
    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    assert (actor.engine.tp, actor.engine.cp, actor.engine.dp, actor.engine.rollout_tp) == (1, 1, 8, 2)
    assert _compose("diffusion/model_engine=rl_kernel_h3").actor_rollout_ref.actor.rl_kernel_h3.rollout_tp == 0


def test_the_engine_yaml_declares_every_option_the_launcher_sets():
    launcher = REPO / "examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rl_kernel_rr.sh"
    keys = set(_compose("diffusion/model_engine=rl_kernel_h3").actor_rollout_ref.actor.rl_kernel_h3)
    for line in launcher.read_text().splitlines():
        line = line.strip()
        if line.startswith("actor_rollout_ref.actor.rl_kernel_h3."):
            key = line.split("=", 1)[0].rsplit(".", 1)[1]
            assert key in keys, f"the launcher sets rl_kernel_h3.{key}, which the engine yaml does not declare"


def test_default_model_engine_is_unchanged():
    cfg = _compose()
    assert cfg.model_engine == "dp_diffusion"
    assert "rl_kernel_h3" not in cfg.actor_rollout_ref.actor


def test_fork_yamls_follow_the_doc_format():
    spec = importlib.util.spec_from_file_location("config_docs", REPO / "tests/special_sanity/test_config_docs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in FORK_YAMLS:
        lines = (CONFIG_DIR / name).read_text().splitlines(keepends=True)
        assert module.validate_yaml_format(lines) == [], name


def test_trainer_keeps_rlk_digest_metrics_of_the_old_log_prob_pass():
    """The v1 trainer hook forwards ``rollout_corr/rlk_*`` from ``infer_actor_batch`` to the step metrics."""
    from verl.protocol import DataProto

    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

    output = tu.get_tensordict(
        {"log_probs": torch.zeros(2, 3)},
        non_tensor_dict={
            "metrics": {
                "mfu": 0.5,
                "rollout_corr/rlk_velocity_mismatch": 0,
                "rollout_corr/rlk_mean_mismatch": 1,
                "rollout_corr/rlk_digests_compared": 12,
                "loss": 1.0,
            }
        },
    )
    pipeline = SimpleNamespace(height=8, width=8)
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                model=SimpleNamespace(pipeline=pipeline, get=lambda key, default: default)
            )
        ),
        actor_rollout_wg=SimpleNamespace(infer_actor_batch=lambda batch: output),
    )
    data = DataProto.from_dict(tensors={"all_latents": torch.zeros(2, 3, 4), "all_timesteps": torch.zeros(2, 3)})
    old = PolicyGradientDiffusionTrainerV1._compute_old_log_prob.__wrapped__(trainer, data)
    assert old.meta_info["metrics"] == {
        "perf/mfu/actor_infer": 0.5,
        "rollout_corr/rlk_velocity_mismatch": 0,
        "rollout_corr/rlk_mean_mismatch": 1,
        "rollout_corr/rlk_digests_compared": 12,
    }
