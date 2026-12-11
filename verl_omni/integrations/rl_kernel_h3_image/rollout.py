# SPDX-License-Identifier: Apache-2.0
"""Rollout side of the H3-Image R/R arm: the vLLM-Omni worker extension and the strict FlowGRPO loop.

Selected with ``+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.worker_extension_cls=``
:data:`EXTENSION_QUALNAME` (verl puts ``engine_kwargs`` after its own ``worker_extension_cls``, so the
override wins; vLLM-Omni builds every DiT worker as ``type(name, (extension, DiffusionWorker), {})``).

The binding is RL-Kernel #884's (``h3_image_omni.H3ImageOmniBinding``, contract
``h3-image-omni-rollout-v1``): ``transformer.forward`` runs the strict transformer on the engine's
own DiT inputs after checking the engine's row metadata against RL-Kernel's packed layout and
row-timestep plan row for row, and every deterministic step runs RL-Kernel's
``ImageVelocitySampler``. #884's installer only accepts vLLM-Omni's own ``MiniMaxH3ImagePipeline``
and its six Euler steps; the recipe serves ``MiniMaxH3ImageFlowGRPOPipeline`` (a subclass) whose
``_denoise`` runs two of the six steps as stochastic CPS transitions. So :meth:`rlk_h3i_install`
makes the same checks for the subclass, frees the engine DiT the same way (``release_engine_dit``,
the fused PDD heads copied first), and wraps ``_denoise`` with :func:`strict_flowgrpo_denoise`:
the recipe's loop with

* the DiT call bound (``binding.forward``: the strict transformer, here
  :mod:`.strict_model`'s sharded grid with the synced LoRA);
* the deterministic steps on ``binding.euler_step`` (RL-Kernel's sampler);
* the SDE-window steps on RL-Kernel's CPS transition (``h3-cps-transition-v1``), recorded in the
  binding's step records and digested per step (:mod:`.common`) into the trajectory's ``rl``
  fields, which reach the actor batch like the recipe's other ``rl`` fields.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
from verl.utils.device import get_device_name, get_torch_device

from verl_omni.integrations.rl_kernel_h3_image import common
from verl_omni.workers.rollout.vllm_rollout.utils import vLLMOmniColocateWorkerExtension

EXTENSION_QUALNAME = "verl_omni.integrations.rl_kernel_h3_image.rollout.RLKernelH3ImageOmniWorkerExtension"
KEEP_REQUESTS = 64  # step records kept per worker for the report (older ones are dropped)


def _mem() -> dict[str, float]:
    """This process's allocator view and the device's free memory, GiB."""

    dev = get_torch_device()
    free, total = dev.mem_get_info()
    return {
        "allocated_gib": round(dev.memory_allocated() / 2**30, 2),
        "reserved_gib": round(dev.memory_reserved() / 2**30, 2),
        "device_free_gib": round(free / 2**30, 2),
        "device_total_gib": round(total / 2**30, 2),
    }


def _binding_class():
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
    from rl_engine.validation.models import h3_image_trajectory as ht

    class FlowGRPOImageBinding(io.H3ImageOmniBinding):
        """#884's binding plus the record of an SDE-window step (the update is the CPS transition's)."""

        def record_sde_step(self, rows_after: torch.Tensor) -> None:
            req = self._request()
            step = len(req.records)
            if req.calls != list(range(step + 1)) or req.velocity is None:
                raise io.BindingRefused(f"SDE step {step} without its DiT call (calls {req.calls})")
            sigma, sigma_next = req.sampler.sigma_pair(step, rows_after.device)
            unique, indices = req.plan[step]
            req.records.append(
                ht._step_record(
                    step, (sigma, sigma_next), unique, indices, req.velocity, rows_after[None], req.num_reference_rows
                )
            )
            req.velocity = None
            # the sampler counts the steps it ran; the CPS transition ran this one
            if req.sampler.step_index != step:
                raise io.BindingRefused(f"the sampler is at step {req.sampler.step_index}, the loop at {step}")
            req.sampler.step_index += 1

    return FlowGRPOImageBinding


class LoRADenoiser:
    """The binding's ``denoiser``: the sharded strict grid with the synced LoRA, under ``no_grad``."""

    def __init__(self, model) -> None:
        self.model = model
        self.lora: list[dict[str, Any]] | None = None
        self.lora_version: int | None = None
        self.bindings = model.bindings

    def readback(self) -> dict[str, Any]:
        out = self.model.readback()
        out["lora_version"] = self.lora_version
        return out

    def __call__(self, inputs):
        from rl_engine.validation.models import h3_image_parallel as hp

        if self.lora is None:
            raise RuntimeError("no LoRA synced to the strict rollout yet (rlk_h3i_load_lora)")
        with torch.no_grad():
            return self.model(inputs, training=hp.GridTraining(lora=self.lora))


def strict_flowgrpo_denoise(
    pipeline, binding, *, hidden, text_tags, grids, anchors, target_noise, latent_h, latent_w, num_steps
):
    """``MiniMaxH3ImageFlowGRPOPipeline._denoise`` (verl-omni 197444136) on the strict pieces.

    The control flow, the SDE window draw, the generator and the trajectory fields are the
    recipe's; the DiT call is bound, the deterministic update is ``binding.euler_step`` and the
    window update is :func:`common.strict_sample_h3_transition`.
    """

    from verl_omni.pipelines.minimax_h3_flow_grpo.common import configure_flow_scheduler
    from verl_omni.pipelines.minimax_h3_image_flow_grpo import vllm_omni_rollout_adapter as adapter
    from verl_omni.pipelines.minimax_h3_image_flow_grpo.common import image_latent_meta
    from verl_omni.pipelines.request_batch import sample_per_sample_sde_windows
    from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

    native = adapter.pipeline_minimax_h3_image
    sampling = pipeline._sampling
    extra = (sampling.extra_args or {}) if sampling is not None else {}
    stochastic = sampling is not None and float(extra.get("noise_level", getattr(sampling, "noise_level", 0.0))) != 0
    if grids or anchors.numel():
        raise ValueError("The H3 Image FlowGRPO training recipe expects text-to-image prompts.")

    def option(key, default=None):
        return extra.get(key, getattr(sampling, key, default))

    sigmas = native.minimax_h3_image_run_sigmas(pipeline.pdd_sigmas)
    sigma_values = torch.tensor(sigmas, dtype=torch.float32, device=pipeline.device)
    deltas = sigma_values[:-1] - sigma_values[1:]
    start = end = 0
    if stochastic:
        scheduler = FlowMatchSDEDiscreteScheduler()
        configure_flow_scheduler(scheduler, sigmas, pipeline.device)
        size = option("sde_window_size")
        bounds = option("sde_window_range") or (0, num_steps - 1)
        size = bounds[1] - bounds[0] if size is None else size
        if not (0 <= bounds[0] < bounds[1] <= num_steps - 1 and 0 < size <= bounds[1] - bounds[0]):
            raise ValueError("H3 Image training windows must exclude the terminal transition to sigma zero.")
        if not option("sde_contiguous", True):
            raise ValueError("H3 Image supports contiguous SDE windows.")
        window_seed = option("sde_window_seed", 42) + max(int(option("global_steps", 1)) - 1, 0)
        [(start, end)] = sample_per_sample_sde_windows(
            sde_window_size=size,
            sde_window_range=bounds,
            num_timesteps=num_steps,
            batch_size=1,
            generator=torch.Generator().manual_seed(window_seed),
            device="cpu",
        )
        generator = torch.Generator(device=pipeline.device).manual_seed(sampling.seed + 1)
    used = len(hidden) + len(target_noise)
    packed = native.minimax_h3_packed_sequence_ref2va_blocks(
        text_len=len(hidden),
        latent_t=1,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_t=0,
        ref_blocks=[],
        seq_len=native._image_packed_seq_len(used),
    )
    tags = packed["token_tags"].clone()
    tags[packed["text_pos"].view(-1)] = text_tags
    branch = native.MiniMaxH3DenoiseBranch(
        packed=packed, text_embeddings=hidden, token_tags=tags, device=pipeline.device
    )
    branch.prepare_rope_table(pipeline.transformer)
    rows = target_noise.to(pipeline.device)
    audio = rows.new_empty((0, native.MINIMAX_H3_AUDIO_ROW_WIDTH))
    current, scores, digests = [], [], {name: [] for name in common.DIGEST_FIELDS}
    window_end = None
    for k in range(num_steps):
        native.check_request_cancellation()
        t = 1.0 - sigmas[k]
        kwargs = branch.forward_kwargs(
            video_rows=rows,
            audio_rows=audio,
            t_video=t,
            t_audio=t,
            imgvid_cond_timestep=native.MINIMAX_H3_IMGVID_COND_TIMESTEP,
            audio_ref_cond_timestep=1.0,
        )
        kwargs["skip_mask_out_condition"] = True
        velocity, _ = pipeline.transformer(pdd_step=k, **kwargs)
        if start <= k < end:
            sample, score, mean, *_ = common.strict_sample_h3_transition(
                scheduler,
                rows.unsqueeze(0),
                velocity.unsqueeze(0),
                k,
                noise_level=option("noise_level"),
                sde_type=option("sde_type"),
                generator=generator,
            )
            digests[common.INPUT_DIGEST_FIELD].append(common.exact_digest(rows))
            digests[common.VELOCITY_DIGEST_FIELD].append(common.exact_digest(velocity))
            digests[common.MEAN_DIGEST_FIELD].append(common.exact_digest(mean[0]))
            current.append(rows)
            rows = sample[0].contiguous()
            window_end = rows
            scores.append(score)
            binding.record_sde_step(rows)
        else:
            # in place on a copy: ``rows`` may be the window's last sample, kept in the trajectory
            rows = rows.clone()
            binding.euler_step(rows, velocity, 0, deltas[k])

    if stochastic:
        pipeline._trajectory = dict(
            trajectory_latents=torch.stack([*current, window_end]).unsqueeze(0),
            trajectory_log_probs=torch.stack(scores, dim=1),
            trajectory_timesteps=scheduler.timesteps[start:end].unsqueeze(0),
            prompt_embeddings={
                "prompt_embeds": hidden.unsqueeze(0),
                "prompt_embeds_mask": torch.ones(1, len(hidden), dtype=torch.long),
            },
            rl={
                "pdd_step_indices": torch.arange(start, end).unsqueeze(0),
                "pdd_step_sigmas": torch.tensor(sigmas[start:end]).unsqueeze(0),
                "latent_meta": image_latent_meta(len(rows), latent_h, latent_w),
                "prompt_token_tags": text_tags.unsqueeze(0),
                **{name: torch.stack(values).unsqueeze(0) for name, values in digests.items()},
            },
        )
    pipeline._final_rows = rows
    return rows


def _check_pipeline(pipeline: Any) -> list[str]:
    """#884's ``check_engine_pipeline`` for the recipe's subclass of vLLM-Omni's image pipeline."""

    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
    from rl_engine.models.minimax_h3_image import pdd_head as ph
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

    from verl_omni.pipelines.minimax_h3_image_flow_grpo.vllm_omni_rollout_adapter import (
        MiniMaxH3ImageFlowGRPOPipeline,
    )

    reasons = []
    if not isinstance(pipeline, MiniMaxH3ImageFlowGRPOPipeline) or not isinstance(pipeline, MiniMaxH3ImagePipeline):
        return [f"{type(pipeline).__name__} is not the recipe's MiniMaxH3ImageFlowGRPOPipeline"]
    transformer = getattr(pipeline, "transformer", None)
    if type(transformer).__name__ != io.TRANSFORMER_CLASS:
        reasons.append(f"{type(transformer).__name__} is not {io.TRANSFORMER_CLASS}")
    elif "forward" in transformer.__dict__:
        reasons.append("the DiT forward is already replaced on the instance")
    if "_denoise" in pipeline.__dict__:
        reasons.append("the pipeline's _denoise is already replaced on the instance")
    if int(getattr(pipeline, "num_steps", -1)) != ph.NUM_HEADS:
        reasons.append(f"the release lists {getattr(pipeline, 'num_steps', None)} PDD steps")
    return reasons


class RLKernelH3ImageOmniWorkerExtension(vLLMOmniColocateWorkerExtension):
    """verl-omni's colocate extension + the strict H3-Image binding (every method on every TP rank)."""

    _rlk_h3i: dict[str, Any] | None = None

    def _rlk_pipeline(self):
        runner = getattr(self, "model_runner", None)
        pipeline = getattr(runner, "pipeline", None)
        if pipeline is None or getattr(pipeline, "transformer", None) is None:
            raise RuntimeError("no loaded diffusion pipeline with a transformer on this worker")
        return pipeline

    def rlk_h3i_info(self) -> list[dict[str, Any]]:
        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk

        def info():
            _, rank, world = wk._world()
            return {
                "extension": EXTENSION_QUALNAME,
                "is_rl_kernel_extension": isinstance(self, RLKernelH3ImageOmniWorkerExtension),
                "tp": world,
                "tp_rank": rank,
                "strict_mode": common.strict_mode(),
                "transition_contract": common.transition_contract(),
                "bound": self._rlk_h3i is not None,
            }

        return wk._all_ranks(lambda _self: info())(self)

    def rlk_h3i_install(
        self,
        transformer_dir: str,
        *,
        attention: str = "fa4",
        lora_gemm: str = "ieee",
        max_rows: int = 4096,
    ) -> list[dict[str, Any]]:
        """Check, free the engine DiT, load this rank's shards, bind the loop (every rank, or none)."""

        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
        from rl_engine.integrations.engines.rollout.vllm import h3_omni_model as om
        from rl_engine.models.minimax_h3_image import pdd_head as ph
        from rl_engine.validation.models import h3_image_parallel as hp
        from rl_engine.validation.models import h3_tp

        from verl_omni.integrations.rl_kernel_h3_image import strict_model as sm

        _, rank, world = wk._world()
        pipeline = self._rlk_pipeline()
        od_config = getattr(self, "od_config", None) or getattr(pipeline, "od_config", None)
        held: dict[str, Any] = {}

        def check() -> None:
            if not common.strict_mode():
                raise RuntimeError(f"{common.MODE_ENV} is not 'strict' in the rollout worker")
            if self._rlk_h3i is not None:
                raise RuntimeError("the H3-Image loop is already bound on this worker")
            reasons = _check_pipeline(pipeline)
            if od_config is not None:
                reasons += io.check_engine_config(od_config, world=world)
            reasons += om.check_process_world(world)
            if not os.path.isdir(transformer_dir):
                reasons.append(f"transformer_dir {transformer_dir} is not a directory")
            if attention not in wk.ROLLOUT_ATTENTIONS:
                reasons.append(f"attention {attention!r} is not one of {wk.ROLLOUT_ATTENTIONS}")
            if reasons:
                raise RuntimeError("cannot bind the H3-Image rollout: " + "; ".join(reasons))
            if attention == "fa4":
                from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention

                fa4_attention.core()

        _, failed = wk._gather(wk._run(check))
        if failed:
            raise RuntimeError(f"rlk_h3i_install refused on ranks {failed}; no rank changed")

        def release() -> int:
            transformer = pipeline.transformer
            held["fused"] = io._fused_heads(transformer)
            held["released"] = io.release_engine_dit(transformer)
            # With sleep mode the engine DiT lives in vLLM's CuMem "weights" pool, which
            # empty_cache does not return: give those segments back before the strict load.
            held["pool_returned"] = om.return_released_pool_memory()
            get_torch_device().empty_cache()
            return {"released": held["released"], "pool_returned": held["pool_returned"], **_mem()}

        released, failed = wk._gather(wk._run(release))
        if failed:
            raise RuntimeError(f"rlk_h3i_install could not release the engine DiT on ranks {failed}; restart")

        def load() -> dict[str, Any]:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            device = torch.device(get_device_name(), get_torch_device().current_device())
            strict, shards, adaln = sm.load_sharded_strict(transformer_dir, world, rank, device)
            engine_heads = ph.from_fused(held["fused"], sealed=strict.heads.sealed)
            if engine_heads.artifact()["sha256"] != strict.heads.artifact()["sha256"]:
                raise RuntimeError("the engine's fused PDD heads are not the checkpoint's heads")
            grid = h3_tp.make_grid(
                world,
                1,
                attention=attention,
                cp_mode="ulysses",
                max_size_bytes=hp.collective_bytes(1, [max_rows]),
                lora_gemm=lora_gemm,
            )
            model = sm.make_sharded_parallel(strict, grid, shards, adaln)
            binding = _binding_class()(LoRADenoiser(model), strict.heads, wk.triton_sampler, mode="strict")
            held["binding"] = binding
            held["heads_sha256"] = strict.heads.artifact()["sha256"]
            return _mem()

        loaded, failed = wk._gather(wk._run(load))
        if failed:
            raise RuntimeError(
                f"rlk_h3i_install failed on ranks {failed}; the engine DiT is released: restart "
                f"(after the release: {released})"
            )

        def bind() -> dict[str, Any]:
            binding = held["binding"]
            transformer = pipeline.transformer
            original = functools.partial(strict_flowgrpo_denoise, pipeline, binding)

            def denoise(**kw: Any) -> torch.Tensor:
                return binding.denoise(original, **kw)

            pipeline._denoise = denoise
            transformer.forward = binding.forward
            self._rlk_h3i = {
                "binding": binding,
                "rank": rank,
                "world": world,
                "released_bytes": held["released"],
                "heads_sha256": held["heads_sha256"],
                "attention": attention,
                "lora_gemm": lora_gemm,
                "contract": io.CONTRACT,
                "transition_contract": common.transition_contract(),
            }
            get_torch_device().empty_cache()
            info = {k: v for k, v in self._rlk_h3i.items() if k != "binding"}
            info["pool_returned_bytes"] = held["pool_returned"]
            info.update(_mem())
            return info

        results, failed = wk._gather(wk._run(bind))
        if failed:
            raise RuntimeError(f"rlk_h3i_install failed to bind on ranks {failed}; restart")
        for info, rel, load in zip(results, released, loaded, strict=False):
            if isinstance(info, dict):
                info["after_release"], info["after_load"] = rel, load
        return results

    def rlk_h3i_load_lora(self, path: str, scale: float, version: int) -> list[dict[str, Any]]:
        """Load the actor's whole LoRA (BF16) from ``path`` and keep this TP rank's shards."""

        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk

        from verl_omni.integrations.rl_kernel_h3_image import strict_model as sm

        def load() -> dict[str, Any]:
            if self._rlk_h3i is None:
                raise RuntimeError("rlk_h3i_install first")
            _, rank, world = wk._world()
            full = torch.load(path, map_location="cpu", weights_only=True)
            mine = sm.shard_full_lora(full, world, rank)
            digest = sm.lora_digests(mine)
            device = torch.device(get_device_name(), get_torch_device().current_device())
            on_device = [{t: {p: v.to(device) for p, v in parts.items()} for t, parts in b.items()} for b in mine]
            denoiser = self._rlk_h3i["binding"].denoiser
            denoiser.lora = sm.grid_lora(on_device, scale)
            denoiser.lora_version = int(version)
            requests = self._rlk_h3i["binding"].requests
            if len(requests) > KEEP_REQUESTS:
                del requests[: len(requests) - KEEP_REQUESTS]
            return {"rank": rank, "digest": digest, "version": int(version)}

        return wk._all_ranks(lambda _self: load())(self)

    def rlk_h3i_report(self) -> list[dict[str, Any]]:
        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk

        def report() -> dict[str, Any]:
            if self._rlk_h3i is None:
                return {"bound": False}
            binding = self._rlk_h3i["binding"]
            reqs = binding.requests
            return {
                "bound": True,
                **{k: v for k, v in self._rlk_h3i.items() if k != "binding"},
                "requests_kept": len(reqs),
                "six_in_order": all(r.calls == list(range(6)) for r in reqs),
                "engine_rows_mismatches": sum(len(r.mismatches) for r in reqs),
                "grid": binding.denoiser.readback(),
                "max_allocated_gib": round(get_torch_device().max_memory_allocated() / 2**30, 2),
            }

        return wk._all_ranks(lambda _self: report())(self)

    def update_weights_from_ipc(self, *args: Any, **kwargs: Any):
        if self._rlk_h3i is not None:
            raise RuntimeError(
                "the RL-Kernel H3-Image binding is installed on this worker: the stock LoRA sync would not "
                "reach the bound model; use rlk_h3i_load_lora"
            )
        return super().update_weights_from_ipc(*args, **kwargs)
