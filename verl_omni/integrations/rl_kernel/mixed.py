# SPDX-License-Identifier: Apache-2.0
"""G7 mixed arms: one side RL-Kernel, the other stock (localizes a train/rollout mismatch).

``RL_KERNEL_H3_ARM`` (with ``RL_KERNEL_H3_MODE=strict``) picks the arm:

* ``rr`` (default): RL-Kernel actor grid + RL-Kernel rollout binding (the G6 R/R arm);
* ``rp``: RL-Kernel actor grid (``rl_kernel_h3`` engine, strict transition) + the stock vLLM-Omni
  rollout (its own DiT, vLLM LoRA layers, the upstream transition). The grid's LoRA reaches the
  rollout through the stock adapter sync: :func:`peft_tensors_from_grid_files` rebuilds the whole
  LoRA in peft's Diffusers names from the grid's export files. The rollout still records the
  ``rlk_h3_*`` step digests (strict mode), so the grid's replay reports how many differ;
* ``pr``: the stock FSDP2 actor (peft, upstream transition) + the RL-Kernel rollout binding
  (strict transition). :class:`PeftShardExporter` cuts the actor's whole peft LoRA into the
  binding's shard files, so the R/R sync hook (``sync_hook.py``) feeds the binding unchanged.

Only data movement and renames happen here; every converted tensor is checked against the
sender's digests (``tensor_digests``) or re-cut and compared byte for byte.
"""

from __future__ import annotations

import os
import re
from typing import Any

import torch

ARM_ENV = "RL_KERNEL_H3_ARM"
ARMS = ("rr", "rp", "pr")
# The H3 block / token-refiner LoRA targets, as RL-Kernel keys them (h3_lora.SHAPES) and in the
# Diffusers module names peft uses; "col" targets cut B by rows, "row" targets cut A by columns.
TARGET_KIND = {
    "attn.to_q": "col",
    "attn.to_k": "col",
    "attn.to_v": "col",
    "attn.to_out.0": "row",
    "ff.net.0.proj": "col",
    "ff.net.2": "row",
}
FF_FUSED = "ff.net.0.proj"  # B rows are Diffusers' [hidden (up), gate]; RL-Kernel cuts each half
BLOCK_PREFIX = "transformer.transformer_blocks."
REFINER_PREFIX = "transformer.token_refiner.refiner_blocks."
PEFT_CONTRACT = "verl-omni-peft-shards-v1"
_NAME = re.compile(
    r"(?:^|\.)(?P<kind>transformer_blocks|token_refiner\.refiner_blocks)\.(?P<index>\d+)\."
    r"(?P<target>.+)\.lora_(?P<part>[AB])\.weight$"
)


def arm() -> str:
    value = os.environ.get(ARM_ENV, "rr") or "rr"
    if value not in ARMS:
        raise ValueError(f"{ARM_ENV}={value!r} is not one of {ARMS}")
    return value


# --- R/P: grid export files -> whole LoRA in peft names ------------------------------------------


def _same(tensors: list[torch.Tensor], what: str) -> torch.Tensor:
    first = tensors[0]
    for r, t in enumerate(tensors[1:], 1):
        if t.dtype != first.dtype or t.shape != first.shape or not torch.equal(t, first):
            raise ValueError(f"{what}: TP rank {r} holds another tensor than rank 0 (replicated part)")
    return first


def unshard_target(target: str, parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """``{"A", "B"}`` of one target from every TP rank's cut (``parallel_lora.shard_lora``, contiguous)."""

    if TARGET_KIND[target] == "row":
        return {"A": torch.cat([p["A"] for p in parts], dim=1), "B": _same([p["B"] for p in parts], f"{target}.B")}
    a = _same([p["A"] for p in parts], f"{target}.A")
    if target == FF_FUSED:
        hidden = torch.cat([p["B.hidden"] for p in parts], dim=0)
        gate = torch.cat([p["B.gate"] for p in parts], dim=0)
        return {"A": a, "B": torch.cat([hidden, gate], dim=0)}
    return {"A": a, "B": torch.cat([p["B"] for p in parts], dim=0)}


def cut_target(target: str, a: torch.Tensor, b: torch.Tensor, tp: int, rank: int) -> dict[str, torch.Tensor]:
    """``parallel_lora.shard_lora``'s cut (contiguous rows / columns), without importing RL-Kernel."""

    def rows(t: torch.Tensor) -> torch.Tensor:
        n = t.shape[0]
        if n % tp:
            raise ValueError(f"{target}: {n} rows do not split over tp={tp}")
        return t.narrow(0, rank * n // tp, n // tp).contiguous()

    if TARGET_KIND[target] == "row":
        k = a.shape[1]
        if k % tp:
            raise ValueError(f"{target}: {k} columns do not split over tp={tp}")
        return {"A": a.narrow(1, rank * k // tp, k // tp).contiguous(), "B": b.contiguous()}
    if target == FF_FUSED:
        half = b.shape[0] // 2
        return {"A": a.contiguous(), "B.hidden": rows(b[:half]), "B.gate": rows(b[half:])}
    return {"A": a.contiguous(), "B": rows(b)}


def peft_tensors_from_grid_files(states: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """The whole LoRA of one replica's export files (``states[r]`` = ``cp<k>/rank<r>.pt``) in peft's
    Diffusers names (``transformer.transformer_blocks.<i>.<target>.lora_{A,B}.weight``, the
    refiner's under ``transformer.token_refiner.refiner_blocks.<j>``), which vLLM-Omni's
    ``map_lora_tensors`` reads. Each rebuilt target is cut again and must equal every rank's file."""

    if not states:
        raise ValueError("no export files")
    tp = len(states)
    for r, state in enumerate(states):
        if int(state["tp"]) != tp or int(state["tp_rank"]) != r:
            raise ValueError(f"file {r} holds (tp {state['tp']}, rank {state['tp_rank']}), expected ({tp}, {r})")
        if "first_block" in state:
            raise ValueError("pipeline-stage export files are not supported by the R/P sync")
    if len({float(s["scale"]) for s in states}) != 1:
        raise ValueError("the export files carry different LoRA scales")
    n_blocks = {len(s["shards"]) for s in states}
    if len(n_blocks) != 1:
        raise ValueError(f"the export files hold different block counts: {sorted(n_blocks)}")
    out: dict[str, torch.Tensor] = {}
    for index in range(n_blocks.pop()):
        targets = set(states[0]["shards"][index])
        if targets != set(TARGET_KIND):
            raise ValueError(f"block {index}: targets {sorted(targets)} != {sorted(TARGET_KIND)}")
        for target in TARGET_KIND:
            parts = [s["shards"][index][target] for s in states]
            whole = unshard_target(target, parts)
            for r, part in enumerate(parts):
                again = cut_target(target, whole["A"], whole["B"], tp, r)
                if set(again) != set(part) or any(not torch.equal(again[p], part[p]) for p in part):
                    raise ValueError(f"block {index} {target}: the rebuilt LoRA does not re-cut to rank {r}'s file")
            out[f"{BLOCK_PREFIX}{index}.{target}.lora_A.weight"] = whole["A"]
            out[f"{BLOCK_PREFIX}{index}.{target}.lora_B.weight"] = whole["B"]
    refiners = [s.get("refiner") or [] for s in states]
    for index in range(len(refiners[0])):
        for target in TARGET_KIND:
            for part in ("A", "B"):
                t = _same([ref[index][target][part] for ref in refiners], f"refiner {index} {target}.{part}")
                out[f"{REFINER_PREFIX}{index}.{target}.lora_{part}.weight"] = t
    return out


# --- P/R: whole peft LoRA -> the binding's shard file ---------------------------------------------


def parse_peft_tensors(tensors: dict[str, torch.Tensor]) -> tuple[list[dict], list[dict]]:
    """``(blocks, refiners)``: ``[{target: {"A", "B"}}]`` by index from peft names (any prefix)."""

    blocks: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
    refiners: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
    for name, tensor in tensors.items():
        m = _NAME.search(name)
        if m is None or m["target"] not in TARGET_KIND:
            raise ValueError(f"not an H3 block / token-refiner LoRA tensor: {name}")
        held = blocks if m["kind"] == "transformer_blocks" else refiners
        parts = held.setdefault(int(m["index"]), {}).setdefault(m["target"], {})
        if m["part"] in parts:
            raise ValueError(f"{name}: LoRA {m['part']} seen twice")
        parts[m["part"]] = tensor

    def ordered(held: dict[int, dict], what: str) -> list[dict]:
        if sorted(held) != list(range(len(held))):
            raise ValueError(f"{what} indices {sorted(held)} are not 0..{len(held) - 1}")
        for index, by_target in held.items():
            if set(by_target) != set(TARGET_KIND) or any(set(p) != {"A", "B"} for p in by_target.values()):
                raise ValueError(f"{what} {index}: incomplete LoRA {sorted(by_target)}")
        return [held[i] for i in range(len(held))]

    return ordered(blocks, "block"), ordered(refiners, "refiner")


def rl_kernel_state_from_peft(
    tensors: dict[str, torch.Tensor], tp: int, tp_rank: int, scale: float, *, dtype: torch.dtype = torch.bfloat16
) -> dict[str, Any]:
    """The binding's file for rollout TP rank ``tp_rank`` (``H3GridActor.lora_state`` format): block
    shards cut like ``parallel_lora.shard_lora``, the refiner LoRA whole, the sender digests
    (``h3_omni_model.tensor_digests``) and ``scale``. Tensors are rounded to ``dtype`` (BF16, what
    the stock rollout's vLLM LoRA layers hold) on the CPU."""

    from rl_engine.integrations.engines.rollout.vllm.h3_omni_model import tensor_digests

    def cpu(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to("cpu").to(dtype).contiguous()

    blocks, refiners = parse_peft_tensors(tensors)
    shards = [
        {t: cut_target(t, cpu(p["A"]), cpu(p["B"]), tp, tp_rank) for t, p in by_target.items()} for by_target in blocks
    ]
    refiner = [{t: {k: cpu(v) for k, v in p.items()} for t, p in by_target.items()} for by_target in refiners]
    named: dict[str, torch.Tensor] = {}
    for index, by_target in enumerate(shards):
        for target, parts in by_target.items():
            for part, t in parts.items():
                named[f"{index}.{target}.{part}"] = t
    for index, by_target in enumerate(refiner):
        for target, parts in by_target.items():
            for part, t in parts.items():
                named[f"refiner.{index}.{target}.{part}"] = t
    state: dict[str, Any] = {
        "tp": tp,
        "tp_rank": tp_rank,
        "shards": shards,
        "digests": dict(zip(named, tensor_digests(list(named.values())), strict=False)),
        "scale": float(scale),
    }
    if refiner:
        state["refiner"] = refiner
    return state


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value in (None, "") else value.lower() in ("1", "true", "yes")


class PeftShardExporter:
    """The P/R stand-in for the grid engine's sync interface around the stock FSDP engine.

    ``rl_kernel_capabilities`` places this actor rank at the rollout TP rank it shares a GPU with
    (the rollout's own ``replica_rank`` / ``rollout_rank``); ``rl_kernel_export_lora`` gathers the
    whole peft LoRA (the stock export, a collective over the actor ranks) and writes this rank's
    cut to ``<dir>/cp<replica>/rank<r>.pt``. The binding's options come from the environment
    (``RL_KERNEL_H3_PR_ATTENTION`` fa4, ``RL_KERNEL_H3_PR_LORA_GEMM`` fast,
    ``RL_KERNEL_H3_PR_STRICT_BOUNDARIES`` 0), the R/R arm's final stack by default.
    """

    contract = PEFT_CONTRACT

    def __init__(self, worker: Any):
        from verl_omni.integrations.rl_kernel.engine.h3_engine import _transformer_dir

        self.worker = worker
        self.engine = worker.actor.engine
        model_config = worker.config.model
        self.scale = float(model_config.lora_alpha) / float(model_config.lora_rank)
        self.tp = int(worker.config.rollout.tensor_model_parallel_size)
        self.tp_rank = int(worker.rollout.rollout_rank)
        self.replica = int(worker.rollout.replica_rank)
        self.replicas = int(os.environ.get("RL_KERNEL_H3_PR_REPLICAS", "0")) or None
        self.transformer_dir = _transformer_dir(model_config)
        self.source_dtypes: set[str] = set()

    def rl_kernel_capabilities(self) -> dict[str, Any]:
        import torch.distributed as dist

        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else self.tp
        return {
            "contract": self.contract,
            "tp": self.tp,
            "cp": self.replicas or world // self.tp,
            "tp_rank": self.tp_rank,
            "cp_rank": self.replica,
            "lora_scale": self.scale,
            "strict_boundaries": _env_flag("RL_KERNEL_H3_PR_STRICT_BOUNDARIES", False),
            "attention": os.environ.get("RL_KERNEL_H3_PR_ATTENTION", "fa4"),
            "lora_gemm": os.environ.get("RL_KERNEL_H3_PR_LORA_GEMM", "fast"),
            "transformer_dir": self.transformer_dir,
            "refiner_lora": True,
        }

    def rl_kernel_export_lora(self, directory: str) -> dict[str, Any]:
        worker = self.worker
        per_tensor, _ = self.engine.get_per_tensor_param(
            layered_summon=getattr(worker, "layered_summon", False),
            base_sync_done=True,
            adapter_name=getattr(worker, "rollout_adapter", None),
        )
        tensors = {}
        for name, t in per_tensor:
            self.source_dtypes.add(str(t.dtype))
            tensors[name] = t.detach().to("cpu")
        state = rl_kernel_state_from_peft(tensors, self.tp, self.tp_rank, self.scale)
        folder = os.path.join(directory, f"cp{self.replica}")
        path = os.path.join(folder, f"rank{self.tp_rank}.pt")
        os.makedirs(folder, exist_ok=True)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)
        return {
            "rollout_source": os.path.join(folder, "rank{rank}.pt"),
            "scale": self.scale,
            "digests": state["digests"],
            "path": path,
            "source_dtypes": sorted(self.source_dtypes),
        }
