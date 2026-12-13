# SPDX-License-Identifier: Apache-2.0
"""RL-Kernel's strict MiniMax-H3-Image transformer with this TP rank's weight shards only.

RL-Kernel's own loaders (``h3_image_omni_worker.load_strict``) put the whole release DiT on every
rank (about 66 GB in BF16) and the grid cuts each rank's shard per call. The R/R arm runs the
rollout (DiT TP2) and the actor (TP4) on the same four GPUs under the H100 memory limits (93 GiB
free per GPU), so here every rank holds only:

* its shards of the seven projections of each block (Q, K, V, O, FFN hidden / gate, FFN down), cut
  with ``h3_sharded_load.cut_shard`` straight from the safetensors slices (the bounds of
  ``parallel.shard_rows`` / ``shard_cols``) and handed to ``h3_tp.run_tp_block_rows(shards=...)``,
  which gives the same bytes as cutting the full weight ("The two give the same bytes");
* the replicated parameters (boundary, norms, PDD heads) whole, in the release's dtypes (FP32 for
  ``proj_in``, ``time_embedder`` and ``pdd_proj_out``, as Diffusers' ``_keep_in_fp32_modules``);
* no AdaLN projection on the GPU (13.0 B parameters, 40 % of the blocks): its rank shard stays in
  host memory and :class:`ShardedAdaLNTables` computes each block's AdaLN table once per set of
  timesteps (``h3_tp.block_adaln_table`` with the shard moved to the GPU for that call) and hands
  the tables to the blocks, as RL-Kernel's own ``_AdaLNMemo`` does on one TP rank. A table depends
  only on the timesteps and on frozen weights, so the bytes do not change.

:class:`ShardedParallelImageTransformer` is ``h3_image_parallel.ParallelImageTransformer`` with
its training forward passing those shards; the rollout and the actor both call it with
``GridTraining`` (the rollout under ``no_grad``), so both run one function, and every TP size gives
the canonical grid's bytes (``ws2_image_pdd_cp``, ``h3_image_lora_gradient_gate``).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict, defaultdict
from typing import Any

import torch

# block leaf suffix -> [(shard key, cut kind)]; the cut kinds of h3_sharded_load.cut_shard
SHARDED_LEAVES = {
    "attn.to_q.weight": [("attn.to_q.weight", "rows")],
    "attn.to_k.weight": [("attn.to_k.weight", "rows")],
    "attn.to_v.weight": [("attn.to_v.weight", "rows")],
    "attn.to_out.0.weight": [("attn.to_out.0.weight", "cols")],
    "ff.net.0.proj.weight": [("ff.hidden", "rows_first_half"), ("ff.gate", "rows_second_half")],
    "ff.net.2.weight": [("ff.net.2.weight", "cols")],
}
ADALN_LEAVES = ("adaln_proj.linear.weight", "adaln_proj.linear.bias")
BLOCK_PREFIX = "transformer_blocks."
TABLE_ENTRIES = 8  # timestep sets kept: the six PDD steps and two to spare


def _keep_fp32(name: str, keep: list[str]) -> bool:
    return any(name == k or name.startswith(k + ".") for k in keep)


def _checkpoint_index(transformer_dir: str) -> dict[str, str]:
    path = os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(path):
        with open(path) as f:
            return dict(json.load(f)["weight_map"])
    single = os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors")
    from safetensors import safe_open

    with safe_open(single, "pt") as f:
        return {name: os.path.basename(single) for name in f.keys()}


def load_sharded_strict(transformer_dir: str, tp: int, tp_rank: int, device: torch.device):
    """``(strict, shards, adaln_host)`` for TP rank ``tp_rank`` of ``tp``.

    ``strict`` is a ``StrictImageTransformer`` whose block projection and AdaLN entries are ``meta``
    placeholders of the full shapes (never read: the shards are passed to every block call);
    ``shards[i]`` is block ``i``'s ``run_tp_block_rows(shards=...)`` mapping (on ``device``) and
    ``adaln_host[i]`` its AdaLN projection shard ``(weight, bias)`` in host memory.
    """

    from diffusers import MiniMaxH3ImageTransformer2DModel
    from rl_engine.models.minimax_h3_image import pdd_head as ph
    from rl_engine.validation.models import h3_image_step as hs
    from rl_engine.validation.models.h3_sharded_load import cut_shard
    from rl_engine.validation.models.h3_tp import ADALN_BIAS, ADALN_WEIGHT
    from safetensors import safe_open

    config = MiniMaxH3ImageTransformer2DModel.load_config(transformer_dir)
    with torch.device("meta"):
        meta = MiniMaxH3ImageTransformer2DModel.from_config(config)
    expected = {name: tuple(p.shape) for name, p in meta.named_parameters()}
    keep = list(getattr(MiniMaxH3ImageTransformer2DModel, "_keep_in_fp32_modules", None) or [])
    num_layers = int(config["num_layers"])
    index = _checkpoint_index(transformer_dir)
    if set(index) != set(expected):
        missing, extra = sorted(set(expected) - set(index)), sorted(set(index) - set(expected))
        raise RuntimeError(f"checkpoint names differ from the model's: missing {missing[:4]}, extra {extra[:4]}")

    by_file: dict[str, list[str]] = defaultdict(list)
    for name, file in index.items():
        by_file[file].append(name)
    weights: dict[str, torch.Tensor] = {}
    shards: list[dict[str, torch.Tensor]] = [{} for _ in range(num_layers)]
    adaln: list[dict[str, torch.Tensor]] = [{} for _ in range(num_layers)]
    for file in sorted(by_file):
        with safe_open(os.path.join(transformer_dir, file), "pt", device="cpu") as f:
            for name in sorted(by_file[file]):
                view = f.get_slice(name)
                shape = tuple(view.get_shape())
                if shape != expected[name]:
                    raise RuntimeError(f"{name}: checkpoint shape {shape} != model shape {expected[name]}")
                dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[view.get_dtype()]
                want = torch.float32 if _keep_fp32(name, keep) else torch.bfloat16
                if dtype != want:
                    raise RuntimeError(f"{name}: checkpoint dtype {dtype} is not the loaded dtype {want}")
                leaf = None
                if name.startswith(BLOCK_PREFIX):
                    block, leaf = name[len(BLOCK_PREFIX) :].split(".", 1)
                    block = int(block)
                if leaf in SHARDED_LEAVES:
                    for key, how in SHARDED_LEAVES[leaf]:
                        shards[block][key] = cut_shard(view, shape, how, tp, tp_rank).to(device).contiguous()
                    weights[name] = torch.empty(shape, dtype=dtype, device="meta")
                elif leaf in ADALN_LEAVES:
                    key = ADALN_WEIGHT if leaf.endswith("weight") else ADALN_BIAS
                    adaln[block][key] = cut_shard(view, shape, "adaln_rows", tp, tp_rank).contiguous()
                    weights[name] = torch.empty(shape, dtype=dtype, device="meta")
                else:
                    weights[name] = f.get_tensor(name).to(device)
    del meta
    heads = ph.from_diffusers(weights)
    strict = hs.StrictImageTransformer(weights, heads, num_layers=num_layers, require_attention_row=True)
    for i in range(num_layers):
        if len(shards[i]) != 7 or len(adaln[i]) != 2:
            raise RuntimeError(f"block {i}: {sorted(shards[i])} / {sorted(adaln[i])}")
    return strict, shards, adaln


class ShardedAdaLNTables:
    """Per set of timesteps, the 50 blocks' AdaLN tables (``h3_tp.block_adaln_table``), computed once.

    Keyed by the step's distinct timesteps (FP32 bytes); the time embedding is checked against the
    one the entry was made from, so a different ``temb`` for the same key refuses. On a TP grid the
    table is a collective: every rank sees the same inputs, so every rank misses together.
    """

    def __init__(self, strict, grid, adaln_host: list[dict[str, torch.Tensor]]):
        self.strict, self.grid, self.adaln_host = strict, grid, adaln_host
        self.entries: OrderedDict[tuple, tuple[torch.Tensor, list]] = OrderedDict()
        self.hits = self.misses = 0

    def tables(self, inputs, temb: torch.Tensor) -> list:
        from rl_engine.validation.models import h3_tp

        steps = inputs.unique_timesteps.detach().to("cpu", torch.float32).contiguous()
        key = (steps.numpy().tobytes(), tuple(steps.shape))
        entry = self.entries.get(key)
        if entry is not None:
            seen, tables = entry
            if seen.shape != temb.shape or not torch.equal(seen, temb.detach()):
                raise RuntimeError("the time embedding of a known set of timesteps changed")
            self.entries.move_to_end(key)
            self.hits += 1
            return tables
        device = temb.device
        out = []
        with torch.no_grad():
            for i, block in enumerate(self.strict._block_weights):
                on_device = {k: v.to(device, non_blocking=False) for k, v in self.adaln_host[i].items()}
                out.append(h3_tp.block_adaln_table(block, temb, self.strict.ops, self.grid, on_device))
                del on_device
        self.entries[key] = (temb.detach().clone(), out)
        while len(self.entries) > TABLE_ENTRIES:
            self.entries.popitem(last=False)
        self.misses += 1
        return out

    def readback(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "entries": len(self.entries), "bypassed": 0}


def make_sharded_parallel(strict, grid, shards, adaln_host):
    """:class:`ShardedParallelImageTransformer` (the class is built on first use: RL-Kernel is lazy)."""

    from rl_engine.validation.models import h3_image_parallel as hp
    from rl_engine.validation.models import h3_parallel_model as pm
    from rl_engine.validation.models import h3_tp

    og, ph, geo, par = hp.og, hp.ph, hp.geo, hp.par

    class ShardedParallelImageTransformer(hp.ParallelImageTransformer):
        """``ParallelImageTransformer`` whose blocks run on stored shards (training forward only)."""

        def __init__(self):
            super().__init__(strict, grid)
            self.shards = shards
            self.adaln_memo = ShardedAdaLNTables(strict, grid, adaln_host)

        def forward(self, inputs, *, trace=None, training=None):
            if training is None:
                raise RuntimeError("the sharded strict transformer runs GridTraining calls only")
            return self._train_forward(inputs, training, trace)

        __call__ = forward

        def _block_shards(self, index):
            # hp.ParallelImageTransformer.forward_batch (RL-Kernel feat/h3-image-grid-batch) reads the
            # block's weight shards through this hook: the stored ones
            return self.shards[index]

        def _train_forward(self, inputs, training, trace):
            # hp.ParallelImageTransformer._train_forward (RL-Kernel 251c3f79c) with shards=.
            grid, sp, strict_ = self.grid, self.sp, self.strict
            if training.lora is not None and len(training.lora) != strict_.num_layers:
                raise ValueError(f"{len(training.lora)} block LoRAs for {strict_.num_layers} blocks (None for none)")
            has_lora = training.lora is not None and any(b is not None for b in training.lora)
            needs_sink = torch.is_grad_enabled() and (training.train_blocks or has_lora)
            if needs_sink and training.grad_sink is None:
                raise ValueError("block shards and LoRA tensors hand their gradients to a grad_sink")
            if training.train_blocks:
                raise ValueError("the sharded strict transformer trains LoRA only")
            plan = geo.plan(inputs.layout, geo.Topology.of(grid, sp=sp), batch=inputs.batch)
            plan.raise_if_refused(hp.TopologyError)
            self.plan = plan
            s = strict_.stream(inputs, trace)
            length = s.sequence_length
            spans = plan.spans()
            rank = hp._rank(grid)
            shard = grid.seq_shard(length)
            par.require_rows_on_every_rank(shard)
            lo, hi = spans[rank]
            cos, sin = par.coshard(shard, s.rope[0], s.rope[1], dim=0)
            idx = par.coshard(shard, s.adaln, dim=0)[0][lo - shard.lo : hi - shard.lo].contiguous()
            hidden = pm._RowsSlice.apply(s.hidden, spans, rank)
            tables = self.adaln_memo.tables(inputs, s.temb)
            index_checked = hp._index_checked_once(idx)

            def block(index: int, h: torch.Tensor) -> torch.Tensor:
                lora = training.lora[index] if training.lora is not None else None
                leaves: dict[str, torch.Tensor] = {}
                out = h3_tp.run_tp_block_rows(
                    strict_._block_weights[index],
                    h,
                    idx,
                    cos,
                    sin,
                    s.temb,
                    strict_.ops,
                    grid,
                    sp=sp,
                    shard=shard,
                    shards=self.shards[index],
                    leaves=leaves,
                    lora=None if lora is None else lora["tensors"],
                    lora_scale=2.0 if lora is None else float(lora["scale"]),
                    trainable=hp._lora_leaf,
                    table=tables[index],
                    index_checked=index_checked,
                )
                if training.grad_sink is not None:
                    for name, leaf in leaves.items():
                        hp._sink_on_grad(training.grad_sink, index, name, leaf)
                return out

            for index in range(strict_.num_layers):
                if training.checkpoint_blocks:
                    from torch.utils.checkpoint import checkpoint

                    hidden = checkpoint(block, index, hidden, use_reentrant=False)
                else:
                    hidden = block(index, hidden)

            full = pm._RowsGather.apply(hidden, spans, rank, length)
            single = og.RowOwnership.single(length)
            out, bound = strict_.head_rows(full, s.temb, s.timestep_indices, inputs.step, single)
            ph.check_ranks(bound.selection)
            velocity = og.gather(out, s.selection(), single)
            if trace is not None:
                trace.add("velocity", velocity)
                trace.bindings = self.bindings
                trace.head = bound.artifact()
            self.calls += 1
            return velocity

    return ShardedParallelImageTransformer()


# --- LoRA ----------------------------------------------------------------------------------------


def lora_spec(rank: int, alpha: float, seed: int):
    from rl_engine.validation.models import h3_image_lora_gate as gate

    if float(alpha) != int(alpha):
        raise ValueError(f"lora_alpha must be an integer, got {alpha}")
    return gate.TrainSpec(lora=True, lora_rank=int(rank), lora_alpha=int(alpha), lora_seed=int(seed), lora_b_zero=True)


def make_full_lora(spec, num_layers: int) -> list[dict[str, dict[str, torch.Tensor]]]:
    """Every block's whole LoRA, BF16 on the CPU: ``A ~ N(0, 1) / r`` per (seed, block, target), ``B = 0``."""

    from rl_engine.validation.models import h3_image_lora_gate as gate

    return gate.make_lora(spec, num_layers, device="cpu")


def shard_full_lora(full: list[dict], tp: int, tp_rank: int) -> list[dict[str, dict[str, torch.Tensor]]]:
    """This TP rank's tensors of every block (``h3_lora.shard_block_lora``, ``h3-parallel-lora-v2``)."""

    from rl_engine.validation.models import h3_lora

    return [h3_lora.shard_block_lora(block, tp, tp_rank) for block in full]


def assemble_full_lora(per_rank: list[list[dict[str, dict[str, torch.Tensor]]]]) -> list[dict]:
    """The whole LoRA from every TP rank's shards (the inverse of :func:`shard_full_lora`).

    Cut tensors are concatenated in rank order (``A`` of a row-parallel target by columns, ``B``
    of a column-parallel one by rows, ``ff.net.0.proj``'s ``B`` as ``[hidden; gate]``); held-whole
    tensors are taken from rank 0. The caller re-shards the result and compares every rank's own
    tensors (:func:`lora_digests`), which also checks that the held-whole tensors agree.
    """

    from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl

    tp = len(per_rank)
    full = []
    for b in range(len(per_rank[0])):
        block = {}
        for target in per_rank[0][b]:
            parts = [per_rank[r][b][target] for r in range(tp)]
            if pl.TARGETS[target] == "row":
                block[target] = {"A": torch.cat([p["A"] for p in parts], dim=1), "B": parts[0]["B"]}
            elif target == "ff.net.0.proj":
                hidden = torch.cat([p["B.hidden"] for p in parts], dim=0)
                gate = torch.cat([p["B.gate"] for p in parts], dim=0)
                block[target] = {"A": parts[0]["A"], "B": torch.cat([hidden, gate], dim=0)}
            else:
                block[target] = {"A": parts[0]["A"], "B": torch.cat([p["B"] for p in parts], dim=0)}
        full.append(block)
    return full


def lora_digests(lora: list[dict[str, dict[str, torch.Tensor]]]) -> str:
    """One sha256 over every tensor (block, target, part, dtype, shape, bytes), in a fixed order."""

    h = hashlib.sha256()
    for b, block in enumerate(lora):
        for target in sorted(block):
            for part in sorted(block[target]):
                t = block[target][part].detach().contiguous().cpu()
                h.update(f"{b}:{target}:{part}:{t.dtype}:{tuple(t.shape)}".encode())
                h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def grid_lora(held: list[dict[str, dict[str, torch.Tensor]]], scale: float) -> list[dict[str, Any]]:
    """``GridTraining.lora`` of held tensors (one entry per block)."""

    return [{"tensors": block, "scale": float(scale)} for block in held]
