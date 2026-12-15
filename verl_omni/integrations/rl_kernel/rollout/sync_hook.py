# SPDX-License-Identifier: Apache-2.0
"""LoRA sync of the R/R arm: actor grid shards -> the rollout's RL-Kernel H3 binding.

Called from the naive path of ``ActorRolloutRefWorker.update_weights`` (a marked hook in
``verl_omni/workers/engine_workers.py``) when ``RL_KERNEL_H3_MODE=strict`` and the actor engine
has ``rl_kernel_export_lora`` (strategy ``rl_kernel_h3``). The steps are FORK-INTERFACE.md's:

1. every actor rank: ``engine.rl_kernel_export_lora(<version dir>)`` writes
   ``<dir>/cp<c>/rank<t>.pt`` (one directory per weight version, on ``/dev/shm`` or shared storage,
   never ``/tmp``);
2. the actor rank with ``tp_rank == 0`` of each CP group (global 0 and 4, the ranks that hold the
   rollout server handle of replica ``cp_rank``) checks once that the replica runs
   ``RLKernelH3OmniWorkerExtension`` (``rlk_h3_extension_info``), installs the binding on first use
   (``rlk_h3_install`` with ``release_weights=True``), then ``rlk_h3_load_lora(source, scale)``; the
   digests each rollout TP rank ``r`` installed must equal the sender digests of actor rank
   ``(cp_rank, r)``;
3. barrier (an all-gather of every rank's status, so every rank raises when any rank failed), then
   the older version directories are removed (the current one stays for debugging).

Upstream's sleep/wake sequencing around the update is kept: resume the rollout ``weights``, sync,
offload the actor if its engine offloads, resume ``kv_cache``. The RL-Kernel bound model is
allocated outside vLLM's CuMem pools, so the rollout's level-1 sleep does not move it: it stays
resident on the GPU through actor training. That is intended (B200 has room for both copies, see
DESIGN.md section 2.1), so nothing here offloads it.

Every failure is an exception on every actor rank; nothing falls back to the stock sync.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

MODE_ENV = "RL_KERNEL_H3_MODE"
SYNC_DIR_ENV = "RL_KERNEL_H3_SYNC_DIR"
RUN_ID_ENV = "RL_KERNEL_H3_SYNC_RUN_ID"
RPC_TIMEOUT_ENV = "RL_KERNEL_H3_RPC_TIMEOUT"
# PocketRL-style shared weights: "ipc" binds the rollout's LoRA to the actor's memory once (CUDA IPC,
# same GPU) and checks the digests on every step; "ipc-trust" checks them at the bind only.
SHARE_ENV = "RL_KERNEL_H3_LORA_SHARE"
# "ipc": the rollout's bound DiT runs on the actor's base weights (CUDA IPC, bound once at the first
# shared sync) instead of its own copy; needs a shared LoRA. "ipc" LoRA mode also checks the base
# checksum on every step.
BASE_SHARE_ENV = "RL_KERNEL_H3_BASE_SHARE"
DEFAULT_SYNC_ROOT = "/dev/shm/rlk-h3-lora-sync"
ENGINE_CONTRACT = "h3-grid-train-v1"
EXTENSION_QUALNAME = "verl_omni.integrations.rl_kernel.rollout.worker_extension.RLKernelH3OmniWorkerExtension"
_STATE_ATTR = "_rlk_h3_sync_state"

AllGather = Callable[[Any], list[Any]]


class RLKernelSyncError(RuntimeError):
    """The R/R LoRA sync failed; raised on every actor rank."""


def strict_mode() -> bool:
    return os.environ.get(MODE_ENV, "off") == "strict"


def engine_supports_rl_kernel_sync(engine: Any) -> bool:
    return callable(getattr(engine, "rl_kernel_export_lora", None)) and callable(
        getattr(engine, "rl_kernel_capabilities", None)
    )


_warned_unsupported = False


def use_rl_kernel_sync(engine: Any) -> bool:
    """Strict mode and an engine with the RL-Kernel export: the gate of the hook."""

    global _warned_unsupported
    if not strict_mode():
        return False
    if engine_supports_rl_kernel_sync(engine):
        return True
    if not _warned_unsupported:
        logger.warning(
            "%s=strict but the actor engine %s has no rl_kernel_export_lora; using the stock LoRA sync",
            MODE_ENV,
            type(engine).__name__,
        )
        _warned_unsupported = True
    return False


def share_mode() -> str:
    mode = os.environ.get(SHARE_ENV, "off")
    if mode not in ("off", "ipc", "ipc-trust"):
        raise RLKernelSyncError(f"{SHARE_ENV}={mode!r}: use off, ipc or ipc-trust")
    return mode


def base_share() -> bool:
    mode = os.environ.get(BASE_SHARE_ENV, "off")
    if mode not in ("off", "ipc"):
        raise RLKernelSyncError(f"{BASE_SHARE_ENV}={mode!r}: use off or ipc")
    return mode == "ipc"


def sync_root() -> str:
    """Root of the version directories; ``/tmp`` is refused (it is cleared between jobs)."""

    root = os.environ.get(SYNC_DIR_ENV) or DEFAULT_SYNC_ROOT
    real = os.path.realpath(root)
    if real == "/tmp" or real.startswith("/tmp/"):
        raise RLKernelSyncError(f"{SYNC_DIR_ENV}={root!r} resolves under /tmp; use /dev/shm or shared storage")
    return root


def run_id() -> str:
    """Same on every actor rank of one run: the Ray job id (or ``RL_KERNEL_H3_SYNC_RUN_ID``)."""

    explicit = os.environ.get(RUN_ID_ENV)
    if explicit:
        return explicit
    try:
        import ray

        return f"job-{ray.get_runtime_context().get_job_id()}"
    except Exception:
        return "local"


def _rpc_timeout() -> float | None:
    value = os.environ.get(RPC_TIMEOUT_ENV)
    return float(value) if value else None


def default_all_gather(obj: Any) -> list[Any]:
    """``all_gather_object`` over the default (world) group: one entry per actor rank."""

    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


@dataclass
class _SyncState:
    caps: dict[str, Any]
    run_dir: str
    seq: int = 0
    extension_checked: bool = False
    bound: bool = False
    shared: bool = False
    base_checksum: int | None = None


def _fail_all(stage: str, statuses: list[dict[str, Any]]) -> None:
    failed = {s.get("rank"): s["error"] for s in statuses if s.get("error")}
    if failed:
        raise RLKernelSyncError(f"RL-Kernel H3 LoRA sync failed at {stage}: {failed}")


def _check_caps(caps: dict[str, Any], rollout: Any, rollout_tp: int) -> None:
    if caps.get("contract") != ENGINE_CONTRACT:
        raise RLKernelSyncError(f"engine contract {caps.get('contract')!r} != {ENGINE_CONTRACT!r}")
    for key in ("tp", "cp", "tp_rank", "cp_rank", "transformer_dir", "strict_boundaries"):
        if key not in caps:
            raise RLKernelSyncError(f"rl_kernel_capabilities() has no {key!r}: {sorted(caps)}")
    if int(caps["tp"]) != int(rollout_tp):
        raise RLKernelSyncError(f"actor grid tp={caps['tp']} != rollout tensor_model_parallel_size={rollout_tp}")
    if int(caps["tp_rank"]) != int(rollout.rollout_rank) or int(caps["cp_rank"]) != int(rollout.replica_rank):
        raise RLKernelSyncError(
            f"actor (cp_rank, tp_rank)=({caps['cp_rank']}, {caps['tp_rank']}) is not co-located with rollout "
            f"(replica, rank)=({rollout.replica_rank}, {rollout.rollout_rank}); topology must be replica k <-> "
            "CP group k, rollout TP rank r <-> actor TP rank r"
        )


def _flatten_rpc(reply: Any) -> list[Any]:
    """collective_rpc replies per stage, each the list of every TP rank's result; skip ``todo`` stages."""

    out: list[Any] = []
    for item in reply if isinstance(reply, list | tuple) else [reply]:
        if isinstance(item, list | tuple):
            out.extend(_flatten_rpc(item))
        elif isinstance(item, dict) and item.get("todo"):
            continue
        else:
            out.append(item)
    return out


def _rpc_error(item: Any) -> str | None:
    if not isinstance(item, dict) or "error" not in item:
        return None
    if item["error"] is True:
        return str(item.get("reason"))
    if item.get("supported") is False or item["error"]:
        return str(item["error"])
    return None


async def rollout_rpc(rollout: Any, method: str, kwargs: dict[str, Any] | None = None) -> list[Any]:
    """Run ``method`` on every TP worker of this rank's replica; the per-rank results (raises on error)."""

    if not rollout._ensure_server_handle():
        raise RLKernelSyncError(f"{method}: this actor rank holds no rollout server handle")
    reply = await rollout.server_handle.collective_rpc.remote(
        method, timeout=_rpc_timeout(), kwargs=kwargs or {}, require_ack=True
    )
    results = _flatten_rpc(reply)
    errors = [e for e in map(_rpc_error, results) if e is not None]
    if errors:
        raise RLKernelSyncError(f"{method} failed on the rollout: {errors}")
    return results


def _first_difference(expected: dict[str, Any], got: Any) -> str:
    if not isinstance(got, dict):
        return f"reply is {type(got).__name__}, not a digest dict"
    missing = sorted(set(expected) - set(got))
    extra = sorted(set(got) - set(expected))
    if missing or extra:
        return f"keys differ (missing {missing[:3]}, extra {extra[:3]})"
    for key in sorted(expected):
        if expected[key] != got[key]:
            return f"{key}: sent {expected[key]!r}, installed {got[key]!r}"
    return "equal"


def check_installed_digests(installed: list[Any], sent: list[dict[str, Any]], cp_rank: int) -> None:
    """Rollout TP rank ``r`` must hold exactly what actor rank ``(cp_rank, r)`` sent."""

    if len(installed) != len(sent):
        raise RLKernelSyncError(f"rlk_h3_load_lora replied for {len(installed)} TP ranks, expected {len(sent)}")
    bad = {r: _first_difference(sent[r], got) for r, got in enumerate(installed) if got != sent[r]}
    if bad:
        raise RLKernelSyncError(f"digest mismatch between CP group {cp_rank} and its rollout replica: {bad}")


async def _drive_replica(
    worker: Any,
    state: _SyncState,
    source: str | None,
    scale: float,
    sent: list[dict],
    shares: list[dict] | None = None,
    bases: list[dict] | None = None,
) -> None:
    """Step 2 on a ``tp_rank == 0`` actor rank: check, bind on first use, load, verify, stamp."""

    rollout = worker.rollout
    caps = state.caps
    tp = int(caps["tp"])
    if not state.extension_checked:
        from verl_omni.integrations.rl_kernel.rollout.transition import EXPECTED_CONTRACT

        info = await rollout_rpc(rollout, "rlk_h3_extension_info")
        problems = []
        if len(info) != tp:
            problems.append(f"{len(info)} replies for tp={tp}")
        for r, item in enumerate(info):
            if not isinstance(item, dict):
                problems.append(f"rank {r}: {item!r}")
                continue
            if item.get("extension") != EXTENSION_QUALNAME or not item.get("is_rl_kernel_extension"):
                problems.append(f"rank {r} runs {item.get('extension')!r}")
            if item.get("tp_rank") != r or item.get("tp") != tp:
                problems.append(f"rank {r} reports tp_rank {item.get('tp_rank')} of {item.get('tp')}")
            if item.get("transition_contract") != EXPECTED_CONTRACT:
                problems.append(f"rank {r} transition {item.get('transition_contract')!r}")
        if problems:
            raise RLKernelSyncError("rollout replica is not running the RL-Kernel H3 extension: " + "; ".join(problems))
        bound = [bool(item.get("bound")) for item in info]
        if any(bound) and not all(bound):
            raise RLKernelSyncError(f"H3 binding installed on some rollout TP ranks only: {bound}")
        state.bound = all(bound)
        state.extension_checked = True
    if bases is not None and state.bound:
        raise RLKernelSyncError("a shared base needs an unbound replica: the binding already holds its own copy")
    if not state.bound:
        report = await rollout_rpc(
            rollout,
            "rlk_h3_install",
            {
                "transformer_dir": str(caps["transformer_dir"]),
                "strict_boundaries": bool(caps["strict_boundaries"]),
                # the actor's attention (older actors report none: #553, the only one they had)
                "attention": str(caps.get("attention", "h3_full")),
                # the actor's LoRA products (older actors report none: ieee, the only one they had)
                "lora_gemm": str(caps.get("lora_gemm", "ieee")),
                "release_weights": True,
                **({"shared_base": bases} if bases is not None else {}),
            },
        )
        if len(report) != tp or not all(isinstance(r, dict) and r.get("contract") for r in report):
            raise RLKernelSyncError(f"rlk_h3_install did not succeed on every rollout TP rank: {report}")
        state.bound = True
        logger.info("RL-Kernel H3 binding installed on replica %s: %s", caps["cp_rank"], report[0])
    if shares is not None:
        installed = await rollout_rpc(
            rollout, "rlk_h3_share_lora", {"shares": shares, "scale": scale, "expected": sent}
        )
    else:
        installed = await rollout_rpc(rollout, "rlk_h3_load_lora", {"source": source, "scale": scale})
    check_installed_digests(installed, sent, int(caps["cp_rank"]))


async def rl_kernel_h3_update_weights(
    worker: Any, global_steps: int | None = None, *, all_gather: AllGather | None = None
) -> None:
    """The R/R replacement of the naive LoRA sync in ``ActorRolloutRefWorker.update_weights``."""

    from verl.utils.device import set_expandable_segments
    from verl.utils.profiler import log_gpu_memory_usage

    from verl_omni.integrations.rl_kernel.rollout.transition import require_strict_transition

    gather = all_gather or default_all_gather
    engine = worker.actor.engine
    rollout = worker.rollout
    timings: dict[str, float] = {}
    start = time.perf_counter()

    # Precheck (local), then a status gather so a rank that fails here does not leave the others
    # waiting in the export collective.
    error = None
    state: _SyncState | None = getattr(worker, _STATE_ATTR, None)
    rank_id: Any = None
    try:
        if state is None:
            caps = dict(engine.rl_kernel_capabilities())
            _check_caps(caps, rollout, int(worker.config.rollout.tensor_model_parallel_size))
            state = _SyncState(caps=caps, run_dir=os.path.join(sync_root(), run_id()))
            setattr(worker, _STATE_ATTR, state)
        rank_id = (int(state.caps["cp_rank"]), int(state.caps["tp_rank"]))
        require_strict_transition()  # the actor process: before the first replay (old-log-prob pass)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    statuses = gather({"rank": rank_id, "error": error})
    _fail_all("precheck", statuses)
    assert state is not None
    caps = state.caps
    tp, cp = int(caps["tp"]), int(caps["cp"])
    ranks = sorted(s["rank"] for s in statuses)
    if ranks != [(c, t) for c in range(cp) for t in range(tp)]:
        raise RLKernelSyncError(f"actor ranks {ranks} do not form the tp={tp} x cp={cp} grid")
    cp_rank, tp_rank = int(caps["cp_rank"]), int(caps["tp_rank"])

    set_expandable_segments(False)
    log_gpu_memory_usage("RL-Kernel H3 sync: before resume weights", logger=logger)
    if worker.config.rollout.free_cache_engine:
        t0 = time.perf_counter()
        await rollout.resume(tags=["weights"])
        timings["resume_weights"] = time.perf_counter() - t0

    # 1. every actor rank exports its shards into this version's directory.
    version = f"v{state.seq:06d}-step{global_steps if global_steps is not None else 'none'}"
    state.seq += 1
    version_dir = os.path.join(state.run_dir, version)
    mode = share_mode()
    if base_share() and mode == "off":
        raise RLKernelSyncError(f"{BASE_SHARE_ENV}=ipc needs {SHARE_ENV}=ipc or ipc-trust")
    if mode != "off":
        await _shared_sync(worker, state, engine, gather, mode, global_steps, timings)
        version_dir = ""
    else:
        await _file_sync(worker, state, engine, gather, version_dir, global_steps, timings)
    log_gpu_memory_usage("RL-Kernel H3 sync: after update_weights", logger=logger)

    # Upstream sequencing after the update: offload the actor (if its engine offloads), then kv_cache.
    worker._offload_actor_and_empty_cache(timings)
    if worker.config.rollout.free_cache_engine:
        t0 = time.perf_counter()
        await rollout.resume(tags=["kv_cache"])
        timings["resume_kv_cache"] = time.perf_counter() - t0
    worker.base_sync_done = True
    set_expandable_segments(True)
    timings["total"] = time.perf_counter() - start
    worker._rlk_h3_last_sync = {"version": version, "dir": version_dir, "timings": timings}
    logger.info("RL-Kernel H3 LoRA sync %s (cp %s, tp %s): %s", version, cp_rank, tp_rank, timings)
    if tp_rank == 0:  # wall times only (no device sync): the sync's own breakdown, every step
        phases = " ".join(f"{name}={seconds:.3f}" for name, seconds in timings.items())
        print(f"rlk_h3_sync_s mode={mode}{'+base' if base_share() else ''} cp{cp_rank} {version} {phases}", flush=True)


async def _file_sync(
    worker: Any,
    state: _SyncState,
    engine: Any,
    gather: AllGather,
    version_dir: str,
    global_steps: int | None,
    timings: dict[str, float],
) -> None:
    """The stock R/R sync: files in ``version_dir``, loaded by the rollout."""

    rollout = worker.rollout
    caps = state.caps
    tp = int(caps["tp"])
    cp_rank, tp_rank = int(caps["cp_rank"]), int(caps["tp_rank"])
    error, sent_entry = None, None
    try:
        os.makedirs(version_dir, exist_ok=True)
        t0 = time.perf_counter()
        out = engine.rl_kernel_export_lora(version_dir)
        timings["export"] = time.perf_counter() - t0
        source = out["rollout_source"]
        if "{rank}" not in source:
            raise RLKernelSyncError(f"rollout_source {source!r} has no {{rank}} placeholder")
        scale = float(out.get("scale", caps.get("lora_scale")))
        if "lora_scale" in caps and float(caps["lora_scale"]) != scale:
            raise RLKernelSyncError(f"export scale {scale} != capabilities lora_scale {caps['lora_scale']}")
        sent_entry = {"source": source, "scale": scale, "digests": dict(out["digests"])}
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    exported = gather({"rank": (cp_rank, tp_rank), "error": error, **(sent_entry or {})})
    _fail_all("export", exported)
    by_rank = {tuple(e["rank"]): e for e in exported}
    mine = by_rank[(cp_rank, tp_rank)]
    if len({e["scale"] for e in exported}) != 1:
        raise RLKernelSyncError(f"actor ranks export different LoRA scales: {sorted({e['scale'] for e in exported})}")
    group_sources = {by_rank[(cp_rank, t)]["source"] for t in range(tp)}
    if len(group_sources) != 1:
        raise RLKernelSyncError(f"CP group {cp_rank} exported different rollout sources: {group_sources}")

    # 2. one actor rank per replica drives its replica.
    error = None
    if tp_rank == 0:
        try:
            t0 = time.perf_counter()
            sent = [by_rank[(cp_rank, t)]["digests"] for t in range(tp)]
            await _drive_replica(worker, state, mine["source"], mine["scale"], sent)
            # Mirror ServerAdapter.update_weights: reset caches and stamp the weight version.
            if rollout._ensure_server_handle():
                await rollout.server_handle.clear_kv_cache.remote()
                if global_steps is not None:
                    await rollout.server_handle.set_global_steps.remote(global_steps)
            timings["rollout_load"] = time.perf_counter() - t0
        except Exception as e:
            error = f"{type(e).__name__}: {e}"

    # 3. barrier: every rank learns whether both replicas took the LoRA.
    _fail_all("rollout load", gather({"rank": (cp_rank, tp_rank), "error": error}))
    if cp_rank == 0 and tp_rank == 0:
        _prune_versions(state.run_dir, keep=version_dir)


async def _shared_sync(
    worker: Any,
    state: _SyncState,
    engine: Any,
    gather: AllGather,
    mode: str,
    global_steps: int | None,
    timings: dict[str, float],
) -> None:
    """PocketRL-style: the rollout's LoRA is the actor's memory (bound once over CUDA IPC); per step
    only the digests are compared (``mode == "ipc"``) or nothing moves (``"ipc-trust"``)."""

    rollout = worker.rollout
    caps = state.caps
    tp = int(caps["tp"])
    cp_rank, tp_rank = int(caps["cp_rank"]), int(caps["tp_rank"])
    first = not state.shared
    check = first or mode == "ipc"
    base = base_share()
    error, entry = None, None
    try:
        t0 = time.perf_counter()
        if first:
            out = engine.rl_kernel_share_lora()
            entry = {
                "scale": float(out["scale"]),
                "digests": dict(out["digests"]),
                "share": {k: out[k] for k in ("tp", "tp_rank", "scale", "device_uuid", "handles", "layout")},
            }
            if base:
                entry["base"] = engine.rl_kernel_share_base()
                state.base_checksum = int(entry["base"]["checksum"])
        elif check:
            out = engine.rl_kernel_lora_digests()
            entry = {"scale": float(out["scale"]), "digests": dict(out["digests"])}
            if base:
                got = engine.rl_kernel_base_checksum()
                if got != state.base_checksum:
                    raise RLKernelSyncError(f"shared base checksum {got} != {state.base_checksum} at the share")
        else:
            engine._exported_version = engine._lora_version
            entry = {"scale": float(caps.get("lora_scale", 0.0))}
        timings["export"] = time.perf_counter() - t0
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    if check:
        exported = gather({"rank": (cp_rank, tp_rank), "error": error, **(entry or {})})
        _fail_all("share export", exported)
        by_rank = {tuple(e["rank"]): e for e in exported}
        if len({e["scale"] for e in exported}) != 1:
            raise RLKernelSyncError(
                f"actor ranks share different LoRA scales: {sorted({e['scale'] for e in exported})}"
            )
    else:
        _fail_all("share export", gather({"rank": (cp_rank, tp_rank), "error": error}))

    error = None
    if tp_rank == 0:
        try:
            t0 = time.perf_counter()
            if first:
                sent = [by_rank[(cp_rank, t)]["digests"] for t in range(tp)]
                shares = [by_rank[(cp_rank, t)]["share"] for t in range(tp)]
                bases = [by_rank[(cp_rank, t)]["base"] for t in range(tp)] if base else None
                await _drive_replica(
                    worker, state, None, by_rank[(cp_rank, 0)]["scale"], sent, shares=shares, bases=bases
                )
            elif check:
                sent = [by_rank[(cp_rank, t)]["digests"] for t in range(tp)]
                installed = await rollout_rpc(rollout, "rlk_h3_lora_digests")
                check_installed_digests(installed, sent, cp_rank)
            if rollout._ensure_server_handle():
                await rollout.server_handle.clear_kv_cache.remote()
                if global_steps is not None:
                    await rollout.server_handle.set_global_steps.remote(global_steps)
            timings["rollout_load"] = time.perf_counter() - t0
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    _fail_all("shared rollout load", gather({"rank": (cp_rank, tp_rank), "error": error}))
    state.shared = True


def _prune_versions(run_dir: str, *, keep: str) -> None:
    """Remove every version directory of this run except ``keep`` (kept for debugging)."""

    try:
        names = os.listdir(run_dir)
    except FileNotFoundError:
        return
    for name in names:
        path = os.path.join(run_dir, name)
        if name.startswith("v") and os.path.isdir(path) and os.path.abspath(path) != os.path.abspath(keep):
            shutil.rmtree(path, ignore_errors=True)
