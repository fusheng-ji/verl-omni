# SPDX-License-Identifier: Apache-2.0
"""The R/R LoRA sync hook with fakes: 8 actor ranks (threads) on a TP4 x CP2 grid, two rollout
replicas answering the collective RPCs, and the hook point in ``ActorRolloutRefWorker.update_weights``."""

import asyncio
import os
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import verl_omni.workers.engine_workers as ew
from verl_omni.integrations.rl_kernel.rollout import sync_hook
from verl_omni.integrations.rl_kernel.rollout import transition as rlk_transition

TP, CP = 4, 2
TRANSFORMER_DIR = "/ckpt/h3/transformer"


@pytest.fixture(autouse=True)
def _strict(monkeypatch, tmp_path):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    monkeypatch.setenv("RL_KERNEL_H3_SYNC_RUN_ID", "test-run")
    # pytest's tmp_path lives under /tmp, which the hook refuses on purpose (tested below).
    monkeypatch.setattr(sync_hook, "sync_root", lambda: str(tmp_path / "sync"))
    import verl.utils.device
    import verl.utils.profiler

    monkeypatch.setattr(verl.utils.device, "set_expandable_segments", lambda enabled: None)
    monkeypatch.setattr(verl.utils.profiler, "log_gpu_memory_usage", lambda *a, **k: None)
    rlk_transition.uninstall_strict_transition()
    yield
    rlk_transition.uninstall_strict_transition()


class ThreadGather:
    """``all_gather_object`` across the 8 rank threads."""

    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=30)
        self.slots = [None] * world
        self.lock = threading.Lock()

    def for_rank(self, rank):
        def gather(obj):
            self.slots[rank] = obj
            self.barrier.wait()
            out = list(self.slots)
            self.barrier.wait()
            return out

        return gather


class FakeEngine:
    def __init__(self, cp_rank, tp_rank):
        self.cp_rank, self.tp_rank = cp_rank, tp_rank
        self.exports = []

    def rl_kernel_capabilities(self):
        return {
            "contract": "h3-grid-train-v1",
            "tp": TP,
            "cp": CP,
            "tp_rank": self.tp_rank,
            "cp_rank": self.cp_rank,
            "lora_scale": 2.0,
            "strict_boundaries": False,
            "transformer_dir": TRANSFORMER_DIR,
            "refiner_lora": True,
        }

    def rl_kernel_export_lora(self, directory):
        folder = os.path.join(directory, f"cp{self.cp_rank}")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"rank{self.tp_rank}.pt"), "w") as f:
            f.write("shards")
        self.exports.append(directory)
        version = os.path.basename(directory)
        # CP replicas of one TP rank hold the same LoRA, so the same digests.
        return {
            "rollout_source": os.path.join(folder, "rank{rank}.pt"),
            "scale": 2.0,
            "digests": {"0.attn.to_q.A": f"tp{self.tp_rank}-{version}", "refiner.0.ff.B": f"ref-{version}"},
        }


class FakeReplica:
    """The rollout server of one replica: answers like RL-Kernel's extension (every rank's result)."""

    def __init__(self, replica, *, extension=sync_hook.EXTENSION_QUALNAME, refuse=False, tamper_rank=None):
        self.replica = replica
        self.extension = extension
        self.refuse = refuse
        self.tamper_rank = tamper_rank
        self.calls = []
        self.bound = False
        self.collective_rpc = SimpleNamespace(remote=self._rpc)
        self.clear_kv_cache = SimpleNamespace(remote=AsyncMock())
        self.set_global_steps = SimpleNamespace(remote=AsyncMock())

    async def _rpc(self, method, timeout=None, kwargs=None, require_ack=False):
        assert require_ack is True
        self.calls.append((method, kwargs))
        if method == "rlk_h3_extension_info":
            ranks = [
                {
                    "extension": self.extension,
                    "is_rl_kernel_extension": self.extension == sync_hook.EXTENSION_QUALNAME,
                    "tp": TP,
                    "tp_rank": r,
                    "transition_contract": "h3-cps-transition-v1",
                    "bound": self.bound,
                }
                for r in range(TP)
            ]
            return [ranks]
        if method == "rlk_h3_install":
            self.bound = True
            return [[{"contract": "h3-omni-model-v1", "tp_rank": r} for r in range(TP)]]
        if method == "rlk_h3_load_lora":
            if self.refuse:  # AsyncOmni returns a failed worker method as the stage's result
                return [{"supported": False, "error": "rlk_h3_load_lora refused on TP ranks {2: 'digest mismatch'}"}]
            version = os.path.basename(os.path.dirname(os.path.dirname(kwargs["source"])))
            ranks = []
            for r in range(TP):
                digests = {"0.attn.to_q.A": f"tp{r}-{version}", "refiner.0.ff.B": f"ref-{version}"}
                if r == self.tamper_rank:
                    digests["0.attn.to_q.A"] += "-tampered"
                ranks.append(digests)
            return [ranks]
        raise AssertionError(method)


def _worker(cp_rank, tp_rank, replicas, events, *, swap_topology=False):
    rollout = MagicMock()
    rollout.rollout_rank = tp_rank
    rollout.replica_rank = (1 - cp_rank) if swap_topology else cp_rank
    rollout._ensure_server_handle.side_effect = lambda: tp_rank == 0
    rollout.server_handle = replicas[cp_rank]

    async def resume(*, tags):
        events.append((cp_rank, tp_rank, "resume", tuple(tags)))

    rollout.resume = AsyncMock(side_effect=resume)
    worker = SimpleNamespace(
        actor=SimpleNamespace(engine=FakeEngine(cp_rank, tp_rank)),
        rollout=rollout,
        config=SimpleNamespace(rollout=SimpleNamespace(free_cache_engine=True, tensor_model_parallel_size=TP)),
        base_sync_done=False,
    )
    worker._offload_actor_and_empty_cache = MagicMock(
        side_effect=lambda timings: events.append((cp_rank, tp_rank, "offload"))
    )
    return worker


def _run_all(workers, global_steps):
    coll = ThreadGather(len(workers))
    errors = [None] * len(workers)

    def run(rank):
        try:
            asyncio.run(
                sync_hook.rl_kernel_h3_update_weights(workers[rank], global_steps, all_gather=coll.for_rank(rank))
            )
        except Exception as e:  # collected per rank
            errors[rank] = e

    threads = [threading.Thread(target=run, args=(r,)) for r in range(len(workers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    return errors


def _grid(replicas, events, **kwargs):
    return [_worker(g // TP, g % TP, replicas, events, **kwargs) for g in range(TP * CP)]


def test_two_syncs_bind_once_load_verify_and_prune(tmp_path):
    events = []
    replicas = [FakeReplica(0), FakeReplica(1)]
    workers = _grid(replicas, events)
    assert _run_all(workers, 0) == [None] * 8
    assert _run_all(workers, 1) == [None] * 8

    for k, replica in enumerate(replicas):
        methods = [m for m, _ in replica.calls]
        assert methods == ["rlk_h3_extension_info", "rlk_h3_install", "rlk_h3_load_lora", "rlk_h3_load_lora"]
        install = replica.calls[1][1]
        # the stub actor reports no attention and no lora_gemm (as before the options): the rollout
        # gets #553's attention and the ieee LoRA products
        assert install == {
            "transformer_dir": TRANSFORMER_DIR,
            "strict_boundaries": False,
            "attention": "h3_full",
            "lora_gemm": "ieee",
            "release_weights": True,
        }
        sources = [kw["source"] for m, kw in replica.calls if m == "rlk_h3_load_lora"]
        assert all(f"/cp{k}/rank{{rank}}.pt" in s for s in sources)
        assert [os.path.basename(os.path.dirname(os.path.dirname(s))) for s in sources] == [
            "v000000-step0",
            "v000001-step1",
        ]
        assert all(kw["scale"] == 2.0 for m, kw in replica.calls if m == "rlk_h3_load_lora")
        assert replica.clear_kv_cache.remote.await_count == 2
        assert [c.args for c in replica.set_global_steps.remote.await_args_list] == [(0,), (1,)]
    run_dir = tmp_path / "sync" / "test-run"
    assert sorted(os.listdir(run_dir)) == ["v000001-step1"]  # the older version is removed
    assert all(w.base_sync_done for w in workers)
    # Upstream sequencing on a driving rank: weights resumed, actor offload, then kv_cache.
    own = [e[2:] for e in events if e[:2] == (0, 0)]
    assert own[:3] == [("resume", ("weights",)), ("offload",), ("resume", ("kv_cache",))]
    assert rlk_transition.installed_transition_contract() == rlk_transition.EXPECTED_CONTRACT


def test_a_refused_rank_fails_the_step_on_every_actor_rank():
    events = []
    replicas = [FakeReplica(0), FakeReplica(1, refuse=True)]
    workers = _grid(replicas, events)
    errors = _run_all(workers, 3)
    assert all(isinstance(e, sync_hook.RLKernelSyncError) for e in errors)
    assert all("rollout load" in str(e) and "refused" in str(e) for e in errors)
    assert not any(e[2:] == ("resume", ("kv_cache",)) for e in events)
    assert not any(w.base_sync_done for w in workers)


def test_a_digest_mismatch_fails_the_step_on_every_actor_rank():
    replicas = [FakeReplica(0, tamper_rank=2), FakeReplica(1)]
    workers = _grid(replicas, [])
    errors = _run_all(workers, 3)
    assert all(isinstance(e, sync_hook.RLKernelSyncError) for e in errors)
    assert all("digest mismatch" in str(e) and "CP group 0" in str(e) for e in errors)
    assert replicas[0].clear_kv_cache.remote.await_count == 0


def test_a_replica_without_the_extension_is_refused_before_install():
    replicas = [FakeReplica(0), FakeReplica(1, extension="verl_omni...vLLMOmniColocateWorkerExtension")]
    errors = _run_all(_grid(replicas, []), 0)
    assert all(isinstance(e, sync_hook.RLKernelSyncError) and "not running the RL-Kernel" in str(e) for e in errors)
    assert [m for m, _ in replicas[1].calls] == ["rlk_h3_extension_info"]


def test_a_topology_mismatch_fails_every_rank_before_the_export():
    workers = _grid([FakeReplica(0), FakeReplica(1)], [], swap_topology=True)
    errors = _run_all(workers, 0)
    assert all(isinstance(e, sync_hook.RLKernelSyncError) and "precheck" in str(e) for e in errors)
    assert not any(w.actor.engine.exports for w in workers)


def test_sync_root_refuses_tmp_and_defaults_to_dev_shm(monkeypatch):
    monkeypatch.undo()  # the real sync_root
    monkeypatch.delenv("RL_KERNEL_H3_SYNC_DIR", raising=False)
    assert sync_hook.sync_root() == "/dev/shm/rlk-h3-lora-sync"
    for bad in ("/tmp", "/tmp/rlk", "/tmp/../tmp/x"):
        monkeypatch.setenv("RL_KERNEL_H3_SYNC_DIR", bad)
        with pytest.raises(sync_hook.RLKernelSyncError, match="/tmp"):
            sync_hook.sync_root()
    monkeypatch.setenv("RL_KERNEL_H3_SYNC_DIR", "/shared/run/lora-sync")
    assert sync_hook.sync_root() == "/shared/run/lora-sync"


def test_gate_needs_strict_mode_and_the_engine_export(monkeypatch):
    stock = SimpleNamespace(get_per_tensor_param=lambda **k: None)
    assert sync_hook.use_rl_kernel_sync(FakeEngine(0, 0))
    assert not sync_hook.use_rl_kernel_sync(stock)
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "off")
    assert not sync_hook.use_rl_kernel_sync(FakeEngine(0, 0))


@pytest.mark.parametrize(
    "mode,engine_kind,hooked", [("strict", "rlk", True), ("off", "rlk", False), ("strict", "stock", False)]
)
def test_update_weights_hook_point(monkeypatch, mode, engine_kind, hooked):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", mode)
    hook = AsyncMock(return_value=None)
    monkeypatch.setattr(sync_hook, "rl_kernel_h3_update_weights", hook)

    class Upstream(Exception):
        pass

    def upstream_plan(*args, **kwargs):
        raise Upstream

    monkeypatch.setattr(ew, "resolve_lora_sync_plan", upstream_plan)
    monkeypatch.setattr(ew, "_get_engine_lora_config", lambda *a: {"r": 64})
    monkeypatch.setattr(ew, "set_expandable_segments", lambda enabled: None)
    monkeypatch.setattr(ew, "log_gpu_memory_usage", lambda *a, **k: None)
    worker = object.__new__(ew.ActorRolloutRefWorker)
    worker.actor = SimpleNamespace(engine=FakeEngine(0, 0) if engine_kind == "rlk" else SimpleNamespace())
    worker.config = SimpleNamespace(rollout=SimpleNamespace(checkpoint_engine=SimpleNamespace(backend="naive")))
    worker.lora_settings, worker.rollout_adapter, worker.base_sync_done = None, "default", True

    async def call():
        return await ew.ActorRolloutRefWorker.update_weights(worker, global_steps=5, mode="naive")

    if hooked:
        assert asyncio.run(call()) is None
        hook.assert_awaited_once_with(worker, 5)
    else:
        with pytest.raises(Upstream):
            asyncio.run(call())
        hook.assert_not_awaited()
