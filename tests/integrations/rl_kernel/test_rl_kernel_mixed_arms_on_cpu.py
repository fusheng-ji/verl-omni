# SPDX-License-Identifier: Apache-2.0
"""G7 mixed arms (``RL_KERNEL_H3_ARM``): the LoRA converters both ways, the R/P export of the grid
engine and the P/R path through the R/R sync hook, with fakes on the CPU."""

import os
from types import SimpleNamespace

import pytest
import torch

from tests.integrations.rl_kernel.rollout import test_rl_kernel_sync_hook_on_cpu as hook_test
from verl_omni.integrations.rl_kernel import mixed
from verl_omni.integrations.rl_kernel.rollout import sync_hook
from verl_omni.integrations.rl_kernel.rollout import transition as rlk_transition

# Small stand-ins for the H3 (K, N): every axis splits over tp 1/2/4.
SMALL = {
    "attn.to_q": (16, 24),
    "attn.to_k": (16, 24),
    "attn.to_v": (16, 24),
    "attn.to_out.0": (24, 16),
    "ff.net.0.proj": (16, 64),
    "ff.net.2": (32, 16),
}
R = 2


def _lora(seed, shapes=SMALL, dtype=torch.bfloat16):
    gen = torch.Generator().manual_seed(seed)
    return {
        t: {"A": torch.randn(R, k, generator=gen).to(dtype), "B": torch.randn(n, R, generator=gen).to(dtype)}
        for t, (k, n) in shapes.items()
    }


def _grid_files(blocks, refiners, tp, scale=2.0):
    """What ``H3GridActor.export`` writes for each TP rank of one replica (digests left out)."""
    return [
        {
            "tp": tp,
            "tp_rank": r,
            "shards": [{t: mixed.cut_target(t, p["A"], p["B"], tp, r) for t, p in b.items()} for b in blocks],
            "digests": {},
            "scale": scale,
            **({"refiner": refiners} if refiners else {}),
        }
        for r in range(tp)
    ]


@pytest.fixture
def arm(monkeypatch):
    def set_arm(value):
        monkeypatch.setenv(mixed.ARM_ENV, value)

    return set_arm


def test_arm_defaults_to_rr_and_refuses_unknown(monkeypatch):
    monkeypatch.delenv(mixed.ARM_ENV, raising=False)
    assert mixed.arm() == "rr"
    monkeypatch.setenv(mixed.ARM_ENV, "pp")
    with pytest.raises(ValueError, match="not one of"):
        mixed.arm()


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_grid_files_rebuild_the_whole_lora_in_peft_names(tp):
    blocks = [_lora(i) for i in range(3)]
    refiners = [_lora(100 + i) for i in range(2)]
    out = mixed.peft_tensors_from_grid_files(_grid_files(blocks, refiners, tp))
    assert len(out) == 2 * len(SMALL) * (3 + 2)
    for i, block in enumerate(blocks):
        for t, p in block.items():
            assert torch.equal(out[f"transformer.transformer_blocks.{i}.{t}.lora_A.weight"], p["A"])
            assert torch.equal(out[f"transformer.transformer_blocks.{i}.{t}.lora_B.weight"], p["B"])
    for i, ref in enumerate(refiners):
        assert torch.equal(
            out[f"transformer.token_refiner.refiner_blocks.{i}.ff.net.2.lora_B.weight"], ref["ff.net.2"]["B"]
        )
    # ff.net.0.proj keeps Diffusers' fused [hidden (up), gate] row order: the cut halves go back in place.
    full_b = blocks[1]["ff.net.0.proj"]["B"]
    assert torch.equal(out["transformer.transformer_blocks.1.ff.net.0.proj.lora_B.weight"], full_b)


def test_grid_files_refuse_a_replicated_part_that_differs():
    files = _grid_files([_lora(0)], [], 2)
    files[1]["shards"][0]["attn.to_q"]["A"] = files[1]["shards"][0]["attn.to_q"]["A"].clone()
    files[1]["shards"][0]["attn.to_q"]["A"][0, 0] += 1
    with pytest.raises(ValueError, match="replicated part"):
        mixed.peft_tensors_from_grid_files(files)


def test_grid_files_refuse_a_wrong_rank_order():
    files = _grid_files([_lora(0)], [], 2)
    files.reverse()
    with pytest.raises(ValueError, match="expected"):
        mixed.peft_tensors_from_grid_files(files)


def test_cut_target_is_rl_kernels_shard_lora():
    pl = pytest.importorskip("rl_engine.backends.cuda.model_specific.minimax_h3.parallel_lora")
    h3_lora = pytest.importorskip("rl_engine.validation.models.h3_lora")
    full = _lora(7, shapes=h3_lora.SHAPES)
    for tp in (1, 2, 4, 8):
        for r in range(tp):
            for t, p in full.items():
                want = pl.shard_lora(t, p["A"], p["B"], tp, r)
                got = mixed.cut_target(t, p["A"], p["B"], tp, r)
                assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want), (t, tp, r)


def _peft_names(blocks, refiners, prefix="transformer.base_model.model."):
    out = {}
    for kind, loras in (("transformer_blocks", blocks), ("context_embedder.token_refiner.refiner_blocks", refiners)):
        for i, lora in enumerate(loras):
            for t, p in lora.items():
                for part in ("A", "B"):
                    out[f"{prefix}{kind}.{i}.{t}.lora_{part}.weight"] = p[part]
    return out


def test_peft_names_parse_with_any_prefix_and_refuse_strangers():
    blocks, refiners = mixed.parse_peft_tensors(_peft_names([_lora(0), _lora(1)], [_lora(9)]))
    assert len(blocks) == 2 and len(refiners) == 1
    with pytest.raises(ValueError, match="not an H3 block"):
        mixed.parse_peft_tensors({"transformer.proj_out.lora_A.weight": torch.zeros(1)})
    partial = _peft_names([_lora(0)], [])
    partial.pop("transformer.base_model.model.transformer_blocks.0.ff.net.2.lora_B.weight")
    with pytest.raises(ValueError, match="incomplete"):
        mixed.parse_peft_tensors(partial)


@pytest.mark.parametrize("tp", [2, 4])
def test_peft_state_round_trips_through_the_grid_rebuild(tp):
    pytest.importorskip("rl_engine.integrations.engines.rollout.vllm.h3_omni_model")
    from rl_engine.integrations.engines.rollout.vllm.h3_omni_model import tensor_digests

    blocks = [_lora(i, dtype=torch.float32) for i in range(2)]
    refiners = [_lora(50, dtype=torch.float32)]
    peft = _peft_names(blocks, refiners)
    states = [mixed.rl_kernel_state_from_peft(peft, tp, r, 2.0) for r in range(tp)]
    for r, state in enumerate(states):
        assert (state["tp"], state["tp_rank"], state["scale"]) == (tp, r, 2.0)
        held = state["shards"][1]["ff.net.0.proj"]
        assert set(held) == {"A", "B.hidden", "B.gate"} and held["A"].dtype == torch.bfloat16
        name = "1.attn.to_out.0.A"
        assert state["digests"][name] == tensor_digests([state["shards"][1]["attn.to_out.0"]["A"]])[0]
        assert "refiner.0.ff.net.2.B" in state["digests"]
    back = mixed.peft_tensors_from_grid_files(states)
    for i, lora in enumerate(blocks):
        for t, p in lora.items():
            assert torch.equal(back[f"transformer.transformer_blocks.{i}.{t}.lora_B.weight"], p["B"].bfloat16())
    assert torch.equal(
        back["transformer.token_refiner.refiner_blocks.0.attn.to_q.lora_A.weight"],
        refiners[0]["attn.to_q"]["A"].bfloat16(),
    )


def test_peft_state_installs_on_the_binding_layout():
    """The file passes RL-Kernel's own install checks (shapes of the cut, the sender digests)."""
    h3_lora = pytest.importorskip("rl_engine.validation.models.h3_lora")
    pm = pytest.importorskip("rl_engine.validation.models.h3_parallel_model")
    peft = _peft_names([_lora(i, shapes=h3_lora.SHAPES) for i in range(2)], [])
    for r in range(4):
        state = mixed.rl_kernel_state_from_peft(peft, 4, r, 2.0)
        model = SimpleNamespace(transformer_blocks=[SimpleNamespace(), SimpleNamespace()])
        got = h3_lora.install_lora_shards(
            model, state["shards"], 4, r, scale=2.0, expected=state["digests"], device="cpu"
        )
        assert got == state["digests"]
        assert getattr(model.transformer_blocks[0], pm.LORA_ATTR)["tp_rank"] == r


# --- R/P: the grid engine's stock-sync export ----------------------------------------------------


def test_rp_grid_export_rebuilds_the_peft_lora(monkeypatch, arm, tmp_path):
    pytest.importorskip("rl_engine.models.minimax_h3.transition")
    from verl_omni.integrations.rl_kernel.engine.h3_engine import RLKernelH3Engine

    arm("rp")
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    monkeypatch.setenv("RL_KERNEL_H3_SYNC_RUN_ID", "rp-run")
    root = tmp_path / "sync"
    monkeypatch.setattr(sync_hook, "sync_root", lambda: str(root))
    rlk_transition.uninstall_strict_transition()
    blocks, tp = [_lora(3), _lora(4)], 2

    def export(directory):
        folder = os.path.join(directory, "cp0")
        os.makedirs(folder, exist_ok=True)
        for r, state in enumerate(_grid_files(blocks, [], tp)):  # every TP rank of the replica
            torch.save(state, os.path.join(folder, f"rank{r}.pt"))
        return {"path": os.path.join(folder, "rank0.pt")}

    fake = SimpleNamespace(
        tp=tp, rollout_tp=tp, rank=0, rl_kernel_export_lora=export, get_lora_peft_config=lambda adapter_name: {"r": R}
    )
    try:
        for _ in range(2):
            stream, config = RLKernelH3Engine.get_per_tensor_param(fake, base_sync_done=True, adapter_name=None)
            out = dict(stream)
        assert config == {"r": R}
        assert torch.equal(out["transformer.transformer_blocks.1.ff.net.2.lora_A.weight"], blocks[1]["ff.net.2"]["A"])
        assert rlk_transition.installed_transition_contract() == rlk_transition.EXPECTED_CONTRACT
        assert sorted(os.listdir(root / "rp-run-rp")) == ["v000001"]  # older versions pruned
        with pytest.raises(NotImplementedError, match="adapter tensors only"):
            RLKernelH3Engine.get_per_tensor_param(fake, base_sync_done=False)
        arm("rr")
        with pytest.raises(NotImplementedError, match="R/R sync hook"):
            RLKernelH3Engine.get_per_tensor_param(fake, base_sync_done=True)
    finally:
        rlk_transition.uninstall_strict_transition()


def test_hook_gate_per_arm(monkeypatch, arm):
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    grid = hook_test.FakeEngine(0, 0)
    stock = SimpleNamespace()
    arm("rr")
    assert sync_hook.use_rl_kernel_sync(grid)
    arm("rp")
    assert not sync_hook.use_rl_kernel_sync(grid)
    arm("pr")
    assert sync_hook.use_rl_kernel_sync(stock)
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "off")
    assert not sync_hook.use_rl_kernel_sync(stock)


# --- P/R: the stock actor's LoRA through the R/R sync hook ---------------------------------------


class FakeExporter(hook_test.FakeEngine):
    """``PeftShardExporter`` as the hook sees it, over the hook test's fake files and digests."""

    def __init__(self, worker):
        super().__init__(worker.rollout.replica_rank, worker.rollout.rollout_rank)

    def rl_kernel_capabilities(self):
        return {
            **super().rl_kernel_capabilities(),
            "contract": mixed.PEFT_CONTRACT,
            "attention": "fa4",
            "lora_gemm": "fast",
        }


@pytest.fixture
def pr_hook(monkeypatch, arm, tmp_path):
    arm("pr")
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    monkeypatch.setenv("RL_KERNEL_H3_SYNC_RUN_ID", "test-run")
    monkeypatch.setattr(sync_hook, "sync_root", lambda: str(tmp_path / "sync"))
    monkeypatch.setattr(mixed, "PeftShardExporter", FakeExporter)
    import verl.utils.device
    import verl.utils.profiler

    monkeypatch.setattr(verl.utils.device, "set_expandable_segments", lambda enabled: None)
    monkeypatch.setattr(verl.utils.profiler, "log_gpu_memory_usage", lambda *a, **k: None)
    rlk_transition.uninstall_strict_transition()
    yield
    rlk_transition.uninstall_strict_transition()


def test_pr_binds_the_rollout_and_keeps_the_actor_transition_upstream(pr_hook):
    events = []
    replicas = [hook_test.FakeReplica(0), hook_test.FakeReplica(1)]
    workers = hook_test._grid(replicas, events)
    assert hook_test._run_all(workers, 0) == [None] * 8
    assert hook_test._run_all(workers, 1) == [None] * 8
    for replica in replicas:
        methods = [m for m, _ in replica.calls]
        assert methods == ["rlk_h3_extension_info", "rlk_h3_install", "rlk_h3_load_lora", "rlk_h3_load_lora"]
        assert replica.calls[1][1]["attention"] == "fa4" and replica.calls[1][1]["lora_gemm"] == "fast"
    assert all(isinstance(w._rlk_h3_peft_exporter, FakeExporter) for w in workers)
    assert rlk_transition.installed_transition_contract() is None  # the stock actor runs upstream's


def test_pr_refuses_an_actor_running_the_strict_transition(pr_hook):
    pytest.importorskip("rl_engine.models.minimax_h3.transition")
    rlk_transition.install_strict_transition()
    workers = hook_test._grid([hook_test.FakeReplica(0), hook_test.FakeReplica(1)], [])
    errors = hook_test._run_all(workers, 0)
    assert all(isinstance(e, sync_hook.RLKernelSyncError) and "precheck" in str(e) for e in errors)
