# SPDX-License-Identifier: Apache-2.0
"""The R/R worker extension: the ``worker_extension_cls`` override path, the composed worker class,
the fail-closed info RPC, and the strict transition installed on import."""

import ast
import importlib
import inspect
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from rl_engine.integrations.engines.rollout.vllm import h3_omni_worker
from rl_engine.integrations.engines.rollout.vllm.h3_omni_worker import H3OmniWorkerExtension
from verl.workers.rollout.vllm_rollout.utils import build_cli_args_from_config
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm_omni.diffusion.worker.diffusion_worker import (
    CustomPipelineWorkerExtension,
    DiffusionWorker,
    WorkerWrapperBase,
)
from vllm_omni.engine.arg_utils import OmniEngineArgs

from verl_omni.integrations.rl_kernel.rollout import sync_hook
from verl_omni.integrations.rl_kernel.rollout import transition as rlk_transition
from verl_omni.integrations.rl_kernel.rollout import worker_extension as wx
from verl_omni.workers.rollout.vllm_rollout import vllm_omni_async_server as omni_server
from verl_omni.workers.rollout.vllm_rollout import vllm_omni_diffusion_strategy as strategy
from verl_omni.workers.rollout.vllm_rollout.utils import vLLMOmniColocateWorkerExtension
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_strategy_base import OmniStrategyBase

QUALNAME = wx.EXTENSION_QUALNAME


@pytest.fixture(autouse=True)
def _upstream_transition(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_H3_MODE", raising=False)
    rlk_transition.uninstall_strict_transition()
    yield
    rlk_transition.uninstall_strict_transition()


def test_qualname_resolves_and_matches_the_sync_hook():
    assert QUALNAME == sync_hook.EXTENSION_QUALNAME
    module, _, name = QUALNAME.rpartition(".")
    assert getattr(importlib.import_module(module), name) is wx.RLKernelH3OmniWorkerExtension


def test_engine_kwargs_override_comes_after_the_stock_extension_in_verls_launch_args():
    """verl builds ``{"worker_extension_cls": stock, ..., **engine_kwargs}``: the override wins."""

    tree = ast.parse(inspect.getsource(vLLMHttpServer.launch_server).lstrip())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        keys = [k.value if isinstance(k, ast.Constant) else None for k in node.keys]
        if "worker_extension_cls" not in keys:
            continue
        spread = [
            i
            for i, (k, v) in enumerate(zip(node.keys, node.values, strict=False))
            if k is None and ast.unparse(v) == "engine_kwargs"
        ]
        assert spread and spread[-1] > keys.index("worker_extension_cls")
        break
    else:
        pytest.fail("verl's launch_server no longer builds the args dict with worker_extension_cls")
    # The omni server swaps verl's managed-arg check for the strategy hook, which keeps the key.
    assert omni_server.vLLMOmniHttpServer._preprocess_engine_kwargs is not vLLMHttpServer._preprocess_engine_kwargs
    assert strategy.DiffusionStrategy.preprocess_engine_kwargs is OmniStrategyBase.preprocess_engine_kwargs
    kwargs = {"worker_extension_cls": QUALNAME, "output_mode": "diffusion"}
    OmniStrategyBase.preprocess_engine_kwargs(None, kwargs)
    assert kwargs == {"worker_extension_cls": QUALNAME}


def test_override_survives_the_cli_round_trip_and_diffusion_ingress():
    engine_kwargs = {"worker_extension_cls": QUALNAME}  # rollout.engine_kwargs.vllm_omni
    args = {
        "dtype": "bfloat16",
        "load_format": "safetensors",
        "distributed_executor_backend": "mp",
        "worker_extension_cls": strategy._GPU_WORKER_EXTENSION,
        "enforce_eager": True,
        "tensor_parallel_size": 4,
        **engine_kwargs,
    }
    parser = FlexibleArgumentParser(description="vLLM-Omni CLI")
    subparsers = parser.add_subparsers(required=False, dest="subparser")
    for module in omni_server.vLLMOmniHttpServer._get_cli_modules(None):
        for cmd in module.cmd_init():
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
    namespace = parser.parse_args(args=["serve", "/models/h3"] + build_cli_args_from_config(args))
    namespace.model = namespace.model_tag
    assert namespace.worker_extension_cls == QUALNAME
    engine_args = omni_server._drop_defaulted_engine_args(asdict(OmniEngineArgs.from_cli_args(namespace)))
    assert engine_args["worker_extension_cls"] == QUALNAME
    assert "worker_extension_cls" in strategy._diffusion_ingress_allowed_fields()


def test_vllm_omni_composes_the_worker_with_both_extensions():
    wrapper = SimpleNamespace(
        base_worker_class=DiffusionWorker, worker_extension_cls=QUALNAME, uses_custom_pipeline=True
    )
    worker_class = WorkerWrapperBase._prepare_worker_class(wrapper)
    mro = worker_class.__mro__
    assert mro[1] is wx.RLKernelH3OmniWorkerExtension
    for base in (
        vLLMOmniColocateWorkerExtension,
        CustomPipelineWorkerExtension,
        H3OmniWorkerExtension,
        DiffusionWorker,
    ):
        assert base in mro
    for method in (
        "re_init_pipeline",
        "update_weights_from_ipc",
        "rlk_h3_install",
        "rlk_h3_load_lora",
        "rlk_h3_lora_digests",
        "rlk_h3_report",
        "rlk_h3_extension_info",
    ):
        assert callable(getattr(worker_class, method)), method
    assert worker_class.update_weights_from_ipc is wx.RLKernelH3OmniWorkerExtension.update_weights_from_ipc


def _fake_worker(bound=False):
    worker = object.__new__(wx.RLKernelH3OmniWorkerExtension)
    worker._rlk_h3 = object() if bound else None
    return worker


def _single_rank(monkeypatch):
    monkeypatch.setattr(
        h3_omni_worker, "_gather", lambda mine: ([mine.get("result")], {} if mine["ok"] else {0: mine["error"]})
    )
    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ps, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))


def test_extension_info_reports_class_and_transition(monkeypatch):
    _single_rank(monkeypatch)
    (info,) = _fake_worker().rlk_h3_extension_info()
    assert info["extension"] == QUALNAME and info["is_rl_kernel_extension"]
    assert info["transition_contract"] is None and not info["strict_mode"] and not info["bound"]
    monkeypatch.setenv("RL_KERNEL_H3_MODE", "strict")
    rlk_transition.install_strict_transition()
    (info,) = _fake_worker(bound=True).rlk_h3_extension_info()
    assert info["transition_contract"] == rlk_transition.EXPECTED_CONTRACT and info["strict_mode"] and info["bound"]


def test_stock_lora_sync_is_refused_once_bound():
    with patch.object(vLLMOmniColocateWorkerExtension, "update_weights_from_ipc", return_value="stock") as stock:
        assert _fake_worker().update_weights_from_ipc(peft_config={"r": 8}) == "stock"
        stock.assert_called_once_with(peft_config={"r": 8})
        with pytest.raises(RuntimeError, match="rlk_h3_load_lora"):
            _fake_worker(bound=True).update_weights_from_ipc(peft_config={"r": 8})
        assert stock.call_count == 1


@pytest.mark.parametrize("mode,expected", [(None, None), ("off", None), ("strict", "h3-cps-transition-v1")])
def test_importing_the_extension_installs_the_transition_in_strict_mode_only(monkeypatch, mode, expected):
    if mode is not None:
        monkeypatch.setenv("RL_KERNEL_H3_MODE", mode)
    importlib.reload(wx)
    assert rlk_transition.installed_transition_contract() == expected
