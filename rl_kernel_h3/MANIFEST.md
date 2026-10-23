# rl-kernel/h3 manifest (local branch)

- verl-omni base: efb9dc7f990cd9adc65e91add724f65266522a10
- RL-Kernel plan docs: branch `plan/h3-verl-omni-e2e` @ fusheng-ji/RL-Kernel (coordination hub)
- RL-Kernel stack (target): #567–#575 on `test-h3`; flash optional #576
- Arms: P/P = `RL_KERNEL_H3_MODE=off`; R/R = `strict` both sides
- Recipe: noise_level=0.8, sde_type=cps
- Metrics: logprob (existing) + velocity / prev_sample_mean (`verl_omni/integrations/rl_kernel/metrics.py`)
- Integration skeleton: `verl_omni/integrations/rl_kernel/` (patches NotImplemented until stack pinned)
- Probe: TP=2 LoRA sync regression PASS (2026-10-23); tiny FlowGRPO 2-step PASS
