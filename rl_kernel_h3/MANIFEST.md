# rl-kernel/h3 manifest (local branch, not pushed)

- verl-omni base: efb9dc7f990cd9adc65e91add724f65266522a10
- RL-Kernel: branch feat/h3-projection-rows @ 3974ee29f7bb98ffb5ad90101e2c63af54bdcfc1
- Arms: P/P = `H3RuntimePolicy(mode="off")` (provider both sides); R/R = `mode="strict"` (RL-Kernel both sides)
- Recipe: noise_level=0.8, sde_type=cps (verl_omni/pipelines/schedulers/flow_match_sde.py)
- Metric: per-step rollout vs train max_abs_diff of velocity / prev_sample_mean (tools/validation/models/h3_dual_trajectory.py)
- Hardware: H100 (mcml-hgx-h100-94x4), torch 2.13+cu130
