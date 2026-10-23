# RL-Kernel integration (H3)

Branch `rl-kernel/h3` on the community fork. Baseline experiments use fork `main` unchanged.

## Environment

| Variable | Purpose |
| --- | --- |
| `RL_KERNEL_H3_MODE` | `off` (P/P), `strict` (R/R), `audit` |
| `RL_KERNEL_H3_MANIFEST` | JSON pinning RL-Kernel and verl-omni SHAs |
| `RL_KERNEL_H3_READBACK` | `1` to log requested vs actual backends |

## Modules

- `manifest.py` — load pinned versions
- `actor_patch.py` — Diffusers H3 block strict path (before FSDP)
- `rollout_patch.py` — vLLM-Omni H3 layer replacements
- `metrics.py` — velocity / prev_sample_mean bitwise comparators

Implementation is staged; hooks are no-ops until RL-Kernel stack SHAs are wired.

Coordination docs: RL-Kernel `docs/plans/h3-verl-omni-e2e/` on branch `plan/h3-verl-omni-e2e`.
