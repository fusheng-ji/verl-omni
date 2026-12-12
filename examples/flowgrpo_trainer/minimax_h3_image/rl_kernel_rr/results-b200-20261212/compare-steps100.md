| metric | stock (T22, FSDP2 + vLLM-Omni) | R/R (RL-Kernel actor + strict rollout) |
|---|---|---|
| median step s (steps 2+) | 56.03 | 52.25 |
| median gen (rollout) s (steps 2+) | 11.40 | 10.57 |
| median old_log_prob s (steps 2+) | 11.84 | 5.73 |
| median update_actor s (steps 2+) | 17.03 | 29.07 |
| median update_weights (LoRA sync) s (steps 2+) | 15.12 | 6.39 |
| step 1 s | 157.51 | 176.27 |
| total step time s | 5717.4 | 5345.1 |
| logprob |diff| max per step | median 4.57e-04, max 9.80e-03 | median 0.00, max 0.00 |
| logprob |diff| mean per step | median 9.26e-05, max 2.88e-04 | median 0.00, max 0.00 |
| reward mean, 20-step blocks | -0.2213, -0.1743, -0.0992, -0.0315, -0.0254 | -0.2099, -0.1327, -0.0563, -0.0246, -0.0218 |
| reward mean step 1 | -0.2110 | -0.2113 |
| peak GPU memory of the run (smi peak - pre-run reading) | 68,710 MiB (GPUs: 68,692, 68,644, 68,710, 68,280) | 78,372 MiB (GPUs: 78,372, 78,310, 78,372, 78,310) |
| peak host memory used (peak / before run) MiB | 541,204 / 77,022 | 438,050 / 67,338 |

R/R gate: 100 of 100 steps pass; 6400.0 (sample, SDE step) replays compared; mismatches input 0.0, velocity 0.0, mean 0.0; train-pass compared 3200.0, mismatches velocity 0.0, mean 0.0.
Gates: stock {'no_nonfinite_grad_step': True, 'step_timing_finite': True, 'steps_1_to_N_logged_once': True, 'train_exit_0': True}; R/R {'no_nonfinite_grad_step': True, 'rr_gate_pass_every_step': True, 'step_timing_finite': True, 'steps_1_to_N_logged_once': True, 'train_exit_0': True}
