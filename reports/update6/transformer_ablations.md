# Feature-family ablations: Transformer + DeepSurv (5 games), validation season 2022-23

Full model (tf_len5, 3-seed ensemble) C-index: **0.779**. Each row refits the model without one family (same seeds, settings and training seasons). `c_drop` > 0 means the family helps; the paired 95% CI comes from scoring both models on the same 200 bootstrap resamples of players. A CI that excludes 0 is a reliable contribution. The test season was not used.

| removed | run | seeds | c_without | c_drop | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| Injury history | tf5_no_history | 3 | 0.728 | 0.051 | 0.020 | 0.082 |
| Workload (summary features and raw games) | tf5_no_workload | 3 | 0.767 | 0.012 | -0.003 | 0.027 |
| Workload summary features only (raw games kept) | tf5_no_workload_summary | 3 | 0.778 | 0.001 | -0.005 | 0.007 |
| Schedule (tabular and per-game) | tf5_no_schedule | 3 | 0.782 | -0.003 | -0.007 | 0.002 |
| Travel (tabular and per-game) | tf5_no_travel | 3 | 0.781 | -0.002 | -0.007 | 0.002 |
| Player characteristics | tf5_no_bio | 3 | 0.784 | -0.005 | -0.010 | 0.001 |
