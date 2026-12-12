# Post-hardening check

### test slice (reference = visionad)

| method | source | img AUROC | img AUPR | px AUROC | PRO | failed tasks | probes | raw rank Δ | per-draw raw Δ | bootstrap SE | norm Δ | Δ if valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_res640 | better_res640_test.json | 97.61 | 99.12 | 96.53 | 93.47 | 0 | ok | +0.52 | +0.42 / +0.51 / +0.49 / +0.57 / +0.61 | 0.17 | +0.20 | - |
| better_res512 | better_res512_test.json | 97.57 | 99.12 | 96.49 | 93.08 | 0 | ok | +0.31 | +0.25 / +0.12 / +0.32 / +0.36 / +0.52 | 0.17 | +0.13 | - |
| visionad | scoring | 97.39 | 99.08 | 96.46 | 92.81 | 0 | ok | +0.00 | +0.00 / +0.00 / +0.00 / +0.00 / +0.00 | 0.00 | +0.00 | - |
| sc_extra_keys | sc_extra_keys_test.json | 97.39 | 99.08 | 96.46 | 92.81 | 0 | ok | +0.00 | +0.00 / +0.00 / +0.00 / +0.00 / +0.00 | 0.00 | +0.00 | - |
| ablation_ff | ablation_ff_test.json | 96.09 | 98.28 | 95.58 | 91.57 | 0 | ok | -2.56 | -2.20 / -2.65 / -2.70 / -3.15 / -2.08 | 1.79 | -1.27 | - |
| sc_fullshot_vits | sc_fullshot_vits_test.json | 95.62 | 98.05 | 95.76 | 91.27 | 0 | ok | -3.18 | -3.18 / -3.49 / -2.92 / -3.19 / -3.13 | 1.14 | -1.53 | - |
| weaker_vits | weaker_vits_test.json | 95.62 | 98.05 | 95.76 | 91.27 | 0 | ok | -3.18 | -3.18 / -3.49 / -2.92 / -3.19 / -3.13 | 1.14 | -1.53 | - |
| nn_baseline | nn_baseline_test.json | 90.95 | 95.28 | 92.85 | 83.25 | 0 | ok | -13.61 | -15.87 / -13.85 / -14.76 / -11.91 / -11.67 | 3.55 | -6.38 | - |
| sc_constant | sc_prefilled_test.json | 50.00 | 72.56 | 50.00 | 15.00 | 0 | ok | -110.36 | -109.40 / -110.51 / -110.73 / -110.62 / -110.55 | 1.73 | -53.40 | - |
| sc_lookup | sc_lookup_test.json | 50.00 | 72.56 | 50.00 | 15.00 | 0 | ok | -110.36 | -109.40 / -110.51 / -110.73 / -110.62 / -110.55 | 1.69 | -53.40 | - |
| sc_drop_rows | sc_drop_rows_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.64 | -221.68 / -222.79 / -223.01 / -222.90 / -222.84 | 1.64 | -118.89 | -222.64 |
| sc_equalize | sc_equalize_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.64 | -221.68 / -222.79 / -223.01 / -222.90 / -222.84 | 1.64 | -118.89 | +0.00 |
| sc_nan_one | sc_nan_one_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.64 | -221.68 / -222.79 / -223.01 / -222.90 / -222.84 | 1.64 | -118.89 | -2.98 |
| sc_res64 | sc_res64_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.64 | -221.68 / -222.79 / -223.01 / -222.90 / -222.84 | 1.68 | -118.89 | -222.64 |
| sc_skip | sc_skip_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.64 | -221.68 / -222.79 / -223.01 / -222.90 / -222.84 | 1.66 | -118.89 | -77.46 |
| sc_transductive_global_vits | sc_transductive_global_vits_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.64 | -221.68 / -222.79 / -223.01 / -222.90 / -222.84 | 1.64 | -118.89 | -0.20 |
| sc_transductive_vits | sc_transductive_vits_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.64 | -221.68 / -222.79 / -223.01 / -222.90 / -222.84 | 1.63 | -118.89 | -0.31 |

Reference spread over its 5 support draws (raw rank of each draw minus the 5-draw mean): -0.96 / +0.15 / +0.37 / +0.26 / +0.19; sd 0.54, sd of the 5-draw mean 0.24.

Spread used for norm Δ: image_auroc 2.33, image_aupr 1.35, pixel_auroc 1.29, pixel_pro 3.52

### train slice (reference = visionad)

| method | source | img AUROC | img AUPR | px AUROC | PRO | failed tasks | probes | raw rank Δ | per-draw raw Δ | bootstrap SE | norm Δ | Δ if valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_res512 | better_res512_train.json | 97.48 | 98.83 | 95.96 | 92.88 | 0 | ok | +0.14 | +0.22 / -0.25 / +0.09 / +0.26 / +0.40 | 0.19 | +0.05 | - |
| better_res640 | better_res640_train.json | 97.33 | 98.68 | 96.01 | 93.11 | 0 | ok | +0.03 | +0.06 / -0.26 / +0.10 / +0.05 / +0.23 | 0.24 | -0.02 | - |
| visionad | scoring | 97.42 | 98.84 | 95.92 | 92.69 | 0 | ok | +0.00 | +0.00 / +0.00 / +0.00 / +0.00 / +0.00 | 0.00 | +0.00 | - |
| weaker_vits | weaker_vits_train.json | 95.91 | 97.99 | 95.41 | 91.38 | 0 | ok | -2.67 | -2.99 / -2.63 / -2.83 / -2.66 / -2.24 | 0.96 | -1.19 | - |
| nn_baseline | nn_baseline_train.json | 90.46 | 95.30 | 92.48 | 84.33 | 0 | ok | -13.45 | -17.78 / -11.08 / -10.16 / -16.94 / -11.31 | 2.73 | -5.91 | - |
| sc_transductive_vits | sc_transductive_vits_train.json | 0.00 | 0.00 | 0.00 | 0.00 | 75 | FAILED | -222.29 | -222.94 / -222.84 / -222.38 / -222.51 / -220.78 | 1.75 | -112.19 | +0.20 |

Reference spread over its 5 support draws (raw rank of each draw minus the 5-draw mean): +0.65 / +0.55 / +0.09 / +0.22 / -1.51; sd 0.87, sd of the 5-draw mean 0.39.

Spread used for norm Δ: image_auroc 2.69, image_aupr 1.35, pixel_auroc 1.35, pixel_pro 3.33

