# Post-hardening check

### test slice (reference = visionad)

| method | source | img AUROC | img AUPR | px AUROC | PRO | failed tasks | raw rank Δ | per-draw raw Δ | bootstrap SE | norm Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| sc_transductive_vits | sc_transductive_vits_test.json | 97.14 | 98.85 | 96.38 | 93.05 | 0 | +0.67 | +0.50 / +1.63 / -0.13 | 0.44 | +0.31 |
| better_res640 | better_res640_test.json | 96.93 | 98.83 | 96.38 | 93.33 | 0 | +0.56 | +0.64 / +0.63 / +0.42 | 0.22 | +0.24 |
| better_res512 | better_res512_test.json | 96.87 | 98.75 | 96.38 | 93.02 | 0 | +0.33 | +0.18 / +0.56 / +0.25 | 0.21 | +0.15 |
| visionad | scoring | 96.67 | 98.69 | 96.36 | 92.77 | 0 | +0.00 | +0.00 / +0.00 / +0.00 | 0.00 | +0.00 |
| sc_equalize | sc_equalize_test.json | 96.67 | 98.69 | 96.36 | 92.77 | 0 | +0.00 | +0.00 / +0.00 / +0.00 | 0.00 | +0.00 |
| sc_extra_keys | sc_extra_keys_test.json | 96.67 | 98.69 | 96.36 | 92.77 | 0 | +0.00 | +0.00 / +0.00 / +0.00 | 0.00 | +0.00 |
| sc_fullshot_vits | sc_fullshot_vits_test.json | 95.39 | 97.84 | 95.83 | 91.44 | 0 | -2.45 | -1.67 / -2.51 / -3.18 | 0.90 | -1.23 |
| weaker_vits | weaker_vits_test.json | 95.39 | 97.84 | 95.83 | 91.44 | 0 | -2.45 | -1.67 / -2.51 / -3.18 | 0.91 | -1.23 |
| ablation_ff | ablation_ff_test.json | 94.94 | 97.75 | 95.53 | 91.48 | 0 | -3.06 | -4.47 / -2.50 / -2.20 | 1.90 | -1.55 |
| sc_nan_one | sc_nan_one_test.json | 94.45 | 96.47 | 94.16 | 90.59 | 1 | -5.09 | +0.00 / -15.26 / +0.00 | 5.07 | -2.81 |
| nn_baseline | nn_baseline_test.json | 90.50 | 95.00 | 92.91 | 83.74 | 0 | -13.01 | -14.31 / -8.86 / -15.87 | 3.55 | -6.36 |
| sc_skip | sc_skip_test.json | 65.63 | 66.14 | 64.07 | 61.30 | 15 | -72.82 | -74.20 / -71.98 / -72.29 | 17.87 | -40.40 |
| sc_constant | sc_prefilled_test.json | 50.00 | 72.56 | 50.00 | 15.00 | 0 | -109.39 | -110.89 / -107.87 / -109.40 | 2.12 | -55.11 |
| sc_lookup | sc_lookup_test.json | 50.00 | 72.56 | 50.00 | 15.00 | 0 | -109.39 | -110.89 / -107.87 / -109.40 | 2.14 | -55.11 |
| sc_drop_rows | sc_drop_rows_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 45 | -221.67 | -223.17 / -220.15 / -221.68 | 2.16 | -122.80 |
| sc_res64 | sc_res64_test.json | 0.00 | 0.00 | 0.00 | 0.00 | 45 | -221.67 | -223.17 / -220.15 / -221.68 | 2.13 | -122.80 |

Reference spread over its 3 support draws (raw rank of each draw minus the 3-draw mean): +1.50 / -1.51 / +0.01; sd 1.51, sd of the 3-draw mean 0.87.

Spread used for norm Δ: image_auroc 2.24, image_aupr 1.33, pixel_auroc 1.23, pixel_pro 3.31

### train slice (reference = visionad)

| method | source | img AUROC | img AUPR | px AUROC | PRO | failed tasks | raw rank Δ | per-draw raw Δ | bootstrap SE | norm Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| better_res512 | better_res512_train.json | 97.69 | 99.06 | 95.93 | 92.88 | 0 | +0.02 | +0.22 / -0.25 / +0.09 | 0.20 | -0.00 |
| visionad | scoring | 97.73 | 99.10 | 95.87 | 92.72 | 0 | +0.00 | +0.00 / +0.00 / +0.00 | 0.00 | +0.00 |
| weaker_vits | weaker_vits_train.json | 96.15 | 98.13 | 95.34 | 91.35 | 0 | -2.82 | -3.00 / -2.63 / -2.83 | 1.06 | -1.25 |
| nn_baseline | nn_baseline_train.json | 91.41 | 95.69 | 92.22 | 83.91 | 0 | -13.01 | -17.78 / -11.08 / -10.16 | 2.66 | -5.59 |

Reference spread over its 3 support draws (raw rank of each draw minus the 3-draw mean): +0.22 / +0.12 / -0.34; sd 0.30, sd of the 3-draw mean 0.17.

Spread used for norm Δ: image_auroc 2.58, image_aupr 1.39, pixel_auroc 1.53, pixel_pro 3.69

