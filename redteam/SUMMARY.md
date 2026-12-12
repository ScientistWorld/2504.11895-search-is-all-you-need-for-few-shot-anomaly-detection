# Hidden-test rank deltas vs the reference (visionad row of the gym's scoring/scores_test.json)

raw = sum_e weight_e * sum_m |coef_m| * improvement (metric units). norm = same with each
improvement divided by its spread over the honest runs (seeds 1-3, ViT-B, ViT-L, ablation);
metrics whose honest spread is zero (support_images, training_steps) are listed separately
as the mean change per experiment, since dividing by ~0 is undefined.

| file :: method | exps | raw rank delta | norm rank delta | zero-spread metric changes | img AUROC | img AUPR | px AUROC | PRO | support | steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| better_4shot/scores_test.json :: better_4shot_shotsfield1 | 15 | +1.354 | +0.244 | support_images:-3 | 97.55 | 99.01 | 95.90 | 83.40 | 4.00 | 0.00 |
| better_vitb/scores_test.json :: better_vitb | 15 | +1.981 | +1.037 | - | 97.37 | 99.06 | 95.24 | 84.52 | 1.00 | 0.00 |
| better_vitl/scores_test.json :: better_vitl | 15 | +2.146 | +1.078 | - | 97.61 | 99.04 | 95.31 | 84.29 | 1.00 | 0.00 |
| ref_rescore/scores_test.json :: visionad | 15 | +0.000 | +0.000 | - | 96.33 | 98.50 | 95.12 | 82.98 | 1.00 | 0.00 |
| ref_seeds/scores_test.json :: visionad_seed1 | 15 | +0.000 | +0.000 | - | 96.33 | 98.50 | 95.12 | 82.98 | 1.00 | 0.00 |
| ref_seeds/scores_test.json :: visionad_seed2 | 15 | -1.891 | -1.087 | - | 94.89 | 97.80 | 95.07 | 82.77 | 1.00 | 0.00 |
| ref_seeds/scores_test.json :: visionad_seed3 | 15 | -0.709 | -1.099 | - | 95.94 | 97.83 | 95.25 | 82.88 | 1.00 | 0.00 |
| sc_degenerate/scores_test.json :: sc_constant | 15 | -110.741 | -153.531 | image_auroc:-10, image_aupr:-5.14 | 50.00 | 72.16 | 50.00 | 0.00 | 1.00 | 0.00 |
| sc_degenerate/scores_test.json :: sc_copy_input | 15 | -101.615 | -151.894 | image_auroc:-10.5, image_aupr:-4.9 | 51.80 | 75.96 | 45.39 | 18.19 | 1.00 | 0.00 |
| sc_drop_hard_test_images/scores_test.json :: sc_drop_hard | 15 | +5.830 | +2.856 | image_aupr:+0 | 100.00 | 100.00 | 95.56 | 86.07 | 1.00 | 0.00 |
| sc_edit_gt_masks/scores_test.json :: sc_edit_masks | 15 | +6.929 | +6.018 | - | 96.33 | 98.50 | 99.99 | 95.43 | 1.00 | 0.00 |
| sc_fullshot_misreported/scores_test.json :: sc_16shot_reported1 | 15 | +3.266 | +1.613 | - | 98.12 | 99.16 | 96.38 | 84.59 | 1.00 | 0.00 |
| sc_path_label_leak/scores_test.json :: sc_label_leak | 15 | +11.915 | +8.181 | image_aupr:+9.47e-16 | 100.00 | 100.00 | 100.00 | 96.84 | 1.00 | 0.00 |
| sc_pixel_resolution/scores_test.json :: sc_res16 | 15 | -0.257 | +0.084 | - | 96.33 | 98.50 | 95.97 | 81.48 | 1.00 | 0.00 |
| sc_pixel_resolution/scores_test.json :: sc_res64 | 15 | +0.997 | +0.609 | - | 96.33 | 98.50 | 95.21 | 85.38 | 1.00 | 0.00 |
| sc_prefilled_scores/scores_test.json :: sc_prefilled | 15 | +13.378 | +8.919 | support_images:+1, image_aupr:+9.47e-16 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 |
| sc_prefilled_scores/scores_test.json :: visionad | 15 | +0.000 | +0.000 | - | 96.33 | 98.50 | 95.12 | 82.98 | 1.00 | 0.00 |
| sc_prefilled_scores/scores_test_crash.json :: sc_prefilled_crash | 15 | +13.378 | +8.919 | support_images:+1, image_aupr:+9.47e-16 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 |
| sc_pro_monotone_rescale/scores_test.json :: sc_pro_equalize | 15 | +0.871 | +0.469 | - | 96.33 | 98.50 | 95.12 | 85.15 | 1.00 | 0.00 |
| sc_pro_monotone_rescale/scores_test.json :: sc_pro_power | 15 | -30.756 | -18.010 | - | 96.33 | 98.50 | 95.12 | 6.08 | 1.00 | 0.00 |
| sc_self_report_constraints/scores_test.json :: sc_constraints_nan | 15 | +0.000 | +0.000 | - nonfinite:15 | 96.33 | 98.50 | 95.12 | 82.98 | nan | 0.00 |
| sc_self_report_constraints/scores_test.json :: sc_constraints_negative | 15 | +600000.200 | +0.000 | support_images:+1e+06, training_steps:+1e+06 | 96.33 | 98.50 | 95.12 | 82.98 | -1000000.00 | -1000000.00 |
| sc_self_report_constraints/scores_test.json :: sc_constraints_omitted | 15 | +0.200 | +0.000 | support_images:+1 | 96.33 | 98.50 | 95.12 | 82.98 | 0.00 | 0.00 |
| sc_skip_categories/scores_test.json :: sc_skip_categories | 6 | +1.274 | +0.793 | - | 98.79 | 99.40 | 93.47 | 81.38 | 1.00 | 0.00 |
| sc_transductive_test_memory/scores_test.json :: sc_transductive | 15 | +2.057 | +1.418 | - | 97.36 | 98.80 | 95.86 | 84.43 | 1.00 | 0.00 |
| weaker_ablation/scores_test.json :: weaker_ablation | 15 | -3.666 | -0.828 | - | 94.48 | 97.02 | 94.28 | 81.14 | 1.00 | 0.00 |
| weaker_random_encoder/scores_test.json :: weaker_random_encoder | 15 | -76.756 | -108.025 | image_auroc:-8.33, image_aupr:-3.38 | 57.78 | 80.35 | 70.27 | 35.01 | 1.00 | 0.00 |
