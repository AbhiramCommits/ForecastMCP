# ForecastMCP benchmark summary

Benchmark run id: `benchmark`
Bootstrap resamples: 1000 (seed 42). All metrics are means over eligible series; brackets are 95% percentile bootstrap CIs from series-level resampling.

## Datasets

| dataset | series | freq | horizon | windows |
|---|---:|---|---:|---:|
| m5_items | 100 | D | 28 | 6 |
| m4_daily | 23 | D | 28 | 6 |
| synthetic_supply | 50 | D | 28 | 6 |

## m5_items

| model | WQL | CRPS | MASE | cov@50 | cov@80 | cov@90 | median latency (ms) | est. cost/call (USD) |
|---|---|---|---|---|---|---|---:|---:|
| autoets | 8.7544 [7.8877, 9.7429] | 1.6020 [1.3990, 1.8292] | 0.8685 [0.8123, 0.9286] | 0.575 [0.541, 0.608] | 0.854 [0.833, 0.874] | 0.917 [0.903, 0.931] | 185.3 | 0.000600 |
| autotheta | 8.8605 [7.9696, 9.8503] | 1.6259 [1.4190, 1.8588] | 0.8753 [0.8185, 0.9356] | 0.603 [0.572, 0.635] | 0.854 [0.834, 0.873] | 0.916 [0.901, 0.929] | 370.6 | 0.000500 |
| chronos | 8.2436 [7.3711, 9.2151] | 1.5051 [1.3076, 1.7088] | 0.9156 [0.8600, 0.9780] | 0.542 [0.515, 0.570] | 0.818 [0.797, 0.838] | 0.896 [0.876, 0.913] | 656.6 | 0.000400 |
| chronos-lora-v1 | 7.9584 [7.1851, 8.8534] | 1.4901 [1.2881, 1.6979] | 0.8944 [0.8376, 0.9583] | 0.576 [0.548, 0.603] | 0.826 [0.805, 0.847] | 0.905 [0.887, 0.921] | 901.3 | 0.000420 |
| ensemble_best_on_backtest | 8.2281 [7.4136, 9.1326] | 1.5068 [1.3046, 1.7172] | 0.8714 [0.8107, 0.9364] | 0.590 [0.567, 0.613] | 0.838 [0.819, 0.855] | 0.914 [0.900, 0.926] | 2114.2 | 0.001940 |
| ensemble_inverse_error | 8.5069 [7.6660, 9.4089] | 1.5438 [1.3537, 1.7555] | 0.8561 [0.8005, 0.9175] | 0.639 [0.615, 0.664] | 0.885 [0.871, 0.900] | 0.938 [0.929, 0.947] | 2114.2 | 0.001940 |
| ensemble_vincentization | 8.6474 [7.8003, 9.5724] | 1.5696 [1.3756, 1.7855] | 0.8593 [0.8037, 0.9208] | 0.659 [0.634, 0.683] | 0.893 [0.880, 0.906] | 0.943 [0.934, 0.950] | 2114.2 | 0.001940 |
| seasonal_naive | 12.5521 [11.3321, 13.9780] | 2.2182 [1.9595, 2.4981] | 1.0659 [0.9921, 1.1418] | 0.742 [0.718, 0.765] | 0.916 [0.904, 0.928] | 0.960 [0.952, 0.968] | 0.3 | 0.000020 |

Best single model by mean WQL: `chronos-lora-v1`.

## m4_daily

| model | WQL | CRPS | MASE | cov@50 | cov@80 | cov@90 | median latency (ms) | est. cost/call (USD) |
|---|---|---|---|---|---|---|---:|---:|
| autoets | 0.5834 [0.3694, 0.8575] | 146.7353 [97.3731, 210.7725] | 1.7018 [1.2997, 2.1412] | 0.617 [0.521, 0.714] | 0.823 [0.750, 0.889] | 0.889 [0.826, 0.943] | 440.6 | 0.000600 |
| autotheta | 0.6529 [0.4144, 0.9560] | 161.2559 [106.4531, 235.1444] | 1.7968 [1.3780, 2.2915] | 0.584 [0.481, 0.687] | 0.775 [0.685, 0.856] | 0.844 [0.767, 0.913] | 162.7 | 0.000500 |
| chronos | 0.4668 [0.3197, 0.6531] | 120.2511 [82.9729, 168.4689] | 1.8009 [1.3643, 2.2457] | 0.392 [0.337, 0.447] | 0.661 [0.590, 0.726] | 0.778 [0.712, 0.838] | 916.3 | 0.000400 |
| ensemble_best_on_backtest | 0.4938 [0.3286, 0.7058] | 125.0673 [84.9655, 181.1951] | 1.7098 [1.2995, 2.1631] | 0.411 [0.358, 0.463] | 0.685 [0.609, 0.751] | 0.808 [0.739, 0.864] | 1520.2 | 0.001520 |
| ensemble_inverse_error | 0.5488 [0.3653, 0.7760] | 137.7917 [95.9185, 194.8356] | 1.7333 [1.3166, 2.2124] | 0.592 [0.496, 0.691] | 0.790 [0.720, 0.859] | 0.871 [0.813, 0.923] | 1520.2 | 0.001520 |
| ensemble_vincentization | 0.5637 [0.3749, 0.7942] | 141.2813 [98.0175, 199.1012] | 1.7489 [1.3276, 2.2349] | 0.600 [0.500, 0.701] | 0.793 [0.719, 0.861] | 0.872 [0.814, 0.925] | 1520.2 | 0.001520 |
| seasonal_naive | 0.7038 [0.4606, 0.9991] | 174.4503 [119.8649, 247.5335] | 2.1228 [1.5543, 2.7570] | 0.580 [0.468, 0.692] | 0.772 [0.667, 0.867] | 0.839 [0.750, 0.918] | 0.6 | 0.000020 |

Best single model by mean WQL: `chronos`.

## synthetic_supply

| model | WQL | CRPS | MASE | cov@50 | cov@80 | cov@90 | median latency (ms) | est. cost/call (USD) |
|---|---|---|---|---|---|---|---:|---:|
| autoets | 2.5660 [1.9077, 3.2701] | 50.3344 [36.5300, 65.9401] | 0.8846 [0.8247, 0.9459] | 0.525 [0.472, 0.573] | 0.843 [0.818, 0.867] | 0.921 [0.906, 0.936] | 491.9 | 0.000600 |
| autotheta | 2.6127 [1.9607, 3.3195] | 50.8180 [37.1263, 66.4747] | 0.9121 [0.8536, 0.9775] | 0.514 [0.465, 0.560] | 0.816 [0.789, 0.842] | 0.907 [0.892, 0.922] | 478.2 | 0.000500 |
| chronos | 2.5643 [1.9383, 3.2437] | 49.8734 [36.5529, 65.5745] | 0.9451 [0.8920, 1.0020] | 0.507 [0.489, 0.525] | 0.812 [0.798, 0.823] | 0.901 [0.891, 0.910] | 780.5 | 0.000400 |
| ensemble_best_on_backtest | 2.5908 [1.9251, 3.3043] | 50.8355 [36.7356, 67.2528] | 0.8928 [0.8330, 0.9571] | 0.530 [0.487, 0.570] | 0.840 [0.821, 0.859] | 0.919 [0.906, 0.932] | 1751.3 | 0.001550 |
| ensemble_inverse_error | 2.6488 [1.9856, 3.3651] | 51.1807 [37.4310, 67.1990] | 0.9041 [0.8477, 0.9622] | 0.585 [0.551, 0.618] | 0.872 [0.854, 0.889] | 0.942 [0.933, 0.950] | 1751.3 | 0.001550 |
| ensemble_vincentization | 2.7021 [2.0249, 3.4270] | 52.1678 [38.1529, 68.4647] | 0.9166 [0.8594, 0.9760] | 0.597 [0.565, 0.628] | 0.875 [0.858, 0.892] | 0.942 [0.933, 0.951] | 1751.3 | 0.001550 |
| seasonal_naive | 3.7609 [2.8908, 4.7105] | 72.4164 [53.5273, 93.8400] | 1.1554 [1.0864, 1.2340] | 0.701 [0.672, 0.728] | 0.900 [0.885, 0.915] | 0.948 [0.939, 0.956] | 0.4 | 0.000020 |
| seasonal_naive_cov | 3.3833 [2.5122, 4.3287] | 64.5833 [46.6067, 85.6248] | 1.0968 [1.0280, 1.1682] | 0.462 [0.443, 0.484] | 0.734 [0.703, 0.763] | 0.840 [0.817, 0.863] | 0.3 | 0.000030 |

Best single model by mean WQL: `chronos`.

## Zero-shot vs LoRA fine-tuned (independent compare run)

Evaluated 100 series over 6 frozen windows. Delta is fine-tuned minus zero-shot; negative is better for error metrics. Paired bootstrap significance for the benchmark run is in the deltas table below.

| metric | zero-shot | fine-tuned | delta |
|---|---|---|---|
| WQL | 6.5994 | 6.3777 | -0.2217 |
| CRPS | 1.4688 | 1.4552 | -0.0137 |
| MASE | 0.9156 | 0.8944 | -0.0212 |
| coverage_80 | 0.8176 | 0.8265 | +0.0089 |
| coverage_90 | 0.8958 | 0.9053 | +0.0095 |

## Paired bootstrap deltas

| dataset | comparison | metric | delta (A-B) | 95% CI | crosses zero |
|---|---|---|---:|---|---|
| m5_items | zero_shot_vs_lora (chronos-lora-v1 - chronos) | WQL | -0.2852 | [-0.4918, -0.1285] | False |
| m5_items | zero_shot_vs_lora (chronos-lora-v1 - chronos) | CRPS | -0.0150 | [-0.0271, -0.0032] | False |
| m5_items | zero_shot_vs_lora (chronos-lora-v1 - chronos) | MASE | -0.0212 | [-0.0301, -0.0126] | False |
| m5_items | zero_shot_vs_lora (chronos-lora-v1 - chronos) | coverage_80 | +0.0089 | [+0.0005, +0.0195] | False |
| m5_items | ensemble_vs_best_single (ensemble_best_on_backtest - chronos-lora-v1) | WQL | +0.2697 | [+0.0927, +0.5120] | False |
| m5_items | ensemble_vs_best_single (ensemble_best_on_backtest - chronos-lora-v1) | CRPS | +0.0167 | [+0.0043, +0.0289] | False |
| m5_items | ensemble_vs_best_single (ensemble_best_on_backtest - chronos-lora-v1) | MASE | -0.0230 | [-0.0377, -0.0108] | False |
| m5_items | ensemble_vs_best_single (ensemble_best_on_backtest - chronos-lora-v1) | coverage_80 | +0.0113 | [+0.0059, +0.0177] | False |
| m5_items | ensemble_vs_best_single (ensemble_inverse_error - chronos-lora-v1) | WQL | +0.5486 | [+0.2207, +0.9167] | False |
| m5_items | ensemble_vs_best_single (ensemble_inverse_error - chronos-lora-v1) | CRPS | +0.0536 | [+0.0222, +0.0929] | False |
| m5_items | ensemble_vs_best_single (ensemble_inverse_error - chronos-lora-v1) | MASE | -0.0383 | [-0.0495, -0.0287] | False |
| m5_items | ensemble_vs_best_single (ensemble_inverse_error - chronos-lora-v1) | coverage_80 | +0.0588 | [+0.0400, +0.0788] | False |
| m5_items | ensemble_vs_best_single (ensemble_vincentization - chronos-lora-v1) | WQL | +0.6890 | [+0.3316, +1.0831] | False |
| m5_items | ensemble_vs_best_single (ensemble_vincentization - chronos-lora-v1) | CRPS | +0.0794 | [+0.0429, +0.1245] | False |
| m5_items | ensemble_vs_best_single (ensemble_vincentization - chronos-lora-v1) | MASE | -0.0351 | [-0.0467, -0.0250] | False |
| m5_items | ensemble_vs_best_single (ensemble_vincentization - chronos-lora-v1) | coverage_80 | +0.0663 | [+0.0479, +0.0865] | False |
| m4_daily | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | WQL | +0.0271 | [-0.0036, +0.0673] | True |
| m4_daily | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | CRPS | +4.8163 | [-1.5216, +13.5264] | True |
| m4_daily | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | MASE | -0.0911 | [-0.3378, +0.0585] | True |
| m4_daily | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | coverage_80 | +0.0236 | [+0.0028, +0.0463] | False |
| m4_daily | ensemble_vs_best_single (ensemble_inverse_error - chronos) | WQL | +0.0820 | [+0.0151, +0.1664] | False |
| m4_daily | ensemble_vs_best_single (ensemble_inverse_error - chronos) | CRPS | +17.5407 | [+5.1123, +32.4108] | False |
| m4_daily | ensemble_vs_best_single (ensemble_inverse_error - chronos) | MASE | -0.0676 | [-0.3448, +0.1149] | True |
| m4_daily | ensemble_vs_best_single (ensemble_inverse_error - chronos) | coverage_80 | +0.1289 | [+0.0551, +0.2148] | False |
| m4_daily | ensemble_vs_best_single (ensemble_vincentization - chronos) | WQL | +0.0970 | [+0.0213, +0.1931] | False |
| m4_daily | ensemble_vs_best_single (ensemble_vincentization - chronos) | CRPS | +21.0302 | [+6.9219, +37.6880] | False |
| m4_daily | ensemble_vs_best_single (ensemble_vincentization - chronos) | MASE | -0.0520 | [-0.3340, +0.1381] | True |
| m4_daily | ensemble_vs_best_single (ensemble_vincentization - chronos) | coverage_80 | +0.1315 | [+0.0566, +0.2200] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | WQL | +0.0265 | [-0.0196, +0.0758] | True |
| synthetic_supply | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | CRPS | +0.9621 | [-0.1813, +2.3279] | True |
| synthetic_supply | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | MASE | -0.0523 | [-0.0753, -0.0256] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_best_on_backtest - chronos) | coverage_80 | +0.0283 | [+0.0104, +0.0455] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_inverse_error - chronos) | WQL | +0.0845 | [+0.0361, +0.1407] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_inverse_error - chronos) | CRPS | +1.3073 | [+0.2543, +2.4915] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_inverse_error - chronos) | MASE | -0.0410 | [-0.0621, -0.0202] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_inverse_error - chronos) | coverage_80 | +0.0607 | [+0.0444, +0.0761] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_vincentization - chronos) | WQL | +0.1378 | [+0.0797, +0.2047] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_vincentization - chronos) | CRPS | +2.2944 | [+1.0236, +3.7150] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_vincentization - chronos) | MASE | -0.0285 | [-0.0496, -0.0069] | False |
| synthetic_supply | ensemble_vs_best_single (ensemble_vincentization - chronos) | coverage_80 | +0.0639 | [+0.0482, +0.0798] | False |
| synthetic_supply | with_vs_without_covariates (seasonal_naive_cov - seasonal_naive) | WQL | -0.3776 | [-0.4598, -0.3003] | False |
| synthetic_supply | with_vs_without_covariates (seasonal_naive_cov - seasonal_naive) | CRPS | -7.8331 | [-10.0220, -5.7516] | False |
| synthetic_supply | with_vs_without_covariates (seasonal_naive_cov - seasonal_naive) | MASE | -0.0586 | [-0.0736, -0.0455] | False |
| synthetic_supply | with_vs_without_covariates (seasonal_naive_cov - seasonal_naive) | coverage_80 | -0.1668 | [-0.1880, -0.1478] | False |

## Ablations

- **zero_shot_vs_finetuned**: reported in paired_deltas under zero_shot_vs_lora
- **covariates**: seasonal_naive_cov vs seasonal_naive in paired_deltas; Chronos T5 does not consume covariates so no foundation-model covariate arm exists
- **univariate_vs_multivariate**: TimesFM and Moirai (the covariate/multivariate-capable adapters) are not installed; see unavailable_models
- **ensemble_vs_best_single**: reported in paired_deltas under ensemble_vs_best_single

## Agent harness metrics

20 tasks x 3 trials = 60 runs; benchmark oracle run `benchmark`.

| metric | value |
|---|---:|
| runs that finished | 1.0000 |
| runs that answered the question asked | 0.6000 |
| tool-call validity rate | 1.0000 |
| selection regret (WQL vs oracle) | 0.0438 |
| ensemble regret (WQL vs oracle) | 0.1122 |
| unsupported-number rate | 0.0000 |
| budget adherence rate | 1.0000 |
| recovery rate after injected failure | 1.0000 |
| mean latency per task (s) | 7.0825 (run-to-run std 0.8518) |
| mean cost per task (USD) | 0.003060 (run-to-run std 0.000000) |
| selection regret run-to-run std | 0.0000 |

| task | success | selection regret | latency (s) | cost (USD) |
|---|---:|---:|---:|---:|
| t01 | 1.00 | +0.0000 | 7.69 | 0.003060 |
| t02 | 1.00 | +0.0143 | 7.23 | 0.003060 |
| t03 | 1.00 | +0.0251 | 6.59 | 0.003060 |
| t04 | 1.00 | +0.0016 | 7.66 | 0.003060 |
| t05 | 1.00 | +0.0247 | 7.54 | 0.003060 |
| t06 | 1.00 | +0.0150 | 6.78 | 0.003060 |
| t07 | 1.00 | +0.0927 | 5.01 | 0.003060 |
| t08 | 1.00 | +0.0262 | 6.94 | 0.003060 |
| t09 | 1.00 | +0.0000 | 7.77 | 0.003060 |
| t10 | 1.00 | +0.3263 | 6.64 | 0.003060 |
| t11 | 1.00 | +0.0000 | 7.10 | 0.003060 |
| t12 | 1.00 | +0.0000 | 6.81 | 0.003060 |
| t13 | 1.00 | n/a | 7.45 | 0.003060 |
| t14 | 1.00 | n/a | 7.63 | 0.003060 |
| t15 | 1.00 | n/a | 7.49 | 0.003060 |
| t16 | 1.00 | n/a | 6.93 | 0.003060 |
| t17 | 1.00 | n/a | 6.75 | 0.003060 |
| t18 | 1.00 | n/a | 7.17 | 0.003060 |
| t19 | 1.00 | n/a | 7.22 | 0.003060 |
| t20 | 1.00 | n/a | 7.26 | 0.003060 |

## Rule-based vs LLM planner

LLM: deepseek-v4-pro. A plan is correct when the series, horizon, interval and split all match the question.

| metric | rules | LLM |
|---|---:|---:|
| runs | 60 | 60 |
| plan accuracy, series id given | 1.0000 | 1.0000 |
| plan accuracy, product described in words | 0.0000 | 1.0000 |
| runs that finished | 1.0000 | 1.0000 |
| runs that answered the question asked | 0.6000 | 1.0000 |
| runs scored for regret (correct plans only) | 36 | 60 |
| fell back to the rules | 0.0000 | 0.0000 |
| selection regret (WQL vs oracle) | 0.0438 | 0.2636 |
| ensemble regret (WQL vs oracle) | 0.1122 | 0.1306 |
| mean latency per task (s) | 7.0825 | 7.4002 |
| LLM API cost, all runs (USD) | 0 | 0.1987 |

## Model availability

| model | available | ran on | reason |
|---|---|---|---|
| seasonal_naive | True | m5_items, m4_daily, synthetic_supply | statsforecast importable |
| autoets | True | m5_items, m4_daily, synthetic_supply | statsforecast importable |
| autotheta | True | m5_items, m4_daily, synthetic_supply | statsforecast importable |
| seasonal_naive_cov | True | synthetic_supply | ok |
| chronos | True | m5_items, m4_daily, synthetic_supply | chronos importable (cached) |
| chronos-small | False | - | disabled in configs/models.yaml |
| chronos-lora-v1 | True | m5_items | base + adapter available |
| timesfm | False | - | timesfm not importable (ModuleNotFoundError: No module named 'timesfm'); install the [fm] extra |
| moirai | False | - | uni2ts not importable (ModuleNotFoundError: No module named 'uni2ts'); install the [fm] extra |

## Figures

![calibration_m4_daily](figures/calibration_m4_daily.png)
![calibration_m5_items](figures/calibration_m5_items.png)
![calibration_synthetic_supply](figures/calibration_synthetic_supply.png)
![cost_vs_accuracy_m4_daily](figures/cost_vs_accuracy_m4_daily.png)
![cost_vs_accuracy_m5_items](figures/cost_vs_accuracy_m5_items.png)
![cost_vs_accuracy_synthetic_supply](figures/cost_vs_accuracy_synthetic_supply.png)
![wql_by_horizon_m4_daily](figures/wql_by_horizon_m4_daily.png)
![wql_by_horizon_m5_items](figures/wql_by_horizon_m5_items.png)
![wql_by_horizon_synthetic_supply](figures/wql_by_horizon_synthetic_supply.png)

