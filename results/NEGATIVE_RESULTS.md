# Negative results and limitations

This file is generated from results/summary.json, results/agent_eval.json and the fine-tune compare artifact. It records where the methods did not help.

## Fine-tuning vs zero-shot
- WQL: fine-tuned minus zero-shot = -0.2217 on 100 series.
- CRPS: fine-tuned minus zero-shot = -0.0137 on 100 series.
- MASE: fine-tuned minus zero-shot = -0.0212 on 100 series.
- The LoRA adapter improved WQL with a 95% CI [-0.4918, -0.1285] excluding zero.

## Ensembles vs the best single model
- m5_items: ensemble_best_on_backtest vs chronos-lora-v1 WQL delta +0.2697 [+0.0927, +0.5120], significantly worse than chronos-lora-v1.
- m5_items: ensemble_inverse_error vs chronos-lora-v1 WQL delta +0.5486 [+0.2207, +0.9167], significantly worse than chronos-lora-v1.
- m5_items: ensemble_vincentization vs chronos-lora-v1 WQL delta +0.6890 [+0.3316, +1.0831], significantly worse than chronos-lora-v1.
- m4_daily: ensemble_best_on_backtest vs chronos WQL delta +0.0271 [-0.0036, +0.0673], not significantly different from chronos.
- m4_daily: ensemble_inverse_error vs chronos WQL delta +0.0820 [+0.0151, +0.1664], significantly worse than chronos.
- m4_daily: ensemble_vincentization vs chronos WQL delta +0.0970 [+0.0213, +0.1931], significantly worse than chronos.
- synthetic_supply: ensemble_best_on_backtest vs chronos WQL delta +0.0265 [-0.0196, +0.0758], not significantly different from chronos.
- synthetic_supply: ensemble_inverse_error vs chronos WQL delta +0.0845 [+0.0361, +0.1407], significantly worse than chronos.
- synthetic_supply: ensemble_vincentization vs chronos WQL delta +0.1378 [+0.0797, +0.2047], significantly worse than chronos.
- No ensemble/reconciliation arm beat the best single model with a 95% CI excluding zero.

## Covariates
- synthetic_supply: promo-aware seasonal naive minus plain seasonal naive WQL -0.3776 [-0.4598, -0.3003]; helped.
- Chronos T5 does not consume exogenous covariates in this implementation, so there is no foundation-model covariate arm.

## Multivariate / covariate-capable foundation models
- Not installed for the main benchmark. A separate run is in `results/fm/`: Moirai did not beat Chronos on M5, even though M5 was in its training data.
- No run compares a foundation model with and without covariates.

## Agent routing cost
- The LLM planner's selection regret is +0.2636 WQL over 60 runs, against +0.0438 over 36 for the rules: it is not told how the models have performed.
- Mean selection regret vs oracle: +0.0438 WQL; mean cost per task 0.003060 USD; mean latency 7.08s; recovery rate 1.00.
- Multi-model routing added cost and latency without beating the oracle model on WQL.

## Unavailable models
- chronos-small: disabled in configs/models.yaml (not in the benchmark model list)
- timesfm: timesfm not importable (ModuleNotFoundError: No module named 'timesfm'); install the [fm] extra (not in the benchmark model list)
- moirai: uni2ts not importable (ModuleNotFoundError: No module named 'uni2ts'); install the [fm] extra (not in the benchmark model list)

