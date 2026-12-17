# Independent frozen-model acceptance audit

**106/106 checks passed.** This audit fitted no model and changed no model, shared prediction or selection artifact.

## Selection integrity

The shared freeze selected **LSTM** using original-only validation MAE before final held-out evaluation. Independent calculation reproduces that ranking. **TabArena_CatBoost** has the lowest primary test MAE in this particular test cohort; this is a descriptive comparison and does not change the selected model. All 10 recorded model/configuration hashes remain unchanged.

## Independently recomputed scores

All quantities below are daily errors in kWh. Primary labels meet 95% original-minute eligibility but can contain estimated readings. They must not be described as perfectly observed ground truth.

| Partition | Model | Population | Predictions | MAE | RMSE | MAE reduction vs Seasonal Naive |
|---|---|---|---:|---:|---:|---:|
| validation | Seasonal Naive | primary_95pct | 2760 | 6.061173 | 7.978644 | 0.000% |
| validation | Seasonal Naive | original_only | 2654 | 6.068735 | 7.997697 | 0.000% |
| test | Seasonal Naive | primary_95pct | 2610 | 5.483659 | 6.888636 | 0.000% |
| test | Seasonal Naive | original_only | 2500 | 5.556840 | 6.961409 | 0.000% |
| validation | XGBoost | primary_95pct | 2760 | 4.801631 | 6.261579 | 20.780% |
| validation | XGBoost | original_only | 2654 | 4.764304 | 6.255510 | 21.494% |
| test | XGBoost | primary_95pct | 2610 | 4.259968 | 5.289492 | 22.315% |
| test | XGBoost | original_only | 2500 | 4.226580 | 5.229519 | 23.939% |
| validation | TabArena_CatBoost | primary_95pct | 2760 | 5.677562 | 7.192471 | 6.329% |
| validation | TabArena_CatBoost | original_only | 2654 | 5.691149 | 7.191510 | 6.222% |
| test | TabArena_CatBoost | primary_95pct | 2610 | 3.442743 | 4.385100 | 37.218% |
| test | TabArena_CatBoost | original_only | 2500 | 3.350149 | 4.249266 | 39.711% |
| validation | GRU | primary_95pct | 2760 | 4.654625 | 6.211385 | 23.206% |
| validation | GRU | original_only | 2654 | 4.632987 | 6.187677 | 23.658% |
| test | GRU | primary_95pct | 2610 | 3.587044 | 4.428261 | 34.587% |
| test | GRU | original_only | 2500 | 3.507073 | 4.329852 | 36.887% |
| validation | LSTM | primary_95pct | 2760 | 4.541907 | 6.046962 | 25.066% |
| validation | LSTM | original_only | 2654 | 4.523476 | 6.031130 | 25.463% |
| test | LSTM | primary_95pct | 2610 | 3.648018 | 4.553159 | 33.475% |
| test | LSTM | original_only | 2500 | 3.542407 | 4.420815 | 36.251% |

## Verified output and model behavior

Every method has identical origin/date/horizon/actual/quality keys: 92 validation origins and 87 test origins, each with 30 consecutive daily outputs. All predictions are finite and nonnegative. Baseline values independently trace to the final seven causally reconstructed daily totals, repeated through the horizon.

Frozen XGBoost, the actual TabArena wrapper, GRU and LSTM were independently reloaded in their execution environments. Validation, test and historical inference predictions match exported CSV values within numerical serialization tolerance. No fitting was performed.

The actual cached TabArena task contains 21,045 original-label training rows followed by 2,654 original-label validation rows, with the exact supplied contiguous index split. Its default metadata label `task_type=random` does not describe the actual explicit split. The serialized dataset equals independently masked shared inputs. The framework holdout is this project's validation period, not its final test period.

Source review confirms target-row filtering for XGBoost and TabArena, elementwise target masks in recurrent losses, original-only validation early stopping/selection, and train-only input/target scaling. Independent target-scaler recomputation and extreme-value perturbation checks confirm estimated label values cannot influence recurrent target scaling or original-only selection metrics.

## Integrated exports and scenario handoff

All 20 canonical overall rows, all 600 horizon rows, both combined prediction files, selected-model flags, the GenAI metric JSON, and all 150 demonstration rows agree with independent calculations from individual model outputs. The 92 scenario totals reproduce complete validation residual paths added to the selected-model demonstration, with daily non-negativity applied before summation. Total percentiles and estimated-label counts also agree. These are correctly labeled illustrative residual-path scenarios, not calibrated confidence intervals; validation selection and overlapping paths limit interpretation.

## Historical inference

All five methods produce 30 values for 2010-11-26 through 2010-12-25 from origin 2010-11-25. Unknown actual labels are omitted or NaN; no forecast-accuracy result is invented for this demonstration. It is not a current Jordanian forecast or necessarily a calendar billing month.

## Limits

The common eligibility cohort is narrower than the full calendar, and overlapping origins reuse target observations. Report original-only sensitivity alongside primary95% results. Any retrospective weather ablation remains separate from primary model selection and cannot certify historical source-publication availability.

The JSON companion contains every check, all 600 independently computed per-horizon metric rows, artifact hashes, reload discrepancies, inference totals and the exact source files reviewed.
