# QudraGrid — CatBoost through TabArena

## Identity and status

- Task: WBS 3.5, additional tabular learner.
- Status: trained, validation-selected, saved, reloaded, and tested after the shared selection freeze.
- Framework: TabArena 0.1.0, through its custom UserTask, ExperimentRunner, AGModelWrapper, and registered CatBoostModel.
- Learner: CatBoost 1.2.10, through AutoGluon Tabular 1.6.3.
- Selected configuration: c1, depth 4, 250 iterations, learning rate 0.05, L2 leaf regularization 5.0, random seed 1701, two CPU threads.
- Training loss: RMSE. Selection metric: chronological validation MAE on fully original target elements.

## Prediction task and inputs

The model predicts total electricity consumption in kWh for each of the next 30 calendar days for one historical household in Sceaux, France. One forecast origin is expanded into 30 tabular rows. Each row contains the same origin-available historical block, a horizon index, and known target-calendar features.

The 23 ordered predictors are recorded in `selected` metadata and the shared feature dictionary. They comprise lags 1, 2, 3, 7, 14, and 28 relative to the first future day; historical rolling summaries; historical original-reading coverage; horizon; and deterministic calendar encodings. Inputs use a 28-day historical window. The model does not receive observed future consumption, observed future weather, or realized future-quality flags.

## Training and evaluation protocol

The source partitions are training through 2009-09-19, validation from 2009-09-20 through 2010-04-23, and test from 2010-04-24 through 2010-11-26. All 30 target dates in an origin belong to its assigned partition. The common calendar and origins are supplied by the shared Phase 3 data preparation.

To avoid learning from target estimates of unverified provenance, training uses 21,045 original-label elements from 735 common training origins. Selection uses 2,654 original-label elements from 92 validation origins. The 1,005 estimated training labels and 106 estimated validation-selection labels are excluded element-wise. The model still produces full 30-day outputs for every common origin.

Four fixed configurations were executed through TabArena. There is no internal random validation, cross-validation bagging, or model ensemble. TabArena metadata reports its default task type as `random` when `time_on` is unspecified; the provided split indices are nevertheless explicit and chronological. This default metadata label is preserved and disclosed rather than edited retrospectively. The feature generator is fitted only on training rows. Fixed tree counts are selected on validation data; there is no early stopping on hidden test data.

## Performance

| Partition and population | Elements | MAE (kWh) | RMSE (kWh) | MAE improvement over same-cohort Seasonal Naive |
|---|---:|---:|---:|---:|
| Validation, original labels used for selection | 2,654 | 5.691149 | 7.191510 | 6.22% |
| Validation, primary 95%-eligible labels | 2,760 | 5.677562 | 7.192471 | 6.33% |
| Test, original labels | 2,500 | 3.350149 | 4.249266 | 39.71% |
| Test, primary 95%-eligible labels | 2,610 | 3.442743 | 4.385100 | 37.22% |

The primary populations transparently include flagged estimates. Test predictions cover 87 common origins. The global preferred model was frozen using validation before these test scores were examined; this table does not imply retrospective model selection.

## Artifacts and inference

`selected_tabarena_wrapper.joblib` is the complete fitted framework wrapper and preprocessing. `selected_catboost.cbm` is the native learner export; it requires the same fitted preprocessing and column order, so raw minute-level data must not be passed directly to it. The shared script supports separate fit, gated test, and unscored historical inference stages.

Reloaded wrapper predictions match the saved validation forecasts with a maximum absolute difference of 0.0 kWh. Frozen artifact hashes still match after test execution. Negative forecasts are clipped to zero by a policy declared before tuning; no selected validation or test values require clipping.

## Limitations

This is a single-household historical experiment, not Jordanian validation. Overlapping 30-day windows yield correlated errors. The source-clock convention is preserved, and data-quality limitations from the shared preparation remain applicable. Predictions are point forecasts, not calibrated uncertainty intervals or savings estimates. The supplied 2010-origin demonstration is not a current forecast. No post-test retraining or deployment refit is included.

Native feature importance describes this fitted model and is not evidence of a causal effect or appliance behavior. Energy-cost conversion and billing-period alignment are downstream tasks.

See `../../outputs/tabarena_execution_note.md`, `software_provenance.json`, the four framework-result JSON files, and the shared Phase 3 report for the execution evidence and official technical references.
