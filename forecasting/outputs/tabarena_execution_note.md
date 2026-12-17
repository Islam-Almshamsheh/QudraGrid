# TabArena / CatBoost execution evidence

## Implemented track

The additional tabular learner is **CatBoost**, executed through the installed **TabArena 0.1.0** framework. This is a QudraGrid chronological regression experiment. It is not a result on TabArena's public IID benchmark or leaderboard.

The executed path is:

1. TabArena's `UserTask.create_task` receives the project's feature matrix, labels, and explicit chronological index lists.
2. TabArena's model registry resolves `CatBoost` to its AutoGluon `CatBoostModel` integration.
3. TabArena's `ExperimentRunner.run` invokes its `AGModelWrapper`, including framework preprocessing, fit/predict timing, resource tracking, and metric evaluation.
4. Four fixed configurations are compared using original-only validation target elements. Their fitted models use only original-only training target elements.
5. The chosen fitted TabArena wrapper is serialized and reloaded, reproducing its full validation predictions exactly.

This is not a standalone CatBoost fit renamed as TabArena. The actual framework result dictionaries, task metadata, cached custom task, and fitted framework wrapper are included in `models/tabarena/`. Framework source files were not modified.

## Chronological and quality controls

The framework's outer holdout is the project's validation partition during tuning; it is not the final test partition. The supplied train/validation index lists replace random splitting. The cached TabArena task metadata retains its default `task_type="random"` because no `time_on` feature was supplied to its metadata generator; this descriptive default does not generate or alter the explicit index lists. The original cached evidence is preserved, and the actual chronological boundaries are recorded in the protocol and split-audit note. The execution wrapper uses no internal validation split, cross-validation bagging, or ensemble. Its underlying CatBoost fit receives no validation data: fixed iteration budgets are compared externally against the chronological validation period. The numerical feature generator is fitted on training rows only.

The common target calendar, forecast origins, and 30-horizon output remain unchanged. All 23 predictors come from the shared feature dictionary; future realized target-quality flags and target values are not model inputs.

The original cleaning process did not provide enough provenance to certify estimated target values. A forecasting-specific target mask therefore excludes **1,005 estimated-label elements** from training, leaving **21,045 original-label training rows**. It excludes **106 estimated-label elements** from validation model selection, leaving **2,654 original-label validation rows**. Every selected model nevertheless predicts the full **2,760-row validation cohort across 92 origins** for the established primary 95%-eligibility report. Windows are not deleted merely because one target element was estimated.

The preliminary runs before this label-provenance correction are explicitly superseded and archived under `provenance/tabarena_preliminary_estimated_labels_superseded/`. They were never used to inspect final-test performance.

## Validation selection

The selected configuration is **c1**: depth 4, 250 iterations, learning rate 0.05, and L2 leaf regularization 5.0. The fixed random seed is 1701, with CPU execution on two threads. The training loss is RMSE; external configuration selection uses validation MAE, with RMSE as a tie-breaker. Selecting a model by MAE does not change the definition of its training loss.

| Validation population | Prediction elements | MAE (kWh) | RMSE (kWh) |
|---|---:|---:|---:|
| Fully original targets, used for selection | 2,654 | 5.6911494651 | 7.1915101499 |
| Primary 95%-eligible targets, including flagged estimates | 2,760 | 5.6775620269 | 7.1924710602 |

The framework's MAE independently matches the project calculation for all four configurations. Reloading the selected wrapper changes full-cohort validation predictions by **0.0 kWh**. A nonnegative prediction floor was declared before tuning; it affects none of the selected validation predictions.

## Held-out test, after the shared selection freeze

Task 3.5 is completed. The final test was executed only after `config/selection_freeze.json` existed and the technical lead released the test stage. The selected c1 model was not refitted or reselected after seeing test performance.

| Test population | Prediction elements | MAE (kWh) | RMSE (kWh) |
|---|---:|---:|---:|
| Fully original targets | 2,500 | 3.3501491830 | 4.2492663924 |
| Primary 95%-eligible targets, including flagged estimates | 2,610 | 3.4427425615 | 4.3850996719 |

Both populations come from the same **87 common test origins**. All 30 horizons were generated at each origin. None of the raw test predictions were negative. The complete overall/per-horizon metric tables and the exact baseline comparisons are provided in `tabarena_metric_report.csv` and `tabarena_per_horizon_metrics.csv`.

The project-wide preferred model was chosen separately using validation data before the test. This model's test result is comparative evidence and does not authorize switching the preferred model retrospectively.

`tabarena_selection.json` deliberately retains its immutable pre-test snapshot status. Current task completion is recorded in `tabarena_completion.json` and `tabarena_test_summary.json`, which also captures the shared freeze file's SHA-256 hash.

## Files and execution

- `src/tabarena_model.py`: reproducible fit, gated test, and historical inference stages.
- `models/tabarena/selected_tabarena_wrapper.joblib`: fitted framework wrapper, including its preprocessing.
- `models/tabarena/selected_catboost.cbm`: native CatBoost model export.
- `models/tabarena/feature_preprocessor.joblib`: fitted numerical feature generator.
- `models/tabarena/requirements.txt`: pinned principal runtime dependencies.
- `models/tabarena/software_provenance.json`: package versions, framework-source hashes, and official references.
- `models/tabarena/c1_framework_result.json` through `c4_framework_result.json`: actual framework evaluation/resource records.
- `outputs/tabarena_tuning_results.csv`: all executed configurations and both validation populations.
- `outputs/tabarena_selection.json`: frozen selection and data-provenance evidence.
- `outputs/tabarena_validation_predictions.csv`: full-cohort predictions.
- `outputs/tabarena_inference_predictions.csv`: unscored historical demonstration forecasts.
- `outputs/tabarena_feature_importance.csv`: native PredictionValuesChange importance; this is a model diagnostic, not evidence of causality.

From the Phase 3 package directory, use the model environment to run:

```bash
python src/tabarena_model.py --stage fit
python src/tabarena_model.py --stage inference
```

The executed test command, run after the shared freeze, was:

```bash
python src/tabarena_model.py --stage test --freeze-file config/selection_freeze.json
```

The test stage requires an explicit existing shared selection-freeze file through `--freeze-file`. Its actual status and scores are recorded separately in `outputs/tabarena_test_summary.json`.

The historical inference origin is drawn from the shared inference inputs. Its predictions are not scored when future daily labels are unavailable and are not forecasts for present-day Jordanian households. The selected fitted model remains the training-period model; no post-test deployment refit is represented here.

## Official technical references

- [TabArena repository](https://github.com/autogluon/tabarena)
- [Custom-dataset benchmarking example](https://github.com/autogluon/tabarena/blob/main/examples/benchmarking/run_quickstart_tabarena_custom_datasets.py)
- [Outer experiment without bagging](https://github.com/autogluon/tabarena/blob/main/examples/advanced/run_quickstart_tabarena_model_without_bagging.py)
- [Using a TabArena model on custom data](https://github.com/autogluon/tabarena/blob/main/examples/advanced/run_tabarena_model_on_your_data.py)

The examples explain the intended integration; the pinned installed release and its recorded source hashes identify the implementation actually executed.
