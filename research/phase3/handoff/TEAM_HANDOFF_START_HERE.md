# QudraGrid Phase 3 — Team Handoff (Read This First)

**Goal:** Continue or verify the modeling work without modifying frozen results and without retuning against the already observed Test set.

## What has actually been finished

The initial 5-method comparison was executed and frozen on December 5. The deployment/demo selection remains **single-layer LSTM** (original-only validation MAE 4.523 kWh; historical primary test MAE 3.648 kWh). Additional historical logs include LightGBM and TabM validations. All 18 GRU/LSTM depth-and-seed checkpoints passed independent prediction reloads. Four new chronological development folds were executed for baseline, XGBoost, LightGBM, GRU, single-layer LSTM and two-layer LSTM; all 24 outputs passed reload checks.

**Do not** say the final model was switched to CatBoost because of a lower test error or to a new two-layer LSTM because of one lower validation score.

## File opening order

1. Read `README.md` at the delivery root to see how to reconstruct the archived sources and execute safe checks.
2. Read `reports/QudraGrid_Phase3_Verified_Technical_Report.md` for the research narrative and methodological restrictions.
3. Open `notebooks/QudraGrid_Phase3_Reproducible_Review.ipynb` and execute from the delivery root to inspect all consolidated metrics and charts **without retraining**.
4. Open `evidence/unified_experiment_register.csv`; filter by `status`, `algorithm` and `evidence_tier`. Each record links to a configuration or evidence location when available.
5. For detailed recurrent evidence, open `sources/QudraGrid_GRU_LSTM_Depth_Evidence/trials/<trial_id>/config.json`, `learning_curve.csv`, `result.json` and `validation_predictions.csv` after bootstrapping the sources.
6. For original modeling code, open `sources/QudraGrid_Phase3_Complete/QudraGrid_Phase3/src/{prepare_data.py,tree_models.py,tabarena_model.py,recurrent_models.py}` and read `config/forecasting_protocol.json` and `feature_dictionary.json`.
7. For the extra 4-fold study, examine `evidence/development_backtest/protocol.json`, `blocked_development_metrics.csv` and `scripts/development_rolling_backtest.py`.

## High-priority safety rules

- **Never overwrite** the original source ZIP, original saved checkpoints, `selection_freeze.json`, or previously reported test results.
- The original test was **already used once**. New experimentation and checkpoint tuning must use chronological development data only. Do not call the old test fresh or independent.
- Every origin predicts 30 dates. Repeated target dates across origins are correlated. Do not mistake a 30-row forecast for 30 different households.
- Separate **original-only validation MAE** from the primary 95%-eligible MAE. The project selected models on original-only MAE.
- Keep all experimental names unique. Preserve source code, hyperparameters, seeds, training histories, validation predictions and checkpoints. Record failures as carefully as successes.
- TabArena = framework; CatBoost = model. Historic LightGBM/TabM logs do not include their original checkpoint artifacts in the delivered evidence. TabPFN-2.5 was not executed.

## How to run the safe checks

From the final handoff directory:

```bash
python scripts/bootstrap_sources.py
python scripts/verify_all_evidence.py
python scripts/verify_backtest_checkpoints.py
python scripts/consolidate_experiments.py
python scripts/build_figures.py
```

Only `development_rolling_backtest.py` fits **new** models; leave it until you actually intend to reproduce the extra development study. It uses training-only historical inputs and writes to a new experimental directory. It does not open old validation or test arrays, but it can overwrite the **new backtest work directory** if run in the same extracted package; copy the directory or choose a new work path before rerunning.

Separate environments may be necessary to reproduce original TabArena and TabM fits. Never substitute a generic package version for the recorded environment without documenting changes.

## What to tell the mentor

"We began with four trained forecasting algorithms and Seasonal Naive. We later added logged LightGBM and TabM experiments, and performed an 18-run GRU/LSTM layer-depth and seed study. The best individual two-layer LSTM validation score is promising, but multi-seed statistics and four new training-period chronological folds did not establish consistent superiority. We preserved the original validation-selected LSTM and original final test results. We have a 95-record evidence register, saved checkpoints, validation plots and a reproducible research report. We did not use the already inspected test to tune the extensions."

## What remains outside this Phase 3 handoff

Confirm final cloud deployment and the dashboard end-to-end; verify Jordanian tariff eligibility and billing-period alignment; integrate recommendations grounded in already computed evidence; finish other members' report sections, team review and Dr. Murad's instructor review. A Phase 3 forecasting package does **not** itself implement those applications.
