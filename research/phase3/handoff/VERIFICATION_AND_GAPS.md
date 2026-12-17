# Phase 3 — Verification & Outstanding Items

## Independently verified in this delivery

- [x] Original Phase 3 package SHA256 manifest: **247/247** file hashes match.
- [x] Original selected-model/protocol frozen hash list: **10/10** match.
- [x] Original Phase 3 read-only `run_phase3.py verify` completed successfully, recomputing its archived metrics without fitting.
- [x] New independent read-only evidence checks: **19/19** passed.
- [x] Original 20 overall metric rows independently recomputed from original frozen predictions.
- [x] Depth grid: **18/18** prediction, mask, feature/data hash, architecture and configuration checks passed.
- [x] Depth grid: **18/18** saved checkpoint reloads reproduced archived validation predictions (within 5e-5 kWh).
- [x] New four-fold blocked development comparison: **24/24** checkpoint or baseline reload checks passed.
- [x] Unified experiment register contains **95** traceable records, with states and evidence tiers.
- [x] Twelve research figures generated from actual data and logs; no simulated target readings or metrics.
- [x] Original model choice remains LSTM; original previously disclosed test scores retained without post-test model selection.

## Historical verification evidence, not re-executed in the current environment

- [x] Archived original `outputs/independent_model_acceptance.json` reports **106/106** checks passing in its recorded environment. This is **not** a claim that TabArena or all framework-specific reloads were rerun today.
- [x] TabArena 0.1.0 CatBoost execution is documented by preserved original runner, framework results, model wrapper, selected CatBoost `.cbm` and its original software provenance. The full TabArena environment was not reinstalled here.

## Incomplete / unavailable source evidence

- [ ] Historical LightGBM `LGBM-01..04` trial `config.json`, complete prediction CSVs and old saved checkpoints are referenced in the 53-row log but **not found** in the supplied ZIPs. Historic best 4.773608 MAE is **log-reported only**. New LightGBM fixed-example backtest checkpoints are fully available but cannot be called reproductions of `LGBM-04`.
- [ ] Historical TabM `TABM-01..03` old configurations/checkpoints/validation exports are not supplied. Best 4.655120 MAE remains **log-reported only**. The original `TabM` Python package was not installed or model training rerun here.
- [ ] The eight recorded failed LightGBM attempts lack the referenced original `attempts/` error files; the log preserves their status but does not support detailed root-cause analysis.
- [ ] TabPFN-2.5 has not been executed. RealMLP and WeightedEnsemble have not been executed; no result is fabricated.
- [ ] Original repeated one-layer LSTM seed-1703 retraining mismatch (4.495704 vs 4.515250 kWh) remains unexplained at the numerical kernel/runtime level; archived configs differ in execution environment provenance, and the difference is documented.
- [ ] Additional truly external out-of-sample household test data are absent. The old test is already inspected; new trials cannot claim a fresh final evaluation.
- [ ] Production-hosted inference app, complete Jordan tariff acceptance, live integration and full Samsung non-model sections are **outside current Phase 3 evidence**.

## Scientific cautions

The source dataset is one historic French household. Primary targets can contain original source estimates even after the 95% rule. Forecast windows overlap and reuse target dates. New blocked development folds are within prior training history, with checkpoint early stopping on each validation block, so they are development diagnostics rather than unbiased independent external test estimates. Lower future-period test MAE seen in the original frozen study is descriptive; season/weather causality is not established by model error tables.
