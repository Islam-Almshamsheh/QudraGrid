# QudraGrid | Phase 3 Forecasting Research Report

**Group 17 · Samsung Innovation Campus AI Capstone · Evidence-checked update, 12 December 2026**

**Scope:** Historical residential electricity forecasting, retrospective comparison, recurrent-depth sensitivity and development-only chronological stability checks. **Release designation:** Final Phase 3 technical evidence handoff; the existing 5 December frozen selected model is not replaced.

## Executive summary

QudraGrid forecasts daily household active-energy consumption (kWh/day) for the next 30 consecutive calendar days using the latest 28 days of eligible historical readings. The original completed evaluation compared weekly Seasonal Naive, XGBoost, CatBoost executed through TabArena, GRU and LSTM on matched chronological samples. **LSTM was selected on 5 December 2026 using original-only validation MAE (4.523476 kWh)**, before the original held-out test was evaluated. Its primary test MAE was **3.648018 kWh**, versus **5.483659 kWh** for the matching weekly Seasonal Naive baseline: **33.47% less forecasting error**, not a claim of lower energy use or cost. CatBoost had the lowest observed original primary test MAE, **3.442743 kWh**, but that retrospective ranking does not change the frozen validation-based choice.

In subsequent research the team recorded additional LightGBM, TabM, GRU and LSTM trials. A documented 18-run grid varied recurrent depth (1/2/3 layers) and seeds (1703/1704/1705). **All 18 saved depth checkpoints were independently reloaded and their 2,760-row validation forecasts verified**. The best individual depth-grid trial was **LSTM-D2-S1703: 4.458389 kWh** original-only validation MAE, but it is not a newly evaluated independent test model. An additional fixed-configuration blocked development study trained 20 models and computed four baselines across four chronological blocks **entirely within the original training period**. Those results show that the two-layer LSTM is not consistently better than the single-layer configuration across periods.

The archival code and outputs remain untouched. A new 95-record experiment registry preserves statuses and evidence tiers, and 12 reproducible diagnostic figures document the findings. **No new model was selected using the previously opened test set.**

## 1. Research question, source and limits of inference

**Research question:** Can engineered tabular regressors and recurrent neural networks improve 30-day daily-energy forecasting beyond a simple weekly Seasonal Naive benchmark, and how stable are their errors when model family, recurrent depth and chronological evaluation period change?

- **Source:** UCI Individual Household Electric Power Consumption dataset, a single household in Sceaux, France, with measurements from December 2006 to November 2010. Original minute-level record count: **2,075,259**; calendar dates: **1,442**.
- **Source quality:** **25,979** minute readings are flagged as estimated. Primary daily EDA uses complete 1,440-minute days with at least **95% original readings**, yielding **1,417 eligible days**. A label may pass this rule while still containing some estimated minute values.
- **Target energy definition:** for a complete day, **daily energy (kWh) = sum of 1-minute average Global_active_power readings (kW) / 60**. Source power (kW) and energy (kWh) must not be interchanged.
- **Population limitation:** the performance estimates characterize eligible retrospective windows for this one household and do not validate generalization to Jordan, contemporary households, or authorized live meters.

## 2. Preprocessing, leakage controls and forecasting protocol

The Phase 2 target calendar is preserved without compressing excluded dates. The source estimation algorithm was unavailable; therefore the forecasting input path discards flagged minute estimates and reconstructs strictly historical inputs using preceding original readings subject to a recorded maximum carry age of 72 minutes. The authoritative Phase 2 target values remain unchanged; ineligible dates remain gaps. For learned training losses and validation-based model selection, estimated **target-day elements are masked out** to prevent their unresolved provenance from affecting selection. Future observed weather, target-period consumption and realized future quality flags are never permitted as predictors.

| Element | Original locked protocol |
|---|---|
| Forecast issuance | End of historical day t; estimate t+1 through t+30 |
| Historical lookback | 28 consecutive calendar days, fixed shared starting window |
| Train target partition | 2006-12-16 through 2009-09-19; 735 eligible origins |
| Validation target partition | 2009-09-20 through 2010-04-23; 92 eligible origins |
| Previously used test target partition | 2010-04-24 through 2010-11-26; 87 eligible origins |
| Training labels | 22,050 potential origin-horizon elements; **21,045 fully original** labels used to fit |
| Validation scores | 2,760 eligible elements; **2,654 fully original** elements used to select |
| Original primary test | 2,610 eligible origin-horizon elements; 2,500 fully original elements for sensitivity |
| Main metrics | Mean absolute error (MAE), root mean squared error (RMSE), in daily kWh |
| Model choice | Lowest original-only validation MAE, then original-only RMSE as tie breaker |

Training and evaluation predictions overlap in calendar target dates because successive origins issue 30 forecasts. The 2,760 validation elements cover 150 distinct target dates, while the 2,610 test elements cover 145 distinct target dates. They are not independent observations. The original test's retrospective evaluation is preserved as a **historically completed evaluation**, not a fresh holdout for new experiments.

## 3. Feature engineering and prediction architecture

### 3.1 Tabular learners — exactly 23 predictors

Each eligible forecast origin generates 30 training rows (one row per future horizon). The **15 fixed historical predictors** are: `origin_lag_1`, `origin_lag_2`, `origin_lag_3`, `origin_lag_7`, `origin_lag_14`, `origin_lag_28`, `rolling_mean_7`, `rolling_mean_14`, `rolling_mean_28`, `rolling_std_7`, `rolling_std_28`, `rolling_min_28`, `rolling_max_28`, `week_mean_difference`, and `history_original_fraction`. They are frozen at issuance for all 30 rows. The lags are defined relative to the first future date: lag 1 is observed y[t], lag 7 is y[t−6], and lag 28 is y[t−27]. Rolling statistics terminate at t and the historical quality feature describes past readings only.

The **one horizon feature** is `horizon` (1 through 30). The **seven future known calendar predictors** are `target_weekday_sin`, `target_weekday_cos`, `target_month_sin`, `target_month_cos`, `target_is_weekend`, `target_day_of_year_sin` and `target_day_of_year_cos`. Total: **15 + 1 + 7 = 23**. The target is daily kWh, not the household's instantaneous kW. This tabular formulation trains one shared direct multi-horizon regressor conditioned on the horizon rather than performing recursive predictions using its own unobserved future targets.

### 3.2 Recurrent learners — 28 × 9, plus 30 × 7

GRU and LSTM receive `X_history` with shape **[origins, 28, 9]**: historical daily consumption, historical calendar encoding and data-quality coverage. A second tensor, `X_future_calendar`, has shape **[origins, 30, 7]** and contains known-in-advance future calendar features. A **unidirectional historical encoder** produces its final hidden state; a shared prediction head concatenates this context with known future date features and normalized horizon, then outputs **one value per horizon**. The resulting output tensor has shape **[origins, 30]**.

The original model had one recurrent layer, hidden width 32 and head width 32. The new depth study kept hidden size 32, head size 48, head dropout 0.20, zero inter-layer dropout, AdamW learning rate 0.002, weight decay 0.0001, batch 64, gradient clipping 1.0 and standardized-target Huber loss (delta 1); it changed layers (1, 2, 3) and seeds (1703, 1704, 1705). An output-wide loss mask excludes estimated target elements. All input and target scaling is trained on the applicable training subset only. Predicted kWh values are clipped at zero under the original predefined physical rule.

## 4. Algorithm choice and experimental evolution

The original study compared **four learned algorithms plus one statistical baseline**. The extended study added two further learned families plus an architecture-depth assessment. These are real differences in scientific question rather than simply more names on a leaderboard.

| Approach | Why it belongs in QudraGrid | Execution evidence |
|---|---|---|
| Seasonal Naive | Tests whether learned models beat repetition of the last known weekly pattern | Original frozen exports and newly computed blocked-fold baselines |
| XGBoost | Tunable nonlinear boosted trees on 23 lag, rolling and calendar features | Original frozen model, six historic tuning trials and new fixed blocked-fold runs |
| CatBoost via TabArena | Independent gradient-boosting learner; verifies true TabArena framework execution | Saved CatBoost and TabArena wrapper, four original tuning trials |
| LightGBM | Fast second alternative gradient-boosted tree implementation | Historic LightGBM metrics **logged**, but historical checkpoint files absent; new fixed-example block models saved and reloaded |
| TabM | Parameter-efficient tabular neural ensemble, contrasts with recurrent models | Three completed results in supplied log; historical checkpoints and complete prediction files **not supplied** |
| GRU | Gated recurrent encoder for 28-day historical sequences | Original frozen checkpoint, extended tuning log, depth-grid checkpoints and new block training |
| LSTM | Recurrent encoder with cell state; contrasts memory dynamics with GRU | Original frozen selected checkpoint, extended tuning log, depth-grid checkpoints and new block training |
| TabPFN-2.5 (optional) | Exploratory tabular foundation-model hypothesis, conditional on resources/licensing | **Not executed; no scores**. Do not include in a measured benchmark |

**TabArena is a benchmarking/training framework, not an algorithm.** Only the original CatBoost learner is verified as executed through it. LightGBM and TabM used separate experimental code. AutoGluon WeightedEnsemble is a separate optional combination strategy; it was not executed in the supplied Phase 3 evidence and must not be listed as a completed algorithm.

## 5. Historical Phase 3 results: frozen and transparently labeled

### 5.1 Original-only validation — the original selection criterion

| Method | Validation MAE (kWh) | Validation RMSE (kWh) |
|---|---:|---:|
| Seasonal Naive | 6.068735 | 7.997697 |
| XGBoost | 4.764304 | 6.255510 |
| CatBoost through TabArena | 5.691149 | 7.191510 |
| GRU | 4.632987 | 6.187677 |
| **LSTM — frozen selection** | **4.523476** | **6.031130** |

### 5.2 Original primary held-out test — performed once in the original study

| Method | Primary Test MAE (kWh) | Primary Test RMSE (kWh) |
|---|---:|---:|
| Seasonal Naive | 5.483659 | 6.888636 |
| XGBoost | 4.259968 | 5.289492 |
| CatBoost through TabArena | 3.442743 | 4.385100 |
| GRU | 3.587044 | 4.428261 |
| **LSTM — remains selected** | **3.648018** | **4.553159** |

Those numbers describe the already completed original test and are **not used to tune or choose any new candidate**. The original LSTM achieved 33.4747% lower primary Test MAE than the matched baseline. It was not selected because it achieved the lowest observed Test MAE; it was selected before Test inspection on its validation score.

![Original frozen validation and previously disclosed test comparison](figures/02_frozen_validation_test_gap.png)

## 6. Extended algorithm results: evidence tiers matter

The 53-row legacy extended log contains successful, failed, superseded, exploratory and not-run records. Its **completed** trial families include LightGBM and TabM in addition to the original algorithms. The strongest completed values logged for those new tabular families are LightGBM `LGBM-04`, **4.773608 kWh**, and TabM `TABM-01`, **4.655120 kWh** original-only validation MAE. These values are **log-reported**: the source archives provided for this delivery do not contain the original per-trial predictions, checkpoints or configuration JSONs referenced by their log entries. They cannot be independently reloaded to reproduce those exact scores here.

The logged best extended single-layer LSTM configuration `LSTM-06` scored **4.495704 kWh**; the corresponding same-setting one-layer seed-1703 depth rerun scored **4.515250 kWh**. The reported 0.0195 kWh difference is real in the logs and should not be edited away. Possible environment and nondeterministic effects require investigation; these records alone do not establish a specific cause. The GRU-06 logged score and GRU-D1-S1703 rerun agree within approximately 0.000001 kWh.

![Best original-only validation scores from recorded experiments](figures/01_best_logged_validation.png)

## 7. Recurrent layer-depth and seed study: 18 runs

Every entry below is based on three seeded completed runs under the **same** chronological validation partition. Means and standard deviations quantify variation across these three seeds on this block, not a confidence interval for future households. All 18 trial predictions and saved checkpoints were independently audited.

| Family | Recurrent layers | Mean Validation MAE | Seed SD | Best single-run MAE | Parameters |
|---|---:|---:|---:|---:|---:|
| GRU | 1 | 4.632716 | 0.074242 | 4.582028 | 6,145 |
| GRU | 2 | 4.672646 | 0.025905 | 4.643798 | 12,481 |
| GRU | 3 | 4.684512 | 0.098550 | 4.576083 | 18,817 |
| LSTM | 1 | 4.651094 | 0.129413 | 4.515250 | 7,521 |
| LSTM | 2 | 4.603281 | 0.138683 | **4.458389** | 15,969 |
| LSTM | 3 | **4.551726** | 0.064907 | 4.507479 | 24,417 |

Across seeds, **one-layer GRU has the lowest GRU mean**, while **three-layer LSTM has the lowest LSTM mean**. The best **individual** run overall was **LSTM-D2-S1703** at epoch **23**. It is incorrect to label this one run as proof that a two-layer LSTM generalizes better: its across-seed mean is higher (worse) than that of the three-layer LSTM, and all seeds use the same validation dates. More layers also increase parameter count, runtime and potentially fitting instability.

![Depth means with seed variability](figures/03_recurrent_depth_means.png)

![Validation training trajectories](figures/05_recurrent_validation_learning.png)

![Two model forecasts compared with actual validation days](figures/07_fixed_origin_predictions.png)

## 8. New chronological development-only stress test

To address stability beyond a single validation period, a **new** supplementary study used **only the original training partition** (no original validation or test data). The study enforced full 30-target-day windows on each side of four fixed chronological boundaries; days in crossing windows were excluded. Each fold used new training-only scaling for recurrent models and excluded estimated target labels from both loss and MAE. These are **development diagnostics**: early stopping still selects neural checkpoints on each fold's validation block, so they must not be called unbiased or independently untouched final evaluation.

The configurations were fixed **before these fold evaluations**: weekly Seasonal Naive, a 37-estimator XGBoost version of the original selected shallow-tree settings, a new LightGBM 120-tree example configuration (not a reproduction of historic LGBM-04), GRU with the original selected one-layer architecture, LSTM with the original one-layer architecture, and LSTM with the extended two-layer architecture. Each was trained afresh as needed; the newly created model checkpoints, configurations, fold predictions and learning curves were saved. **24/24 fold-model prediction outputs were reloaded from checkpoints or recomputed baseline values successfully.**

| Development fold | Train target end | Validation target window | Train origins | Validation origins | Fully original validation labels |
|---|---|---|---:|---:|---:|
| F1 | 2007-10-31 | 2007-11-01 – 2008-02-29 | 144 | 92 | 2,615 |
| F2 | 2008-03-31 | 2008-04-01 – 2008-07-31 | 296 | 93 | 2,711 |
| F3 | 2008-08-31 | 2008-09-01 – 2008-12-31 | 449 | 93 | 2,636 |
| F4 | 2008-12-31 | 2009-01-01 – 2009-04-30 | 571 | 91 | 2,548 |

| Fixed approach | F1 MAE | F2 MAE | F3 MAE | F4 MAE | Mean fold MAE |
|---|---:|---:|---:|---:|---:|
| Seasonal Naive | 8.088 | 6.259 | 8.712 | 7.799 | 7.714 |
| XGBoost fixed 37 trees | 6.240 | 5.046 | 5.320 | 5.628 | 5.558 |
| LightGBM new fixed 120 trees | 9.058 | 5.518 | 5.518 | 6.151 | 6.561 |
| GRU original one-layer architecture | 5.636 | 4.457 | 5.590 | 5.486 | 5.292 |
| LSTM original one-layer architecture | 5.582 | 4.426 | 5.532 | 5.529 | **5.267** |
| LSTM extended two-layer architecture | 5.618 | 4.591 | 5.521 | 5.487 | 5.304 |

**Interpretation:** the two-layer LSTM was slightly better than the one-layer LSTM on F3 and F4, but slightly worse on F1 and F2. Its mean across these four blocks was worse by about **0.037 kWh/day**. This supplementary one-seed comparison does not establish superiority of either architecture; it cautions against relying solely on a single best score from the previous validation period. Each fold has different historical coverage and seasonal composition, and errors from overlapping horizons within folds are correlated. Do not present this as unbiased external validation, nor use prior test errors to make new model choices.

![Chronological development block MAEs](figures/10_development_backtest_by_fold.png)

## 9. Forecast error interpretation

**Horizon effects:** validation MAE varies across days 1–30, and the error curve can be non-monotonic because each horizon evaluates a different combination of target dates across rolling origins. We provide the original 600-row multi-population `metrics_by_horizon.csv` along with new depth-run horizon calculations; both describe correlated origin-horizon elements.

**Seasonal and partition differences:** the original frozen primary XGBoost result was 4.801631 kWh validation versus 4.259968 kWh on the already reported test, an **11.28% lower** test MAE. The differences are larger for CatBoost and present also for Seasonal Naive. This is consistent with the evaluation periods containing different consumption regimes, but the file evidence **does not prove** that season or weather caused the gap. The validation interval is more winter-heavy; the test interval has spring/summer/autumn dates and missing scored September 2010 targets. Additional diagnostic plots show original frozen errors by target calendar month. Those test patterns are interpreted retrospectively and have **not** been used to choose extended configurations.

**Error direction:** positive `predicted_kwh − actual_kwh` is overprediction, negative is underprediction. Mean bias near zero does not imply that large positive and negative individual errors are absent. True target days containing estimated minutes are flagged; original-only selection excludes them, while primary 95%-eligible summary metrics retain them with clear labeling.

![Validation errors by future horizon](figures/08_error_by_horizon.png)

![Original frozen monthly diagnostics](figures/12_seasonal_validation_test_diagnostics.png)

## 10. Reproducibility and independent evidence audit

- The original package `QudraGrid_Phase3_Complete.zip` contains a **247-entry SHA256SUMS manifest**; **247/247** files match their manifest, including **10/10** hashes in the frozen model/protocol selection snapshot. The archived independent model acceptance record reports **106/106 checks passed** for its original environment; this is not represented as a rerun in today's software environment.
- The new read-only evidence checker executed **19/19 checks**, independently reproducing all **20** stored primary/original-only validation/test overall MAE and RMSE rows from the archived prediction CSVs, verifying same-partition data hashes, and checking all depth runs against the original validation metadata and masks.
- Saved weight reloads reproduce all **18** depth grid validation outputs (maximum absolute difference **2.5 × 10−6 kWh**, within numerical precision), despite the changed current Torch runtime.
- A new **24/24** checkpoint-and-prediction reload audit passed for the supplemental four-fold development experiment (20 fitted models and four baselines). No original selection or test scoring was changed by the new runs.
- A **95-record unified experiment register** preserves 53 historic log records, 18 depth-study runs, and 24 newly executed fold-model evaluations. It distinguishes completed, superseded, failed, exploratory and not-run states. It does **not** treat repeat seeds or failed retrials as new independent algorithms.
- Historical LightGBM/TabM original checkpoints and exact per-trial predictions were absent from these supplied archives. Their historic run scores are identified as **log-only**, even though new LightGBM fixed-example runs are independently reproducible.

## 11. Deployment contract and application handoff

The deployment checkpoint **remains the original frozen LSTM**, not the new two-layer experimental checkpoint. Load both its `weights.pt`, `scaler.json` and `configuration.json` from the same original package, and construct the correct **single-layer** architecture before prediction. The inference API takes a complete eligible **28-day historical feature window** plus **30 future known-calendar features** and returns **30 daily nonnegative kWh predictions**. Keep `forecast_origin`, `target_date`, `horizon`, `model`, `predicted_kwh`, and an explicit `historical_demo` provenance indicator. A demonstration issued at historical origin **2010-11-25** predicts 2010-11-26 through 2010-12-25; its sum is **1,019.872838 kWh**. It has no observed future target series for computing accuracy.

The 92 validation residual-path scenarios are **illustrative paths**, not calibrated 80% confidence intervals. Sum complete scenario paths before quantile calculation. Any Jordanian JOD tariff calculation must align predicted dates with the actual applicable billing period and independently verified tariff eligibility/rates. A rolling 30-day horizon is not necessarily a calendar month. No live JEPCO integration, Jordanian training, real bills, verified electricity savings, live LLM completion or hosted deployment is established by this Phase 3 package.

## 12. Audit caveats and remaining integration work

**Unresolved scientific limits:** one historical household; a fixed 28-day lookback; eligibility gaps; correlated overlapping target windows; limited three-seed depth grid and one original validation block; the new development stress test performs within-fold checkpoint selection on validation and is not independent future testing; imperfect provenance of source-estimated target values in the primary population; unknown historical weather publication provenance and source clock convention; missing archived LightGBM/TabM per-trial checkpoints/configurations.

**Next actions outside Phase 3 completion:** verify the hosted model-loading and dashboard interface with real screenshots; separately verify Jordanian tariff arithmetic and eligibility; integrate recommendations only from evidence-backed Phase 2/3 findings; complete Samsung report team/instructor sections and final presentation. **Do not claim these external integration steps are complete solely because model research is documented.**

## Technical references and source trace

1. UCI Individual Household Electric Power Consumption dataset: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
2. Hyndman & Athanasopoulos, seasonal-naive forecasting: https://otexts.com/fpp3/toolbox.html#seasonal-naive-method
3. XGBoost documentation: https://xgboost.readthedocs.io/
4. TabArena official source and model-execution examples: https://github.com/autogluon/tabarena
5. PyTorch GRU and LSTM documentation: https://pytorch.org/docs/stable/nn.html
6. LightGBM documentation: https://lightgbm.readthedocs.io/
7. TabM project: https://github.com/yandex-research/tabm
8. Frozen project source: `source_archives/QudraGrid_Phase3_Complete.zip` (December 5, 2026) and `config/selection_freeze.json` inside the archive.
9. Depth and seed artifacts: `source_archives/QudraGrid_GRU_LSTM_Depth_Evidence.zip`, containing all 18 `trials/` configurations, learning curves, predictions and checkpoints.
10. Supplemental development evidence: `development_backtest/` in this final handoff; exact code in `scripts/development_rolling_backtest.py`.

**Important terminology:** MAE reduction is a reduction in forecasting error, not measured household energy conservation. TabArena and AutoGluon are not additional standalone forecasting algorithms. "Original-only" and "primary 95%-eligible" designate distinct scoring populations and must never be mixed without labels.
