# XGBoost — Gradient boosted tree model card

**Family:** Gradient-boosted decision tree regression. **Status:** Original selected trial executed, model frozen; new fixed development-only blocked tests trained and verified.

**Selection rationale:** Trees can capture nonlinear and interaction effects in engineered lag/rolling/calendar features, supplying a strong tabular baseline against GRU/LSTM sequence encoders.

**Input/output:** 23 shared tabular features (15 historical statistics + 1 horizon + 7 future calendar attributes); one daily kWh prediction for each of horizons 1–30. Historical values use only origin-available information. Original-only target rows fit; validation selection uses original-only labels.

**Original selected configuration:** objective `reg:squarederror`, max_depth=2, learning_rate=0.035, min_child_weight=20, L2 reg_lambda=20, best iteration index=36 (zero-based), random seed 42. **Search:** 6 logged original XGBoost candidate configurations. Nonnegative clipping was fixed before Test. No neural layers or batch size.

**Frozen original-only validation:** MAE 4.764304, RMSE 6.255510 kWh. **Previously disclosed primary Test:** MAE 4.259968, RMSE 5.289492 kWh (Test error 11.28% lower than primary validation, not by itself proof of any causal season effect).

**New development blocks:** a *newly retrained* XGBoost with 37 fixed trees and the same shallow-depth parameters had mean fold validation MAE 5.558365 kWh across four original-training-only chronological blocks. These are not an independent final Test and do not replace the original checkpoint.

**Strength:** practical, strong nonlinear tabular benchmark, interpretable feature response diagnostics. **Limitations:** relies on explicit historical features, errors vary by season and horizon, correlated 30-day target windows. Evidence: original model file and tuning CSV; new fold checkpoints and configurations in `evidence/development_backtest/`.
