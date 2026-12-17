# LightGBM — Gradient boosted tree extension card

**Family:** Gradient boosted decision trees. **Status:** Historic completed trials *reported in logs*; new fixed-configuration development-only re-training executed and saved.

**Selection rationale:** Test whether another efficient tree-boosting implementation and different leaf splitting/regularization offer competitive errors on the same 23 engineered consumption/calendar features. This is an additional family implementation, not a recurrent model and not a TabArena algorithm by default.

**Historic evidence:** Legacy experiment log records four completed LightGBM trials and eight failed attempts. Best logged original-only validation result is `LGBM-04`: MAE **4.773608**, RMSE **6.292291** kWh. The exact original `trials/LGBM-04/config.json`, prediction CSV and fitted checkpoint are *not present* in supplied archives. Do **not** describe this exact score as independently reproduced.

**New independent example:** In the new four-block study, a fixed LightGBM with n_estimators=120, learning_rate=0.05, num_leaves=15, max_depth=4, min_child_samples=20, L2 reg_lambda=5, seed 1703, trained on original-only labels, produced fold MAEs 9.058 / 5.518 / 5.518 / 6.151 kWh. Its mean was 6.561469 kWh. All four new saved models and outputs reloaded exactly. This example is **not historic LGBM-04**.

**Strength:** fast, flexible tabular regression experimentation. **Limitations:** original best checkpoint/config unavailable, new fixed configuration not tuned per fold, fold differences, no fresh independent test. Source: `evidence/development_backtest/` and `scripts/development_rolling_backtest.py`.
