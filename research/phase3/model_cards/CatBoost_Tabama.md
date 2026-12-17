# CatBoost executed via TabArena — Model card

**Family:** Gradient-boosted decision trees. **Framework:** TabArena 0.1.0; the framework is **not** the algorithm. **Status:** Original executed CatBoost learner with saved `.cbm`, wrapper and provenance. Not retrained in the current reporting environment.

**Selection rationale:** Complementary gradient-boosting formulation for the same 23-feature tabular task, allowing an algorithm-family contrast within structured-data forecasting. TabArena was used to execute/evaluate an actual registered CatBoost learner with the project's explicit chronological indices.

**Original selected configuration:** CatBoost c1, depth=4, iterations=250, learning_rate=0.05, L2 leaf regularization=5, training objective RMSE, seed 1701; four original tuning configs. It trains on 21,045 original target rows and validates on 2,654 original-label rows via the explicitly defined split. Serialized generic task metadata includes `task_type=random`, but the actual cached dataset/index separation was independently checked as chronological in the original environment.

**Frozen original-only validation:** MAE 5.691149, RMSE 7.191510 kWh. **Previously disclosed primary Test:** MAE 3.442743, RMSE 4.385100 kWh — the lowest original *observed* Test MAE, **but not the validation-selected model**. It would be incorrect to switch the frozen model based on Test ranking.

**Strength:** nonlinear structured-data alternative, retained framework/algorithm execution evidence. **Limitations:** poorer historical model-selection validation MAE than LSTM, substantial validation/Test period shift, original library-specific runtime to reload full wrapper. The numeric result does not establish Jordanian deployment performance. Source: `models/tabarena/` and `src/tabarena_model.py` inside the original archive.
