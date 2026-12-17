# LSTM — Long short-term memory model card (FROZEN DEMO)

**Family:** Sequence-based recurrent deep learning. **Status:** Original frozen selected checkpoint; additional logged hyperparameter configurations; complete nine-run depth/seed subset; four new blocked development-fold checkpoints.

**Selection rationale:** Its explicit recurrent cell state may help retain consumption patterns over 28 historical days and learn useful temporal context for direct multi-horizon forecasts. Comparing LSTM with GRU tests memory-architecture differences using identical historical/future input data.

**Frozen original architecture:** single-layer unidirectional LSTM encoder with hidden32; prediction head32 with tanh and head dropout0.15; calendar/horizon projection; trained with masked standardized-target Huber loss (delta1), AdamW lr0.001, weight_decay0.0001, batch64, gradient norm clip1.0, patience15, original selected epoch36 and seed1703. Training-only scaling. Predict all 30 future daily kWh and clip at zero after inverse scaling. Model artifacts `models/lstm/weights.pt`, `scaler.json` and `configuration.json` must stay together.

**Selection and original final evaluation:** original-only validation MAE **4.523476**, RMSE **6.031130**; historically completed primary Test MAE **3.648018**, RMSE **4.553159**; a **33.47%** MAE reduction vs same-cohort Seasonal Naive (5.483659). Test is **already inspected and no longer fresh for additional choices**. This frozen single-layer LSTM remains the selected demo.

**New depth sensitivity:** fixed alternate setup hidden32, head48, dropout0.20, lr0.002, Huber, 1/2/3 layers and seeds1703–1705. Best individual LSTM-D2-S1703 was **4.458389** original-only Validation MAE (epoch23). Across three seeds, mean MAEs were one-layer 4.651094, two-layer 4.603281, three-layer **4.551726** kWh. New four-fold blocked training (one seed, all within old training partition) averaged **5.267311** for fixed one-layer versus **5.304121** for fixed two-layer LSTM. Therefore no consistent superiority of the deeper model was established.

**Reproducibility caution:** an earlier LSTM-06 log gave 4.495704 versus 4.515250 kWh for a same-configuration one-layer seed-1703 depth rerun. Preserve both distinct executions and the difference. All depth-grid saved checkpoints reloaded and matched predictions within floating-point tolerance, but bitwise retraining is not guaranteed across software versions.

**Strength:** best original selection validation MAE of first four learned model families, suitable existing inference checkpoint, strong comparison baseline for depth sensitivity. **Limitations:** one historic household, non-independent overlapping origins, validation-tuned scores optimistic, no fully untouched new Test for extension, different architecture checkpoints require matching loaders.
