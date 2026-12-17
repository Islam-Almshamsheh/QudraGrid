# GRU — Gated recurrent unit model card

**Family:** Sequence-based recurrent deep learning. **Status:** Original frozen checkpoint, additional logged trial tuning, complete 9-run depth-by-seed subset and four newly trained development-fold checkpoints.

**Selection rationale:** Test whether a computationally compact gated memory encoder captures daily electricity patterns over the most recent 28 consecutive days without manually expressing every interaction as a lag. Compare fairly with LSTM's additional cell-state mechanism.

**Input and output:** Historical 28 × 9 tensor and known future 30 × 7 calendar tensor, plus normalized horizon in shared per-day head. Output 30 daily kWh predictions. One-layer *original frozen* recurrent encoder hidden32, prediction head32, head dropout0.10, AdamW lr0.003, MSE on standardized observed targets, gradient clipping1.0, batch64, original selected checkpoint at epoch18, seed1703.

**Original-only validation:** MAE **4.632987**, RMSE **6.187677**. **Previously disclosed primary Test:** MAE **3.587044**, RMSE **4.428261**. The Test result is descriptive and not a basis for changing the original selection. Three original hyperparameter trials were followed by additional logging and depth tests.

**Depth controlled grid:** hidden32, head48, dropout0.20, lr0.002, Huber objective, batch64, 1/2/3 layers × seeds1703/1704/1705. Across seeds, the **one-layer GRU mean** MAE was **4.632716** kWh, vs two layers 4.672646 and three layers 4.684512. The best *individual* grid run was GRU-D3-S1704 (4.576083). All nine GRU grid checkpoints were reloaded and checked. The new fixed one-layer blocked training averaged 5.292335 kWh across four original-training-only folds.

**Strength:** compact recurrent encoder and strong validation performance. **Limitations:** seed sensitivity, overfitting as layers grow, lack of true Jordanian household verification, correlated forecast-window targets. The original frozen demo selected LSTM on validation MAE, not GRU.
