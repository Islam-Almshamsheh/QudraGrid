# TabM — Tabular neural ensemble extension card

**Family:** Tabular deep learning (parameter-efficient MLP-like ensemble). **Status:** Three completed trials *reported in supplied historical log*; no original fitted checkpoints/prediction exports in the supplied ZIPs; no new TabM training executed in this handoff.

**Selection rationale:** Contrast neural learning directly from the engineered 23 numeric tabular features with GRU/LSTM learning from 28 ordered historical days and future calendar features. TabM tests whether sequential recurrence is useful beyond explicit lag/rolling engineering.

**Input/train policy:** 23 numeric tabular features; train-only numeric standardization, standardized observed target; learn ensemble members with squared-error objective and average their outputs, converting back to kWh. The development runner `reference_code/run_development.py` contains a TabM implementation. The historic best logged `TABM-01` original-only validation MAE is **4.655120 kWh**, RMSE **6.218997 kWh**. The exact archived `TABM-01` config/checkpoint/predictions are missing; do not confuse them with `sample_extension_configs.json`, which is explicitly a **new educational example**, not the archived trial settings.

**Strength:** meaningful alternative to both gradient-boosting trees and recurrent neural networks. **Limitations:** unavailable original checkpoint prevents independent validation of the logged best score; TabM package and compatible runtime may require separate environment; no original final independent test score and no verified Jordanian data. **Do not assign new TabM trial metrics without actually executing and saving the run.**
