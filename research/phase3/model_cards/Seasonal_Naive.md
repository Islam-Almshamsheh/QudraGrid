# Seasonal Naive — Baseline model card

**Family:** Statistical forecasting benchmark. **Status:** Original completed; frozen baseline, and newly recomputed across four development folds.

**Selection rationale:** The original EDA showed weekly consumption patterns, so the most useful minimum benchmark repeats the last seven observed historical daily totals across the next 30 future dates. Unlike a learned model, it has no trainable layers, optimizer, loss, or fitted parameters.

**Data and inference:** Daily historical energy (kWh) from the previous seven causally available eligible days; repeat the known pattern with horizon mapping 1→day t−6, 2→day t−5, …, 7→day t, 8→day t−6. Do not replace a later day with a new true target from inside the forecast horizon. This avoids recursive target leakage. A separate, fixed 28-day historical window remains shared with the learned models.

**Frozen original-only validation:** MAE 6.068735 kWh, RMSE 7.997697 kWh. **Previously disclosed primary test:** MAE 5.483659, RMSE 6.888636. The new four-block development average fold MAE was 7.714487 kWh, reflecting different historical periods.

**Strength:** transparent, reproducible, very fast. **Limitation:** cannot learn long-range or seasonal nonlinearity beyond weekly repetition. A benchmark, not a candidate neural architecture. See `sources/QudraGrid_Phase3_Complete/QudraGrid_Phase3/src/tree_models.py` and original frozen outputs.
