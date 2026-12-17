# QudraGrid — Frozen LSTM Deployment Contract

## Frozen model selection

Use `models/lstm/weights.pt`, `models/lstm/scaler.json` and `models/lstm/configuration.json` from the **original Phase 3** source archive. The selected model is a **one-layer, unidirectional LSTM** (hidden width 32; prediction-head width 32; head dropout 0.15), selected on original-only validation MAE before the old test. The new depth-study `LSTM-D2-S1703` checkpoint requires a different architecture and must not be inserted into this one-layer loader.

## Input contract

Historical data: shape `[1,28,9]`, from the previous 28 eligible calendar days through issue day t; each feature must follow the original calendar/quality encoding. Known future calendar data: shape `[1,30,7]` for dates t+1..t+30. Both arrays are converted using the original **frozen train-fitted** scaler, not re-fit to a customer's history. Check finite values, aligned 28/30 day ranges and data-quality eligibility before prediction.

## Inference contract

Construct the original `RecurrentForecaster` architecture from `src/recurrent_models.py`, load the exact weights, set evaluation mode, invoke `predict(model, history_tensor, future_tensor, scaler)`, then export 30 nonnegative daily kWh predictions. Preserve the issue date and target date for each element; do not assume 30 days equals a calendar month.

| Output | Type | Meaning |
|---|---|---|
| forecast_origin | YYYY-MM-DD | End of most recently available input day |
| target_date | YYYY-MM-DD | Forecasted calendar date |
| horizon | 1..30 | Days ahead from issue date |
| predicted_kwh | floating-point >= 0 | Daily active-energy point forecast |
| model | text | `LSTM` plus frozen model identity/version |
| provenance | text | `historical_demo` or explicitly validated live source |

## Historical demonstration

The original documented demonstration issues a forecast from **2010-11-25**, targeting **2010-11-26 through 2010-12-25**. The recorded total is **1,019.872838 kWh**. No actual target values exist for a full comparison over this 30-day demonstration. Do not call it an accurate 2026 Jordan household forecast.

## Interaction with tariff and explanation components

Tariff: aggregate the relevant forecasted daily kWh by the actual verified billing-period dates, and apply only independently checked Jordanian EMRC eligibility and rate rules. Scenario paths may produce illustrative cost variation; the historical residual quantiles are **not calibrated prediction intervals**. A model score is not a cost-savings claim. LLM-generated recommendations must only summarize verified Phase 2/3 analysis and must not invent devices, faults, weather causes or savings.

## Integration acceptance checklist

- [ ] The correct original LSTM model and scaler load together.
- [ ] A known historical 30-day output matches the frozen recorded demonstration within numerical tolerance.
- [ ] The UI shows source household, historical dates, issue date, model version and kWh units.
- [ ] Missing inputs and ineligible days are rejected or clearly flagged, not silently treated as zero.
- [ ] Tariff calculations align days and billing periods and pass official-rule boundary tests.
- [ ] Live integration or hosting is not claimed without a working URL and verified screenshots.
