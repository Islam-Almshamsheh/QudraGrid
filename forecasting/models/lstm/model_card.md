# QudraGrid — LSTM model card

## Status and use

This is an actually trained Phase 3 forecasting artifact for the historical French household. It produces 30 daily energy forecasts in kWh from 28 past daily observations plus known future calendar features. It is not validated on Jordanian households.

The model was trained using 735 shared origins, selected using 92 validation origins, and produces 2,760 validation predictions. Estimated target labels are masked out of training loss, target scaling and validation selection; every origin and all 30 outputs are retained. Final held-out testing is a separate command after shared model selection is frozen. No test file was opened during fitting.

## Architecture

- A single-layer, unidirectional LSTM encoder with 32 hidden units and nine historical features.
- Its final hidden state is repeated across 30 horizons and concatenated with seven known future-calendar features plus the horizon index scaled by 30.
- A shared dense head uses 32 tanh units, dropout 0.15, and one scalar per horizon. The complete output shape is `[samples, 30]`.
- Trainable parameters: 6,849.
- This is a direct forecast from one fixed origin. It never consumes future realized electricity readings to generate later horizons.

## Fitting and original-label selection

Three configurations were predefined per model. Early stopping and trial selection used MAE only on original target days in validation. The chosen model uses HUBER training loss on standardized targets, AdamW learning rate 0.001, weight decay 0.0001, and batch size 64. The selected checkpoint is epoch 36 of 51 epochs executed for that trial. Patience was 15; the maximum was 120 epochs per trial. Gradient norm clipping is 1.0. Shuffling occurs only within the already-defined training examples, never across chronological partitions.

History features and future-calendar features are standardized from training examples only. Target scaling uses only original training target labels: 21,045 values included and 1,005 estimated target elements excluded. The target mean is 27.169881311 kWh and standard deviation 10.204145174 kWh. Huber trials use delta=1 on that standardized scale. Excluded target values are replaced with zero in the standardized loss tensor and given zero loss weight; they cannot affect training gradients. Each batch loss is averaged over its original-label elements.

Target scaling is inverted for evaluation. Nonnegative clipping is a fixed physical postprocessing rule set before held-out testing. A counterfactual audit confirms that perturbing excluded labels does not change the fitted target scaler or original-only selection metrics.

## Validation results

| Cohort | MAE (kWh/day) | RMSE (kWh/day) | Predictions |
|---|---:|---:|---:|
| Primary 95%-eligible targets | 4.541907179 | 6.046962198 | 2,760 |
| Original-only target days, used for selection | 4.523475500 | 6.031130121 | 2,654 |

The primary score includes estimated labels transparently; these were excluded from fitting and selection because the original filling provenance was unresolved. Both cohorts use the same 92 forecast origins. Overlapping 30-day windows generate correlated errors, so the prediction count is not an independent sample count.

## Reproducibility and inference

PyTorch 2.15.0+cpu, CPU, random seed 1703, two threads, deterministic algorithms. Saving and reloading the weights and scaler reproduced all validation predictions exactly: maximum absolute difference 0.0 kWh (tolerance 1e-6).

Files: `weights.pt`, `configuration.json`, `scaler.json`, and `validation_predictions.npy`.

The public API in `src/recurrent_models.py` is `predict_from_arrays(model_dir, history, future_calendar)`. It requires no future targets. Input columns must follow `config/feature_dictionary.json`, with the shared causal preprocessing and calendar convention.

## Limitations

The fixed search budget uses a single seed and chronological validation period. It does not establish globally optimal architectures or lookback. The shared 95% eligibility and estimated-label rules remain in force. No weather is an input to these base recurrent models. MAE and RMSE are error metrics, not calibrated prediction intervals or cost ranges.

Preliminary unmasked-label runs were superseded before test access and archived under `provenance/recurrent_preliminary_unmasked`. Their scores are not the final comparison.

## References

- https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTM.html
- https://docs.pytorch.org/docs/2.15/generated/torch.nn.HuberLoss.html

## Final held-out test, after shared selection freeze

Test predictions were generated at 2026-12-05T19:33:28.018102+00:00, after the shared freeze at 2026-12-05T19:33:18.636190+00:00. Model weights and scalers match the frozen SHA-256 digests; no model was refit or retuned.

| Cohort | MAE (kWh/day) | RMSE (kWh/day) | Predictions |
|---|---:|---:|---:|
| Primary 95%-eligible targets | 3.648017971 | 4.553159410 | 2,610 |
| Original-only target days | 3.542406585 | 4.420814940 | 2,500 |

Both cohorts cover 87 shared origins. LSTM remains the model selected using validation even though GRU has lower test error. Selecting a replacement using these test outcomes would invalidate the held-out selection protocol.

A separate historical demonstration issues 30 forecasts from origin 2010-11-25 for 2010-11-26 through 2010-12-25. Its total is 1019.872837754 kWh. It uses only history and known calendar inputs, without future target values. This is an unscored historical demonstration, not a live forecast for Jordan.
