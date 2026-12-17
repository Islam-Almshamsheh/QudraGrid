# Independent data and forecasting protocol audit

**46/46 independent checks passed.** No model prediction file, model metric, or test-performance result was read. The audit examined data content, dates, quality masks and feature construction only.

## Verified construction

Minute-average kW was independently converted to daily kWh using decimal sums on three sample full days. A separate integer predecessor scan reproduced causal minute replacements and daily totals without calling the preparation code. All exported Phase 2 targets and their NaN positions remain unchanged.

All input histories, lag offsets, weekly-baseline lookup dates, fixed historical features across the 30 horizons, target dates and source label masks were checked by independent calendar lookups. Full calendar continuity and target-partition separation hold. Deterministic future-calendar inputs were checked against Python calendar calculations.

## Accepted label-provenance refinement

Causal reconstruction resolves the input-side concern. The original cleaning algorithm remains unavailable, so estimated labels are not certified as independent of later information. The parent execution lead accepted masking estimated target elements from training loss and validation model selection for every learned track. The shared origins and all 30 outputs remain fixed, while the primary 95% evaluation and original-only sensitivity are both retained. This audit verifies that source-derived masks contain 21,045 training and 2,654 validation original-only target elements; model-side mask enforcement must be confirmed in the model implementation audit.

## Coverage and selection limitations

| Partition | Calendar days | Eligible days | Origins | Unique scored dates | Eligible-date coverage |
|---|---:|---:|---:|---:|---:|
| train | 1009 | 1000 | 735 | 851 | 85.10% |
| validation | 216 | 211 | 92 | 150 | 71.09% |
| test | 217 | 206 | 87 | 145 | 70.39% |

The common cohort requires every one of the 28 historical dates and 30 future target dates to meet the declared rules. Therefore the reported results apply to this eligible forecasting cohort, rather than all calendar days in each partition. Gaps reduce coverage in uneven temporal blocks. Report unique target-date counts and the date ranges alongside the larger number of overlapping forecast elements.

The 72-minute carry cap is a separate safeguard: a cross-midnight gap can exceed 72 minutes in total even when the next day meets 95% original coverage. In the present dataset the cap excludes no additional eligible days. A 28-day lookback was fixed to establish a shared four-week input, not selected as a proven optimum.

## Weather experiment assessment

A single controlled retrospective validation ablation is scientifically useful if its limited interpretation is explicit. Use the same original-only training/selection masks, common origins, fixed model configuration, and lagged source-event dates. A weather improvement would support additional predictive signal in this retrospective proxy dataset. It would not certify historical publication availability, establish correct timezone alignment, validate archived weather forecasts, or demonstrate transfer to Jordanian households. Do not use whole-series correlations to choose a timezone. Keep this extension outside the primary model ranking and the main operational benefit claim.

## Evidence

The JSON companion contains all check results, independently recomputed source masks, calendar-coverage counts, source/script/protocol hashes, and decimal energy examples. It contains no model test scores.

## Protocol metadata refresh

The protocol hash was refreshed after model-specific seed metadata was added before the shared final-test freeze. All 46 independent data checks were rerun successfully; no features, labels, masks, shared data or models were changed by the audit.
