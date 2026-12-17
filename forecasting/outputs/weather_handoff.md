# Weather and tariff handoff audit

## Verified file integrity

Hayat's raw and clean weather files each contain **34,608 hourly records**, covering 2006-12-16 00:00:00 through 2010-11-26 23:00:00 under the supplied `utc_hour` label. The raw/clean numeric arrays and parsed timestamps are identical. All 1,442 daily aggregates contain 24 hourly records; no numeric weather values are missing.

The merged minute file preserves **all 2,075,259 electricity rows and all 11 source columns**, including quality flags, with **0 mismatched cells** at a numeric tolerance of 1e-12. Its eight weather fields match the unshifted naive hour label for every minute. This validates the mechanical join, but does not establish the electricity timestamp's timezone.

The supplied summary is a **minute-weighted description of repeated hourly weather**: 48/48 checked statistics match to the supplied three decimal places. Its count of 2,075,259 is not that many independent weather observations. Use the hourly source for daily weather aggregation. In particular, summing a precipitation value repeated across 60 minute rows would multiply the hourly quantity; the daily file sums the original hourly values once.

## Timestamp and publication limits

The timezone diagnostic compares unshifted clock labels with a fixed UTC+1 interpretation using full-history consumption correlations. All eight supplied rows were reproduced using hourly means of **original electricity readings, excluding estimated minutes**, with maximum absolute numerical difference 2.77555756156e-16. Correlation cannot identify the true source clock and must not select a timezone using validation/test consumption. The electricity contract therefore retains its original clock-label convention and its existing daily eligibility rules.

The provided CSVs do not include the download URL, requested coordinates, units response, source model/product, retrieval timestamp, original timezone response, forecast issue times, or historical release/revision vintages. `utc_hour` is a supplied label. The filenames identify Sceaux, but the actual request coordinates are not embedded. Column names resemble Open-Meteo, which is an inference rather than confirmed provenance.

Open-Meteo documents its historical archive as a reanalysis service and distinguishes historical weather from archived forecasts. Consequently, a historical weather archive is not proof that the same values were published at a past forecast origin. Its official documentation is relevant background, not evidence that this exact CSV came from that service.[1]

## Prepared features and safe use

`data/weather_daily_utc.csv` aggregates the source hourly data by its supplied UTC-date labels. Values remain in the file's reported units because a units response was not supplied. `data/weather_features_by_origin.csv` preserves all 1,442 electricity calendar dates and contains explicitly delayed candidates:

- Weather daily values from **origin minus seven days**.
- A seven-day temperature mean ending at origin minus seven days.
- The latest source weather date, completeness flag, and an explicit unresolved historical-vintage flag.

There are 1,429 origins with complete candidates. The seven-day buffer excludes target-period weather and makes these event dates safely earlier than the origin under plausible nearby clock offsets. It **does not certify publication/revision availability** or replace absent metadata. These columns are retrospective research candidates; they must not be described as certified real-time forecasting features. They remain fixed throughout a 30-day forecast issued at one origin.

The primary Phase 3 consumption/calendar comparison can proceed. Weather remains a separate Phase 4 comparison. Its source/timezone/vintage limitations must be disclosed before any result is described as evidence of operational forecast improvement. Do not substitute observed weather of the target period for an archived forecast.

## Tariff attachment scope

The supplied table has 5 brackets and 9 test vectors. All 18 tariff-type/vector pairs agree arithmetically with progressive application of the supplied rates. Supplied levy amounts equal 0.001 JOD per kWh, and the supplied totals equal energy plus that levy. This is cross-file arithmetic only: the source booklet, current rates, eligibility, discounts, levies, minimum bills, and whole-bill treatment are **not independently verified here**. Do not use this audit to mark the tariff engine or legal-rule verification complete.

## Outputs and reproducibility

Run `python src/weather_audit.py` from the Phase 3 package or its original project layout. The audit expects the unchanged source attachments in `upload/` and Phase 2 artifacts in `outputs/phase2_final/`, relative to the workspace root. `weather_source_manifest.csv` records SHA-256 hashes; `weather_quality_checks.csv` contains 18 executed checks. This script performs no model training and does not modify inputs.

## References

[1] Open-Meteo, Historical Weather API documentation: https://open-meteo.com/en/docs/historical-weather-api

[2] UCI, Individual Household Electric Power Consumption: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption. The official description identifies a single Sceaux household, minute-level measurements, and the 2006–2010 period; it does not establish an explicit timezone conversion for this project.
