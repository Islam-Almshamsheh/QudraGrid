# QudraGrid — Phase 2 Findings & Handoff

**Completed:** Task 2.1 Electricity Consumption Analysis and Task 2.2 Time-Based Pattern Analysis.
**Dataset:** one household in Sceaux, France; December 2006–November 2010.

## Data quality and cohort

- 2,075,259 records and 11 source columns.
- 0 missing cells, 0 duplicate rows, and 0 duplicate timestamps.
- All 2,075,258 successive intervals are exactly one minute.
- 25,979 records (1.252%) are marked estimated.
- 1,442 calendar dates, including 2 partial boundary dates.
- Primary cohort: 1,417 full days with at least 95% original readings. The cohort retains 311 estimated records (0.0152% of cohort intervals) across 59 days.
- Sensitivity: 95% threshold mean = 26.20 kWh/day; 100% original threshold mean = 25.98 kWh/day (difference 0.86%).

## Task 2.1 — Consumption results

- Mean daily energy: **26.20 kWh/day**; median: **25.94 kWh/day**.
- Standard deviation: **10.00 kWh/day**; coefficient of variation: **38.2%**.
- Mean active power: **1.092 kW**.
- 5th–95th percentile range: **9.19–43.99 kWh/day**.
- Highest daily total: **79.56 kWh** on 2006-12-23; lowest: **4.17 kWh** on 2008-08-25. These are descriptive extremes, not automatically anomalies.

## Task 2.2 — Time-based results

- The mean hourly profile peaks at **20:00 (1.90 kWh in that hour)** and is lowest at **04:00 (0.44 kWh)**.
- Monday–Friday mean: **24.85 kWh/day**; Saturday–Sunday mean: **29.64 kWh/day** (19.3% higher descriptively). Saturday/Sunday is the French dataset's weekend convention, not Jordan's weekend.
- Seasonal mean: winter **33.98 kWh/day**, summer **17.43 kWh/day** (95.0% higher in winter). This does not establish weather causation.
- Pooled month-of-year mean daily energy: December highest; August lowest.

## Dashboard hand-off

**Consumption Analysis:** daily kWh, mean/median, daily trend, rolling mean, coverage, and hourly profile.

**Time Patterns:** day-of-week, weekday/weekend (labelled as France), monthly mean daily energy, month-of-year, and seasonal views.

Monthly visuals show mean daily energy among eligible days, not a full-month bill/total. Display the dataset provenance and quality rule.

## Forecasting hand-off

Use `outputs/daily_consumption_quality_and_metrics.csv`, which preserves the full date calendar and eligibility flags. Do not form lags or 7-day horizons from the filtered cohort as though rows were consecutive. Build features on the actual calendar and retain only consecutive, quality-eligible input/target windows.

## Scope and limitations

This work does not complete Shahad's Tasks 2.3/2.4, train a forecasting model, establish weather impact, or calculate Jordanian tariffs. It describes one historical French household and must not be generalized to Jordanian homes.
