# QudraGrid — Phase 2 Findings & Handoff

**Group 17 · Samsung Innovation Campus · 5 December 2026**

**Status: Tasks 2.1–2.4 executed and validated. No Phase 3 model training or evaluation performed.**

## Executive findings and completion status

Phase 2 is fully completed: Tasks 2.1–2.2 have been preserved and verified, and Tasks 2.3–2.4 have been executed and validated. This delivery contains the executed combined notebook, evidence tables, high-resolution charts, a structured GenAI handoff, and the analytical contract for Phase 3. No forecasting model was trained or evaluated in this phase.

The analysis uses 2,075,259 minute records from one historical household in Sceaux, France, from 2006-12-16 17:24:00 to 2010-11-26 21:02:00. The primary cohort remains 1,417 complete days with at least 95% original readings. Average consumption is 26.20 kWh/day; 4.99% of eligible original minutes account for 19.33% of their energy. The largest energy component is the signed unmetered residual (51.19%), followed by the water-heater/AC group.

| Workstream | Status | Evidence |
| --- | --- | --- |
| 2.1 Electricity consumption | Completed; preserved | Daily energy, distribution, variability and completeness sensitivity |
| 2.2 Time-based patterns | Completed; preserved | Hourly, weekday, weekend, monthly, seasonal and annual patterns |
| 2.3 Peak demand and anomalies | Completed; executed | Minute events, rolling 15-minute demand, contextual robust candidate screening and investigations |
| 2.4 Sub-metering | Completed; executed | Grouped energy composition, temporal patterns, peak comparisons and residual audit |
| Dashboard and GenAI | Prepared | Verified KPIs, evidence CSVs, catalog and structured numerical JSON |
| Phase 3 | Analytical handoff prepared | Daily target calendar, 30-day horizon, split and origin feasibility audit; no model results |

## Data provenance, preservation and analytical populations

The cleaned source CSV is included unchanged. Its is_estimated flag distinguishes filled values from original readings; a null-free row is not automatically an observed measurement. The original Phase 2 notebook, HTML report, handoff, README, latest Action Plan and WBS are retained under provenance/. The Action Plan and WBS are the reviewed planning snapshots before this executed completion; their historical status cells were not rewritten. Current Phase 2 completion is recorded in this report and handoff. The existing Tasks 2.1–2.2 calculations and six original chart views were retained; supplementary coverage, weekend, monthly chronology and annual views add context. Standalone CSVs were regenerated from the same validated calculations: they are not claimed to be byte-for-byte recovered copies of earlier standalone exports.

Source SHA-256: 514bcd379bf31217ea670bfd72131dbe55968f1c68ab9dd040f59c6ca8acc901. The source contains 25,979 estimated minutes (1.2518%). There are no null measurement cells, negative source measurements, duplicate timestamps or breaks in the one-minute timestamp sequence. These structural checks do not prove sensor accuracy or validate the original imputation algorithm.

| Analysis | Population / eligibility | Purpose |
| --- | --- | --- |
| Primary daily consumption and sub-metering | Exactly 1,440 rows per day and ≥95% original; estimated minutes remain included and flagged | Preserve the established daily method |
| Hourly consumption and sub-metering | Primary day; exactly 60 rows in the hour and ≥95% original | Match the established Task 2.2 hour profile |
| Minute peak threshold | All 2,049,280 original finite, nonnegative source readings | Historical P95 reference, linear quantile |
| Primary peak events and comparison | 2,040,169 original minutes on primary eligible days | Avoid synthetic peaks from filled readings |
| Rolling 15-minute demand | 15 consecutive original minutes, all inside primary eligible days | Preserve a complete, observed trailing window |
| Daily anomaly screen | Primary daily cohort; estimate counts and quality evidence retained | Seasonal/calendar context for daily energy |
| Hourly anomaly screen | Primary day and all 60 minutes original | Stricter observed evidence for short-period screening |

The full daily calendar contains 1,442 dates. Two boundary dates are partial and excluded from the primary cohort; additional dates fail original-reading completeness. The retained cohort contains 311 estimated minutes across 59 days. Calendar rows are preserved and ineligible primary targets are masked, so excluded dates never become silently adjacent.

| Completeness criterion | Eligible days | Mean daily kWh | Median daily kWh |
| --- | --- | --- | --- |
| ≥95% original | 1417 | 26.199 | 25.938 |
| ≥99% original | 1411 | 26.208 | 25.938 |
| 100% original | 1358 | 25.977 | 25.580 |

The 95% criterion is an operational project rule, not a universal measurement standard.

Power and energy are different quantities: interval household energy (kWh) = Global_active_power (kW) / 60 for a one-minute reading. Sub-meter interval energy (kWh) = recorded Wh / 1,000. Daily energy sums those interval values. The source clock labels are retained; no timezone or daylight-saving correction is inferred. Exactly 1,440 rows per day remains the agreed cohort rule.

## Tasks 2.1–2.2 — Preserved consumption and time patterns

| Measure | Verified result |
| --- | --- |
| Primary household energy | 37,124.507 kWh across eligible days |
| Mean / median daily energy | 26.20 / 25.94 kWh/day |
| Standard deviation / coefficient of variation | 10.00 kWh/day / 38.18% |
| Daily P05–P95 | 9.19–43.99 kWh/day |
| Highest eligible daily energy | 79.56 kWh on 2006-12-23 |
| Lowest eligible daily energy | 4.17 kWh on 2008-08-25 |
| Highest / lowest average hour | 20:00 / 04:00 |
| Weekend / weekday mean | 29.64 / 24.85 kWh/day |
| Winter / summer mean | 33.98 / 17.43 kWh/day |

Daily variation is substantial: the coefficient of variation is 38.18%. Weekend consumption is 19.27% higher than the weekday mean, using Saturday/Sunday for this French household. Winter exceeds summer descriptively, but neither season nor the sub-metering groups establish weather causality. Monthly and annual comparisons use eligible-day means because source boundaries and quality exclusions create unequal coverage.

### Daily consumption and seven-day mean

The primary daily series has mean 26.20 kWh/day and visible seasonal variation. The rolling mean requires seven consecutive eligible calendar days; exclusions remain gaps.

Chart: `figures/01_daily_energy_trend.png` (SVG companion supplied).

### Distribution of eligible daily energy

The median is 25.94 kWh/day and the middle 90% lies between 9.19 and 43.99 kWh/day. Physical extremes are not automatically statistical anomalies.

Chart: `figures/02_daily_energy_distribution.png` (SVG companion supplied).

### Average hourly household energy

The mean profile peaks at 20:00 (1.899 kWh in that hour) and is lowest at 04:00 (0.444 kWh). These are pooled clock-hour observations, not inferred appliance schedules.

Chart: `figures/03_hourly_consumption_profile.png` (SVG companion supplied).

### Day-of-week consumption

Eligible-day means show the weekly pattern without allowing differences in weekday sample counts to dominate the comparison. The relationship is descriptive, not a causal weekend effect.

Chart: `figures/04_weekday_consumption_profile.png` (SVG companion supplied).

### Pooled month-of-year consumption

Calendar-month means pool comparable month numbers across available years. The underlying table reports eligible-day counts; the curve is not a series of full monthly bills.

Chart: `figures/05_month_of_year_consumption.png` (SVG companion supplied).

### Seasonal daily-energy distributions

Winter mean is 33.98 kWh/day versus 17.43 in summer. The distribution view shows within-season spread; no weather variable was tested.

Chart: `figures/06_seasonal_consumption_distribution.png` (SVG companion supplied).

### Daily original-reading coverage

Coverage is retained for all 1,442 dates. The main cohort admits only full days above the 95% threshold and contains 311 explicitly flagged estimates.

Chart: `figures/07_daily_data_coverage.png` (SVG companion supplied).

### Weekday and weekend comparison

The weekend mean is 29.64 kWh/day, compared with 24.85 for weekdays. The 19.27% difference applies only to this source household.

Chart: `figures/08_weekday_weekend_consumption.png` (SVG companion supplied).

### Chronological monthly daily-energy means

Each point summarizes eligible days in a calendar month. Coverage information prevents partial months or excluded days from being mistaken for full-calendar monthly totals.

Chart: `figures/09_monthly_daily_energy_timeline.png` (SVG companion supplied).

### Annual descriptive context

Annual mean daily energy is shown with the uneven calendar coverage made explicit. The first and last source years are partial, so this is not an equal-duration annual consumption comparison.

Chart: `figures/10_annual_daily_energy_context.png` (SVG companion supplied).

## Task 2.3 — Peak demand and sustained demand

A minute is operationally classified as peak demand when its original active power is strictly greater than 3.264 kW, the 95th percentile of all original source readings. P95 is a transparent upper-tail threshold that marks relatively high demand without claiming equipment overload, a fault, or an economically optimal threshold. Ties and the different primary analysis population mean the selected share is 4.986%, not necessarily exactly 5%. The P90/P97.5/P99 sensitivity table shows how the definition affects counts.

| Peak-demand measure | Verified result |
| --- | --- |
| Primary original peak minutes | 101,713 |
| Peak energy / original primary energy | 7,174.640 / 37,116.267 kWh |
| Peak share of original primary energy | 19.33% |
| Contiguous minute events | 15,766 |
| Events censored by eligibility boundaries | 20 |
| Median / P95 observed event duration | 3 / 21 minutes |
| Longest observed event | 244 minutes |
| Maximum original minute power | 11.122 kW at 2009-02-22 17:09:00 |
| Eligible rolling 15-minute windows | 2,039,188 |
| Rolling-demand own P95 | 3.078133 kW |
| Maximum 15-minute mean | 8.6876 kW, ending 2007-02-22 21:17:00 |
| Above rolling-P95 endpoint episodes | 4,600 |

A minute event is a run of consecutive eligible readings above the threshold; an estimated or otherwise ineligible minute breaks it. Duration is the inclusive count of selected one-minute intervals. A boundary flag indicates that an event may be truncated by unavailable eligibility, so its observed duration is not necessarily its complete physical duration. Event-start rates and peak-minute rates are divided by observed exposure; raw counts alone are not used to compare unequal periods.

Rolling demand is a trailing arithmetic mean of 15 consecutive original readings, labeled by the window's final timestamp. Every constituent minute must be eligible. Its P95 is calculated from the eligible rolling means because averaging changes the distribution. Adjacent windows overlap and are dependent; a sequence of above-threshold endpoints is not a set of independent 15-minute events, and its duration is not multiplied by 15. Rolling means or their energies must not be summed as though nonoverlapping billing intervals. The files separately report windows above the minute-P95 threshold.

The highest peak-minute rate is at 20:00: 14.61% of original eligible minutes at that hour exceed the threshold. The highest weekday rate is Sunday (7.67%), and the highest month-of-year rate is December (9.16%). Winter has a higher rate than summer after accounting for the number of observed minutes.

| Season | Original eligible minutes | Peak minutes | Peak-minute rate, % |
| --- | --- | --- | --- |
| Winter | 492,325 | 41,063 | 8.341 |
| Spring | 522,706 | 24,404 | 4.669 |
| Summer | 514,002 | 10,492 | 2.041 |
| Autumn | 511,136 | 25,754 | 5.039 |

| Quantile | Threshold, kW | Peak minutes | Peak share of energy, % |
| --- | --- | --- | --- |
| 0.900 | 2.470 | 203683 | 32.164 |
| 0.950 | 3.264 | 101713 | 19.330 |
| 0.975 | 3.928 | 50961 | 11.156 |
| 0.990 | 4.850 | 20417 | 5.245 |

Threshold sensitivity: the primary threshold remains P95.

The event containing maximum minute demand runs from 2009-02-22 16:48:00 to 2009-02-22 17:43:00: 56 minutes, mean 5.673 kW and 5.295 kWh. The longest event runs from 2007-02-17 21:55:00 to 2007-02-18 01:58:00: 244 minutes, mean 4.036 kW and 16.414 kWh. Both are uncensored in the exported evidence. Neither event alone proves a fault. Energy above the operational threshold is descriptive excess relative to that threshold, not calculated avoidable consumption or savings.

### Minute and rolling-demand thresholds

Minute P95 is 3.264 kW; the stricter observed rolling-window population has a separate rolling P95 of 3.078 kW. The two distributions answer different demand questions.

Chart: `figures/23_01_peak_thresholds.png` (SVG companion supplied).

### Peak-event duration and intensity

Typical observed events are short: median 3 minutes, with P95 duration 21 minutes. The 244-minute run is a longer-duration case, not a representative event.

Chart: `figures/23_02_peak_event_duration_intensity.png` (SVG companion supplied).

### Exposure-adjusted peak patterns

The maximum clock-hour peak rate occurs at 20:00 (14.61%). Hour, weekday, month and season comparisons use available original-minute exposure rather than raw event counts.

Chart: `figures/23_03_peak_temporal_patterns.png` (SVG companion supplied).

### Chronological weekly peak demand

Weekly peak rates retain chronology and exposure information. Periods with excluded or estimated data cannot be treated as fully observed weeks.

Chart: `figures/23_04_weekly_peak_trend.png` (SVG companion supplied).

### Weekday-by-hour peak-rate heatmap

The heatmap locates repeated demand concentrations using a rate within each weekday/hour combination. It identifies monitoring periods but cannot establish the appliances or activities that caused them.

Chart: `figures/23_05_peak_weekday_hour_heatmap.png` (SVG companion supplied).

### Detailed peak-event investigation

The selected high-demand events are shown with neighboring minute readings and the trailing 15-minute average. A short instantaneous maximum and a sustained demand period are distinct observations.

Chart: `figures/23_06_peak_event_investigation.png` (SVG companion supplied).

## Task 2.3 — Contextual anomaly candidates and quality investigation

The statistical screen uses z = log(1 + interval energy in kWh), then modified Z = 0.67448975 × (z − reference median) / reference MAD. The log transform reduces the influence of right skew and allows relative differences across energy levels to be assessed. Median/MAD reduces sensitivity to extreme values; it does not make energy observations normally distributed or independent. Absolute modified Z greater than 3.5 marks a statistical candidate, following the NIST-described convention. It is a review threshold, not a calibrated probability or fault test.

Daily references compare the same month-of-year and weekend status across years. Hourly references additionally match clock hour and require every underlying minute to be original. Each reference must have at least 20 observations and positive MAD; documented broader calendar groups are tried otherwise, and an observation would remain unscored if none qualify. No artificial epsilon inflates a zero-MAD score. In this run no fallback was required: the smallest daily reference has 31 observations and the smallest hourly reference has 30. Full-history pooled references include the observations being screened. They are retrospective descriptive summaries, not out-of-sample anomaly models.

| Screen | Observations | High candidates | Low candidates | All candidates | Candidate rate |
| --- | --- | --- | --- | --- | --- |
| Daily | 1,417 | 2 | 27 | 29 | 2.047% |
| Hourly; 100% original hours | 33,943 | 1,829 | 325 | 2,154 | 6.346% |

The hourly screen flags 6.35% of observations. That is a sizeable candidate review queue and should not be shown as 2,154 faults. Autocorrelation, multimodal household use and narrow context distributions can produce repeated flags. The files therefore group candidates into 18 daily and 1,319 hourly episodes and show sensitivity at cutoffs 3.0, 3.5, 4.0 and 4.5. No candidate was automatically deleted from the dataset.

| Screen | Absolute-score cutoff | High | Low | Candidate rate, % |
| --- | --- | --- | --- | --- |
| daily | 3.000 | 3 | 39 | 2.964 |
| daily | 3.500 | 2 | 27 | 2.047 |
| daily | 4.000 | 1 | 20 | 1.482 |
| daily | 4.500 | 0 | 15 | 1.059 |
| hourly | 3.000 | 2199 | 502 | 7.957 |
| hourly | 3.500 | 1829 | 325 | 6.346 |
| hourly | 4.000 | 1529 | 219 | 5.150 |
| hourly | 4.500 | 1292 | 152 | 4.254 |

| Case | Date | Daily kWh | Context median kWh | Modified Z | Screen result | Estimated minutes | Negative residual minutes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Strongest daily high candidate | 2006-12-26 | 65.5685 | 32.3353 | 4.394 | Candidate | 0 | 0 |
| Strongest daily low candidate | 2008-12-29 | 9.2546 | 32.3353 | -7.489 | Candidate | 0 | 0 |
| Absolute minimum daily energy | 2008-08-25 | 4.1716 | 12.8446 | -1.895 | Not flagged | 0 | 34 |

The strongest daily high candidate is 2006-12-26: 65.5685 kWh compared with its contextual median of 32.3353 kWh. The strongest low candidate is 2008-12-29: 9.2546 kWh versus 32.3353 kWh. Both have entirely original readings and no sub-meter balance discrepancies; that supports their status as unusual recorded consumption, while leaving causes unknown.

The absolute minimum, 4.1716 kWh on 2008-08-25, is not flagged by the contextual screen (modified Z -1.895). Its August weekday context has a different center and spread. It also contains 34 sub-meter balance discrepancies, which remain a separate data-quality concern. This case shows why an extreme ranking, a statistical candidate and a measurement discrepancy must be distinguished.

The longest daily candidate episode is a 7-day low-use sequence from 2007-02-25 to 2007-03-03, averaging 9.432 kWh/day. It contains no estimated minutes or negative residual minutes. The analysis can identify the sustained low-use period; it cannot confirm absence, vacation, a device fault or another cause.

Only 7.16% of peak minutes fall inside flagged hourly candidates. Most operational peaks therefore do not meet the contextual hourly anomaly rule. All 29 daily candidates happen to have zero estimated minutes; the daily-screen methodology still permits the pre-existing 95% rule and records estimate counts. There are 71 estimated runs in the source, the longest lasting 7,226 minutes. These are exported as data-quality evidence, not relabeled consumption anomalies.

### Daily contextual anomaly screening

The screen finds 2 high and 27 low candidates after month/weekend context is considered. The plot retains the daily energy context rather than treating every high value as anomalous.

Chart: `figures/23_07_daily_contextual_anomalies.png` (SVG companion supplied).

### Hourly candidate patterns

The hourly candidate rate is 6.35%, with 1,829 high and 325 low candidates. These are triage observations, not verified equipment faults.

Chart: `figures/23_08_hourly_anomaly_patterns.png` (SVG companion supplied).

### Selected high and low candidate investigations

Selected candidates are compared with nearby observations and contextual thresholds. Supporting evidence includes original-reading coverage, sub-meter components and residual discrepancies; the plots do not assign a cause.

Chart: `figures/23_09_anomaly_candidate_investigations.png` (SVG companion supplied).

### Estimation and data-quality timeline

Estimated runs and eligibility gaps remain visible. The longest filled segment spans 7,226 minutes, so retaining timestamps is materially different from claiming every timestamp contains an original measurement.

Chart: `figures/23_10_quality_timeline.png` (SVG companion supplied).

## Task 2.4 — Grouped sub-metering and signed residual energy

The dataset provides grouped channels: kitchen, laundry room, and water heater/air conditioner. Residual energy equals household interval energy minus those three channel energies. It represents the balance outside these measured groups, together with unresolved measurement/accounting discrepancies. No individual appliance usage, savings, wastage or causal explanation is inferred from the groups.

| Category | Total kWh | Mean daily kWh | Median daily kWh | Share of household energy, % |
| --- | --- | --- | --- | --- |
| Kitchen group | 2,288.057 | 1.615 | 1.118 | 6.163 |
| Laundry-room group | 2,647.700 | 1.869 | 0.689 | 7.132 |
| Water-heater / AC group | 13,185.713 | 9.305 | 9.310 | 35.518 |
| Unmetered residual (signed) | 19,003.037 | 13.411 | 12.651 | 51.187 |

Primary denominator: 37,124.507 kWh on the same 1,417 eligible days for every category.

Contribution percentages are ratios of summed category energy to summed household energy on identical timestamps. They are not averages of daily percentages. Signed residual values remain in the numerator, so components reconcile exactly with household energy. Primary totals include the same flagged estimates as Tasks 2.1–2.2; original-only and consistent-original subsets are separate sensitivity tables.

| Category | Peak share, % | Non-peak share, % | Mean peak kW | Mean non-peak kW |
| --- | --- | --- | --- | --- |
| Kitchen group | 22.59 | 2.23 | 0.956 | 0.021 |
| Laundry-room group | 17.75 | 4.59 | 0.751 | 0.043 |
| Water-heater / AC group | 20.94 | 39.01 | 0.886 | 0.362 |
| Unmetered residual (signed) | 38.73 | 54.17 | 1.639 | 0.502 |

The kitchen and laundry groups contribute a larger fraction of energy during peak minutes. All four components have greater average demand during peaks, including groups whose percentage share declines. Peak/non-peak comparisons therefore present both composition and demand per observed minute, rather than confusing the much longer non-peak exposure with demand intensity.

| Residual-quality measure | Entire source | Primary cohort |
| --- | --- | --- |
| Negative residual minutes | 1,050 | 1,048 |
| Rate among minutes, % | 0.050596 | 0.051360 |
| Dates affected | 143 | 141 |
| Summed deficit magnitude, kWh | 0.308333 | 0.307100 |
| Estimated minutes among discrepancies | 0 | 0 |
| Disagreement with supplied flag | 0 | 0 |

The largest negative residual occurs at 2007-09-23 09:55:00: household energy is 26.6 Wh while the channels sum to 29.0 Wh, a 2.4 Wh deficit. All 1,050 negative-residual episodes last one minute. The total primary deficit is 0.000827% of household energy. Small discrepancies may be consistent with measurement resolution or timing differences, but this dataset does not establish that explanation. Negative residuals are not physical negative unmetered electricity consumption.

No negative residual was clipped, and no source row was removed. The classification tolerance is −1e−12 kWh solely to avoid floating-point zero artifacts. Category shares change by at most 0.001072 percentage points when estimated primary minutes are excluded, and by at most 0.012081 percentage points when inconsistent original minutes are additionally excluded. These sensitivity results support the stability of aggregate shares without resolving individual measurement discrepancies.

### Energy contributions and average daily category energy

The signed residual is the largest aggregate component; water heater/AC is the largest explicitly sub-metered group. Shares use a common household-energy denominator and sum to 100%.

Chart: `figures/task24_01_category_contribution.png` (SVG companion supplied).

### Hourly category composition

The component curves add to the hourly household profile on the same eligible date-hours. Peak mean hours are kitchen 21:00, laundry 14:00, heater/AC 08:00 and signed residual 21:00. These are group-level averages, not individual appliance schedules.

Chart: `figures/task24_02_hourly_category_profile.png` (SVG companion supplied).

### Weekday and seasonal category composition

All groups have higher winter than summer mean energy in this household. Sample counts accompany the averages; differences are descriptive and cannot by themselves establish temperature, occupancy or appliance causes.

Chart: `figures/task24_03_weekday_and_season_composition.png` (SVG companion supplied).

### Monthly category composition through time

The stacked values are mean category kWh per eligible day in each month. Excluded days and partial boundary months are retained in coverage tables, so the plot is not a collection of monthly electricity bills.

Chart: `figures/task24_04_monthly_category_composition.png` (SVG companion supplied).

### Composition and demand during peak versus non-peak minutes

The left view compares category shares and the right compares duration-adjusted average demand. A smaller share during peaks does not imply lower absolute demand.

Chart: `figures/task24_05_peak_vs_nonpeak_composition.png` (SVG companion supplied).

### Residual discrepancy size and chronology

All 1,050 source inconsistencies remain visible. Their maximum magnitude is 2.4 Wh per minute; their cause remains unconfirmed.

Chart: `figures/task24_06_negative_residual_audit.png` (SVG companion supplied).

### Daily category energy with calendar gaps

Every category uses the complete daily calendar. Rolling category means require seven consecutive eligible days and therefore do not bridge data-quality exclusions.

Chart: `figures/task24_07_daily_category_series.png` (SVG companion supplied).

### Weekly category patterns and coverage

The lines summarize mean category energy per eligible day in a chronological week. Shaded weeks have fewer than seven eligible days; restricted sums must not be reported as complete-week totals.

Chart: `figures/task24_08_weekly_category_profile.png` (SVG companion supplied).

## Dashboard and GenAI handoff

The exported tables separate summary cards, calendar series, events, contextual evidence and data-quality details. A user-facing dashboard should display the historical French-household provenance and the applicable eligibility denominator. Keep detailed quality tables accessible as supporting evidence rather than implying that every retained row is original.

| Dashboard component | Primary output files | Interpretation requirement |
| --- | --- | --- |
| Overview KPIs | dashboard_kpis.csv; consumption_summary_kpis.csv | Show units, historical source and cohort |
| Consumption and time patterns | daily_consumption_quality_and_metrics.csv; daily_consumption_trend.csv; hourly/weekday/monthly/seasonal profile CSVs | Preserve date gaps and report eligible-day means |
| Demand peaks | peak_anomaly_kpis.csv; peak_minute_events.csv; peak_rolling15_events.csv; peak_pattern_*.csv | Distinguish P95 peaks, censored events and overlapping rolling windows |
| Candidate review | anomaly_*_candidates.csv; anomaly_investigations.csv; anomaly_context_references.csv; anomaly_contiguous_episodes.csv | Display candidate status, score, context and quality; do not call it a confirmed fault |
| Category composition | task24_category_energy_summary.csv; task24_*_category_profile.csv; task24_peak_vs_nonpeak_category_comparison.csv | Use common energy denominators and group-level labels |
| Quality evidence | data_quality_*.csv; task24_negative_residual_minute_audit.csv; task24_residual_quality_summary.csv | Retain estimates, eligibility and signed inconsistencies |
| GenAI wording layer | genai_verified_findings.json | Phrase supported findings using their evidence references and limitations |
| Schema and reproducibility | output_catalog.csv; validation_summary.json; provenance_manifest.json | Use listed columns/units and keep source identity traceable |

The LLM is a wording layer over computed evidence. It may suggest reviewing historically high-demand periods or inspecting a statistically unusual recorded period, while explaining that the cause is not known. It must not invent kWh savings, monetary savings, tariffs, appliance identities, occupancy explanations, causality or confirmed faults. Threshold-exceedance energy is not a savings estimate. The JSON is numerical evidence and bounded interpretation, not a trained recommendation model.

- Supported example: ‘Historical high-demand minutes occurred most often at 20:00 in this household; this is a useful period to review in the demand chart.’
- Supported example: ‘The signed unmetered residual accounts for 51.19% of recorded eligible-day energy; the available sub-metering cannot identify individual appliances within it.’
- Unsupported example to avoid: ‘Switching a named appliance off at a specific hour will save a stated amount.’ No intervention or tariff analysis was executed here.

## Phase 3 analytical handoff — daily kWh for the next 30 days

The target is daily household energy in kWh for 30 consecutive future calendar days. forecast_daily_target_calendar.csv retains all dates, original/estimated coverage and masked ineligible targets. The 95% eligible series can contain estimates and is not fully observed ground truth; a separate fully original target field supports sensitivity analysis. The filtered primary-cohort CSV must never be treated as a consecutive daily sequence for lags or targets.

| Partition | First date | Last date | Calendar days | 95%-eligible days | 7-day-history candidates | 28-day-history candidates |
| --- | --- | --- | --- | --- | --- | --- |
| train | 2006-12-16 | 2009-09-19 | 1009 | 1000 | 820 | 735 |
| validation | 2009-09-20 | 2010-04-23 | 216 | 211 | 113 | 92 |
| test | 2010-04-24 | 2010-11-26 | 217 | 206 | 108 | 87 |

Initial Action Plan allocation: floor(70% × calendar dates), floor(15%), then the remainder. These are coverage candidates, not forecasting results.

- Forecast origin is the end of day t, after its measurements are available. Targets are t+1 through t+30. Every target window must remain within its assigned partition; training labels cannot cross into validation or test.
- Historical lookbacks for validation/test may use earlier partitions because those readings precede the forecast origin. All models must use the same chosen origins, target dates, horizons and quality masks.
- Weekly Seasonal Naive repeats the seven observed days ending at t across all 30 forecast days: yhat[t+h] = y[t−6+((h−1) mod 7)], for h=1,…,30. It never substitutes observed future consumption for later forecasts.
- The learned-model tracks remain XGBoost, a distinct explicitly named additional tabular learner through TabArena, GRU and LSTM. TabArena is a framework; its name alone is not a second algorithm. The actual learner, version and configuration must be recorded.
- Historical consumption and rolling features must stop at the origin. A lag indexed relative to a future target can accidentally point into the forecast period; direct-origin features, a documented recursive prediction policy or horizon-specific availability checks are required.
- Future calendar dates, weekdays and month numbers are known. Weather must be lagged observed weather or an archived forecast available at issue time. Actual weather observed during the future forecast period is unavailable information.
- Fit model-side scalers, imputers, feature selection and learned encoders on training data only. Full-history EDA thresholds, contextual anomaly references and future realized quality flags cannot silently become model inputs or preprocessing fitted on held-out periods.
- Report MAE and RMSE separately, overall and for each horizon from 1 to 30, with origin and prediction counts. Both daily metrics have kWh/day units. RMSE weights larger errors more heavily; neither metric is a confidence interval or tariff-cost range.
- The aim of at least 15% lower MAE than Seasonal Naive remains a project target. No model MAE, RMSE, improvement, weather benefit or saving has been measured in Phase 2. Tune using validation only and freeze choices before the held-out test.

Imputation provenance remains unresolved: is_estimated tells us that a value was filled, but does not establish whether its supporting measurements were available at the forecast origin. The original cleaning algorithm must be inspected before estimated inputs are used for forecasting. The origin audit includes fully original input and target alternatives so this risk is visible rather than hidden.

| Partition | 7-day original inputs / 95% targets | 7-day all-original inputs + targets | 28-day original inputs / 95% targets | 28-day all-original inputs + targets |
| --- | --- | --- | --- | --- |
| train | 560 | 34 | 69 | 0 |
| validation | 73 | 0 | 4 | 0 |
| test | 81 | 0 | 6 | 0 |

Strict-window sensitivity demonstrates feasibility limits; it does not replace the agreed primary cohort.

Requiring every input day and all 30 target days to be 100% original removes all validation/test origins for both audited lookbacks, and all 28-day-history training origins. Scattered short estimates can eliminate many otherwise usable windows. This is a Phase 3 protocol and missing-data-provenance decision, not a failure to complete descriptive Phase 2. The shared quality and evaluation policy must be accepted before model comparisons; the 95% cohort was not changed to manufacture stricter windows.

A next-30-days forecast is not necessarily a full calendar month or the tariff billing period. Any cost calculation must align known and forecast consumption to the verified billing period and quantify uncertainty near tariff boundaries. This phase calculates neither Jordanian tariffs nor forecast cost ranges. MAE/RMSE cannot be substituted directly for those ranges.

## Limitations and validation evidence

- One household in historical France is not a representative sample of French or Jordanian homes. Jordanian dashboard context does not change the origin or representativeness of these measurements.
- Filled readings preserve chronological continuity; they do not restore an observed measurement. No new cleaning, causal reconstruction or verification of the original imputation algorithm was performed.
- The 95% rule and all additional eligibility masks are explicit project choices. Estimated values retained in daily totals may affect those totals, even when aggregate sensitivity is small.
- P95 peaks are high-demand observations. Median/MAD flags are statistical candidates. Residual imbalance is a measurement/accounting issue. None is, by itself, a confirmed equipment fault.
- The robust reference groups pool historical years, include the screened observations and have temporal dependence. The candidate threshold has no established false-positive rate for this household, and no labeled faults exist to measure detector accuracy.
- Grouped sub-meters cannot disaggregate individual appliances. Signed residual balances unresolved discrepancies; it is not all waste or automatically controllable consumption.
- Partial and excluded days make some chronological periods incomplete. Eligible-day means and exposure rates are appropriate descriptions; incomplete sums are not full bills or complete annual totals.
- Weather impact, causal savings, tariff costs, model performance and LLM production integration were not tested. The handoff files prepare those agreed downstream interfaces without claiming results.

The final notebook executed 23 code cells with 0 error outputs. All 26 cross-task numerical and methodological checks passed. Independent checks reconcile minute masks with event counts/durations, peak energy with source sums, category totals with original columns, percentages with common denominators, residual flags with recomputed signs, and candidate scores with their stored reference evidence.

| Validation area | Result |
| --- | --- |
| Source integrity | Same row count and SHA-256 as recovered input |
| Preserved daily method | 1,417 primary days; 1,442 calendar dates |
| Peak events | Raw-mask count, run starts, durations and energy reconcile |
| Sub-meter accounting | Maximum minute reconciliation error 1.39e-17 kWh; shares sum to 100% |
| Residual data-quality flag | 0 disagreements |
| Anomaly evidence | Stored scores reproduce from median/MAD; valid reference sizes; no estimated hourly inputs |
| Forecasting handoff | Calendar and target boundaries checked; 30-day horizon retained; no training |

## Deliverables, reproducibility and references

- QudraGrid_Phase2_EDA.ipynb — complete executed notebook covering Tasks 2.1–2.4, dashboard outputs and analytical forecasting handoff.
- QudraGrid_Phase2_EDA_Report.html — this standalone report, with every chart embedded.
- figures/ — 28 charts in both high-resolution PNG and scalable SVG formats; original baseline views exported at 300 dpi and new task charts at 240 dpi.
- outputs/ — 63 CSVs, verified task summaries, GenAI numerical findings, forecasting contract, validation results, execution receipts and provenance manifest. output_catalog.csv lists CSV row counts, column counts and schemas.
- QudraGrid_Phase2_Findings_and_Handoff.md — the report's numerical findings, methodology and handoff in a portable text document.
- README_Phase2.txt, requirements.txt and run_phase2.py — execution instructions and the reproducible pipeline.
- data/clean_dataset_v1.csv — the unchanged source used for all results; provenance/ retains earlier deliverables and planning references.
- The final ZIP contains the complete Phase 2 package, including source data, code and generated deliverables.

Reproduce the analysis by extracting the full package, installing requirements.txt, and running python run_phase2.py from its root. Alternatively open the final notebook and use Run All with the working directory set to the package root. The report generator reads the generated outputs rather than creating its own numerical findings. The original input and archived prior work are preserved.

| Reference | Use in this analysis | URL |
| --- | --- | --- |
| UCI Individual Household Electric Power Consumption | Household provenance; kW/Wh definitions; grouped sub-meter descriptions; residual-energy formula; dataset attribution and CC BY 4.0 license | https://archive.ics.uci.edu/dataset/235/individual |
| NIST/SEMATECH e-Handbook, Detection of Outliers | Median/MAD modified-Z convention and candidate threshold; screening rather than proof | https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm |
| Official TabArena repository | Framework terminology for the Phase 3 modeling handoff | https://github.com/autogluon/tabarena |

Dataset attribution: Georges Hebrail and Alice Berard, Individual Household Electric Power Consumption, UCI Machine Learning Repository, donated 2012. The supplied cleaned derivative is analyzed with its quality flags intact. Reference definitions support the methodology; every numerical finding in this report is computed from the included cleaned CSV.
