"""Audit the supplied weather handoff without changing the Phase 2 source data.

This module creates descriptive provenance checks and explicitly delayed weather
candidate features. It does not certify historical issue-time availability and
does not train or select a forecasting model.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parents[1]
UPLOAD = ROOT / "upload"
SOURCE = ROOT / "outputs/phase2_final/data/clean_dataset_v1.csv"
DAILY_SOURCE = ROOT / "outputs/phase2_final/outputs/forecast_daily_target_calendar.csv"
WEATHER_COLS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "apparent_temperature", "precipitation", "surface_pressure",
    "cloud_cover", "wind_speed_10m",
]
FILES = [
    "sceaux_weather_raw.csv", "sceaux_weather_clean.csv",
    "clean_dataset_v1_weather_merged.csv", "sceaux_weather_summary_stats.csv",
    "timezone_alignment_diagnostics.csv", "emrc_tariff_brackets_v1.csv",
    "emrc_tariff_test_vectors_v1.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def weighted_median(counter: Counter) -> float:
    values = np.array(sorted(counter), dtype=float)
    counts = np.array([counter[v] for v in values], dtype=np.int64)
    n = int(counts.sum())
    cumulative = counts.cumsum()
    positions = ((n - 1) // 2, n // 2)
    return float(np.mean([values[np.searchsorted(cumulative, p, side="right")] for p in positions]))


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run() -> dict:
    out = BASE / "outputs"
    data = BASE / "data"
    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(UPLOAD / "sceaux_weather_raw.csv")
    clean = pd.read_csv(UPLOAD / "sceaux_weather_clean.csv")
    raw_time = pd.to_datetime(raw["time"], errors="raise")
    clean_time = pd.to_datetime(clean["utc_hour"], errors="raise")
    weather = clean.set_index(pd.DatetimeIndex(clean_time))[WEATHER_COLS].sort_index()
    expected_time = pd.date_range(clean_time.min(), clean_time.max(), freq="h")
    checks = []

    def check(name: str, passed: bool, evidence: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "evidence": evidence})

    check("raw_clean_same_row_count", len(raw) == len(clean), f"raw={len(raw)}; clean={len(clean)}")
    check("raw_clean_same_numeric_values", np.array_equal(raw[WEATHER_COLS].to_numpy(), clean[WEATHER_COLS].to_numpy()), "Exact parsed numeric equality across all eight weather variables.")
    check("raw_clean_same_timestamps", np.array_equal(raw_time.to_numpy(), clean_time.to_numpy()), "Formatting/name changed; parsed timestamps are identical.")
    check("unique_hourly_timestamps", not clean_time.duplicated().any(), f"duplicates={int(clean_time.duplicated().sum())}")
    check("continuous_hourly_index", np.array_equal(clean_time.to_numpy(), expected_time.to_numpy()), f"expected={len(expected_time)}; actual={len(clean_time)}")
    check("weather_no_missing_numeric_values", clean[WEATHER_COLS].notna().all().all(), f"missing={int(clean[WEATHER_COLS].isna().sum().sum())}")
    check("weather_humidity_and_cloud_0_to_100", clean[["relative_humidity_2m", "cloud_cover"]].ge(0).all().all() and clean[["relative_humidity_2m", "cloud_cover"]].le(100).all().all(), "Schema-level range check; no claim of source/unit verification.")
    check("weather_precipitation_and_wind_nonnegative", clean[["precipitation", "wind_speed_10m"]].ge(0).all().all(), "No negative precipitation or wind values.")

    base_cols = list(pd.read_csv(SOURCE, nrows=0).columns)
    merged_cols = list(pd.read_csv(UPLOAD / "clean_dataset_v1_weather_merged.csv", nrows=0).columns)
    check("merged_base_columns_present", set(base_cols).issubset(merged_cols), "All authoritative electricity and quality-flag columns are present.")
    mismatches = {c: 0 for c in base_cols}
    max_diffs = {c: 0.0 for c in base_cols if c not in ["Date", "Time"]}
    minute_count = 0
    merged_missing = {c: 0 for c in WEATHER_COLS}
    value_counts = {c: Counter() for c in WEATHER_COLS}
    offset_mismatches = {offset: {c: 0 for c in WEATHER_COLS} for offset in [0, 1, 2]}
    offset_missing = {offset: 0 for offset in [0, 1, 2]}
    hourly_parts = []
    first_timestamp = None
    last_timestamp = None
    source_rows = merged_rows = 0
    for a, b in zip_longest(pd.read_csv(SOURCE, chunksize=250_000), pd.read_csv(UPLOAD / "clean_dataset_v1_weather_merged.csv", chunksize=250_000)):
        if a is None or b is None or len(a) != len(b):
            raise AssertionError("The merged file does not preserve the source row count/order.")
        source_rows += len(a)
        merged_rows += len(b)
        for c in base_cols:
            if c in ["Date", "Time"]:
                bad = a[c].to_numpy() != b[c].to_numpy()
            else:
                av, bv = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
                bad = ~np.isclose(av, bv, rtol=0, atol=1e-12, equal_nan=True)
                diffs = np.abs(av-bv)
                if np.isfinite(diffs).any():
                    max_diffs[c] = max(max_diffs[c], float(np.nanmax(diffs)))
            mismatches[c] += int(bad.sum())
        ts = pd.to_datetime(a["Date"] + " " + a["Time"], errors="raise")
        hours = ts.dt.floor("h")
        if first_timestamp is None:
            first_timestamp = ts.iloc[0]
        last_timestamp = ts.iloc[-1]
        is_original = a.is_estimated.eq(0)
        hp = pd.DataFrame({"hour": hours, "power_sum": a.Global_active_power, "minute_count": 1, "original_power_sum": a.Global_active_power.where(is_original, 0), "original_minute_count": is_original.astype(int)}).groupby("hour", sort=True).sum()
        hourly_parts.append(hp)
        for c in WEATHER_COLS:
            merged_missing[c] += int(b[c].isna().sum())
            value_counts[c].update(b[c].dropna().value_counts().to_dict())
        for offset in [0, 1, 2]:
            matched = weather.reindex(pd.DatetimeIndex(hours) - pd.Timedelta(hours=offset))
            offset_missing[offset] += int(matched.isna().any(axis=1).sum())
            for c in WEATHER_COLS:
                v = b[c].to_numpy(dtype=float)
                reference = matched[c].to_numpy(dtype=float)
                valid = np.isfinite(reference)
                offset_mismatches[offset][c] += int((valid & ~np.isclose(v, reference, rtol=0, atol=1e-12)).sum())
        minute_count += len(a)
    check("merged_row_count_preserved", source_rows == merged_rows, f"source={source_rows}; merged={merged_rows}")
    check("merged_base_values_preserved", sum(mismatches.values()) == 0, f"mismatched cells={sum(mismatches.values())}; tolerance=1e-12")
    check("merged_weather_complete", sum(merged_missing.values()) == 0, f"missing weather cells={sum(merged_missing.values())}")
    check("merged_weather_uses_unshifted_clock_labels", sum(offset_mismatches[0].values()) == 0 and offset_missing[0] == 0, "Each minute matches the weather row at the same naive clock-hour label; this is not proof that the electricity clock is UTC.")
    pd.DataFrame([{"column": c, "mismatched_cells": mismatches[c], "max_absolute_numeric_difference": max_diffs.get(c, np.nan)} for c in base_cols]).to_csv(out / "weather_merge_column_audit.csv", index=False)
    pd.DataFrame([{"assumed_electricity_offset_from_UTC_hours": offset, "missing_matched_minutes": offset_missing[offset], **{f"{c}_mismatched_minutes": offset_mismatches[offset][c] for c in WEATHER_COLS}} for offset in [0, 1, 2]]).to_csv(out / "weather_merge_alignment_audit.csv", index=False)

    supplied_summary = pd.read_csv(UPLOAD / "sceaux_weather_summary_stats.csv").set_index("Unnamed: 0")
    summary_rows = []
    hourly_summary = []
    for c in WEATHER_COLS:
        counter = value_counts[c]
        values = np.array(list(counter), dtype=float)
        counts = np.array(list(counter.values()), dtype=np.int64)
        n = int(counts.sum())
        mean = float(np.average(values, weights=counts))
        std = float(np.sqrt(np.dot(counts, (values-mean)**2) / (n-1)))
        stats = {"count": n, "mean": mean, "std": std, "min": float(values.min()), "median": weighted_median(counter), "max": float(values.max())}
        for stat, actual in stats.items():
            supplied = float(supplied_summary.loc[c, stat])
            summary_rows.append({"variable": c, "statistic": stat, "supplied": supplied, "recomputed_minute_weighted": actual, "difference": actual-supplied, "matches_rounded_3dp": bool(np.isclose(round(actual, 3), supplied, rtol=0, atol=1e-9))})
        hourly_summary.append({"variable": c, "count": len(weather), "mean": float(weather[c].mean()), "std": float(weather[c].std()), "min": float(weather[c].min()), "median": float(weather[c].median()), "max": float(weather[c].max())})
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "weather_summary_reconciliation.csv", index=False)
    pd.DataFrame(hourly_summary).to_csv(out / "weather_hourly_summary_recomputed.csv", index=False)
    check("supplied_summary_matches_minute_weighted_data", summary_df.matches_rounded_3dp.all(), f"{int(summary_df.matches_rounded_3dp.sum())}/{len(summary_df)} statistics match rounded to three decimals; repeated minute rows are not independent weather observations.")

    electricity_hourly = pd.concat(hourly_parts).groupby(level=0).sum()
    electricity_hourly["mean_power_kw"] = electricity_hourly.power_sum / electricity_hourly.minute_count
    electricity_hourly["original_mean_power_kw"] = electricity_hourly.original_power_sum / electricity_hourly.original_minute_count.replace(0, np.nan)
    diagnostics = pd.read_csv(UPLOAD / "timezone_alignment_diagnostics.csv")
    diag_rows = []
    for row in diagnostics.itertuples(index=False):
        offset = 0 if row.alignment == "UTC" else 1
        join = electricity_hourly[["original_mean_power_kw"]].rename(columns={"original_mean_power_kw": "mean_power_kw"}).copy()
        join[["temperature_2m", "apparent_temperature"]] = weather[["temperature_2m", "apparent_temperature"]].reindex(join.index-pd.Timedelta(hours=offset)).to_numpy()
        month = join.index.month
        if row.subset == "Winter": join = join[np.isin(month, [12, 1, 2])]
        elif row.subset == "Summer": join = join[np.isin(month, [6, 7, 8])]
        elif row.subset == "Shoulder": join = join[~np.isin(month, [12, 1, 2, 6, 7, 8])]
        ct = float(join.mean_power_kw.corr(join.temperature_2m))
        ca = float(join.mean_power_kw.corr(join.apparent_temperature))
        diag_rows.append({"alignment": row.alignment, "subset": row.subset, "hourly_rows": len(join), "scored_original_hourly_means": int(join.mean_power_kw.notna().sum()), "electricity_rule": "hourly mean of original minute readings; estimated minutes excluded", "supplied_corr_temp": row.corr_temp, "recomputed_hourly_corr_temp": ct, "temp_abs_difference": abs(row.corr_temp-ct), "supplied_corr_apparent_temp": row.corr_apparent_temp, "recomputed_hourly_corr_apparent_temp": ca, "apparent_abs_difference": abs(row.corr_apparent_temp-ca)})
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(out / "weather_timezone_diagnostics_review.csv", index=False)
    check("timezone_diagnostics_reproduced_from_original_readings", diag_df[["temp_abs_difference", "apparent_abs_difference"]].max().max() < 1e-12, "All eight rows reproduced using hourly means of original electricity readings, excluding estimated minutes. Correlation is not a timezone identification test.")

    daily = weather.resample("D").agg(
        weather_hour_count=("temperature_2m", "count"),
        temperature_mean=("temperature_2m", "mean"),
        temperature_min=("temperature_2m", "min"),
        temperature_max=("temperature_2m", "max"),
        apparent_temperature_mean=("apparent_temperature", "mean"),
        relative_humidity_mean=("relative_humidity_2m", "mean"),
        dew_point_mean=("dew_point_2m", "mean"),
        precipitation_sum_reported_units=("precipitation", "sum"),
        surface_pressure_mean=("surface_pressure", "mean"),
        cloud_cover_mean=("cloud_cover", "mean"),
        wind_speed_mean=("wind_speed_10m", "mean"),
    )
    daily.index.name = "date"
    daily["utc_source_first_hour"] = daily.index
    daily["utc_source_last_hour"] = daily.index + pd.Timedelta(hours=23)
    daily["units_and_source_product_verified"] = False
    daily.to_csv(data / "weather_daily_utc.csv", date_format="%Y-%m-%d %H:%M:%S")
    check("daily_utc_has_24_hours", daily.weather_hour_count.eq(24).all(), f"daily rows={len(daily)}; all have 24 hourly weather records")

    target = pd.read_csv(DAILY_SOURCE, parse_dates=["date"]).set_index("date")
    candidate = pd.DataFrame(index=target.index)
    candidate.index.name = "forecast_origin_date"
    candidate["latest_weather_utc_date"] = candidate.index - pd.Timedelta(days=7)
    for name in ["temperature_mean", "temperature_min", "temperature_max", "apparent_temperature_mean", "relative_humidity_mean", "precipitation_sum_reported_units"]:
        candidate[f"weather_{name}_lag7_from_origin"] = daily[name].shift(7).reindex(candidate.index)
    candidate["weather_temperature_mean_past7_ending_lag7"] = daily.temperature_mean.rolling(7, min_periods=7).mean().shift(7).reindex(candidate.index)
    feature_cols = [c for c in candidate if c.startswith("weather_")]
    candidate["candidate_features_complete"] = candidate[feature_cols].notna().all(axis=1)
    candidate["historical_publication_vintage_verified"] = False
    candidate["use_status"] = "retrospective_candidate_only_not_asof_certified"
    candidate.to_csv(data / "weather_features_by_origin.csv", date_format="%Y-%m-%d")
    check("candidate_weather_uses_only_earlier_event_dates", (candidate.latest_weather_utc_date < candidate.index).all(), "Latest candidate event date is origin minus seven days; no future target-period weather is used. Publication/vintage availability remains unverified.")

    tariff = pd.read_csv(UPLOAD / "emrc_tariff_brackets_v1.csv")
    vectors = pd.read_csv(UPLOAD / "emrc_tariff_test_vectors_v1.csv")
    tariff_rows = []
    for row in vectors.itertuples(index=False):
        for kind in ["subsidized", "non_subsidized"]:
            groups = tariff[tariff.tariff_type.eq(kind)].sort_values("tier")
            energy = 0.0
            for tier in groups.itertuples(index=False):
                upper = float("inf") if pd.isna(tier.max_kwh) else tier.max_kwh
                energy += max(0, min(row.monthly_kwh, upper)-tier.min_kwh) * tier.rate_jod
            supplied = getattr(row, f"{kind}_energy_jod")
            total = getattr(row, f"{kind}_total_no_min_jod")
            tariff_rows.append({"monthly_kwh": row.monthly_kwh, "tariff_type": kind, "recomputed_progressive_energy_jod": energy, "supplied_energy_jod": supplied, "energy_matches": bool(np.isclose(energy, supplied, rtol=0, atol=1e-9)), "supplied_rural_levy_jod": row.rural_levy_jod, "levy_equals_one_fils_per_kwh": bool(np.isclose(row.rural_levy_jod, row.monthly_kwh*0.001, rtol=0, atol=1e-9)), "supplied_total_matches_energy_plus_levy": bool(np.isclose(total, supplied+row.rural_levy_jod, rtol=0, atol=1e-9)), "official_rules_independently_verified": False})
    tariff_df = pd.DataFrame(tariff_rows)
    tariff_df.to_csv(out / "weather_tariff_arithmetic_audit.csv", index=False)
    check("tariff_files_arithmetically_consistent", tariff_df[["energy_matches", "levy_equals_one_fils_per_kwh", "supplied_total_matches_energy_plus_levy"]].all().all() and np.allclose(tariff.rate_jod, tariff.rate_fils/1000), "Internal arithmetic consistency only. Eligibility, discounts, minimums, levies and official current rules are not legally verified by this audit.")

    manifest = [{"file": str((UPLOAD/name).relative_to(ROOT)), "size_bytes": (UPLOAD/name).stat().st_size, "sha256": sha256(UPLOAD/name), "role": "user_supplied_unchanged"} for name in FILES]
    manifest.append({"file": str(SOURCE.relative_to(ROOT)), "size_bytes": SOURCE.stat().st_size, "sha256": sha256(SOURCE), "role": "authoritative_unchanged_phase2_electricity_source"})
    pd.DataFrame(manifest).to_csv(out / "weather_source_manifest.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "weather_quality_checks.csv", index=False)

    result = {
        "status": "Weather integrity audit complete; as-of forecasting provenance unresolved",
        "source_hourly_rows": len(weather),
        "source_daily_rows": len(daily),
        "source_start_utc_label": str(weather.index.min()),
        "source_end_utc_label": str(weather.index.max()),
        "raw_clean_numeric_values_identical": bool(np.array_equal(raw[WEATHER_COLS].to_numpy(), clean[WEATHER_COLS].to_numpy())),
        "electricity_rows_in_source_and_merge": source_rows,
        "electricity_timestamp_start": str(first_timestamp),
        "electricity_timestamp_end": str(last_timestamp),
        "unchanged_base_columns": len(base_cols),
        "base_mismatched_cells": int(sum(mismatches.values())),
        "merged_weather_missing_cells": int(sum(merged_missing.values())),
        "merged_weather_unshifted_hour_mismatched_cells": int(sum(offset_mismatches[0].values())),
        "weather_unique_hours_in_electricity_merge": len(electricity_hourly),
        "summary_statistics_matching_rounded_3dp": int(summary_df.matches_rounded_3dp.sum()),
        "summary_statistics_checked": len(summary_df),
        "timezone_diagnostic_max_absolute_reproduction_error": float(diag_df[["temp_abs_difference", "apparent_abs_difference"]].max().max()),
        "candidate_weather_origin_rows": len(candidate),
        "candidate_weather_complete_origin_rows": int(candidate.candidate_features_complete.sum()),
        "candidate_weather_minimum_event_lag_days": 7,
        "candidate_status": "Retrospective delayed-weather candidates only; not certified historical issue-time inputs",
        "source_clock_rule": "Preserve electricity source clock labels. The supplied merge aligns identical naive hour labels to utc_hour. Do not infer or select a timezone from correlation.",
        "historical_weather_provenance": {
            "provider": "Not established from the CSVs; column names resemble the Open-Meteo schema, which is an inference only",
            "coordinates": "not supplied",
            "source_product_model": "not supplied",
            "retrieval_url_and_timestamp": "not supplied",
            "units_metadata": "not supplied",
            "historical_publication_or_revision_vintages": "not supplied",
            "forecast_issue_times": "not supplied",
            "asof_availability_certified": False,
        },
        "recommendation": "Proceed with the primary consumption/calendar Phase 3 models. Keep weather as a separate Phase 4 experiment; any use of these candidates must disclose unverified source/timezone/vintage provenance, and cannot establish production-as-of forecasting benefit.",
        "tariff_files": {"bracket_rows": len(tariff), "test_vector_rows": len(vectors), "internal_arithmetic_cases": len(tariff_df), "all_internal_checks_passed": bool(tariff_df[["energy_matches", "levy_equals_one_fils_per_kwh", "supplied_total_matches_energy_plus_levy"]].all().all()), "official_rule_verification": "Not performed; supplied verified_date and booklet label are provenance claims, not independent confirmation"},
        "validation": {"checks": len(checks), "passed": sum(c["passed"] for c in checks), "all_passed": all(c["passed"] for c in checks)},
        "official_reference_urls": ["https://open-meteo.com/en/docs/historical-weather-api", "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption"],
    }
    write_json(out / "weather_audit_summary.json", result)

    report = f"""# Weather and tariff handoff audit

## Verified file integrity

Hayat's raw and clean weather files each contain **{len(weather):,} hourly records**, covering {weather.index.min()} through {weather.index.max()} under the supplied `utc_hour` label. The raw/clean numeric arrays and parsed timestamps are identical. All {len(daily):,} daily aggregates contain 24 hourly records; no numeric weather values are missing.

The merged minute file preserves **all {source_rows:,} electricity rows and all {len(base_cols)} source columns**, including quality flags, with **{sum(mismatches.values()):,} mismatched cells** at a numeric tolerance of 1e-12. Its eight weather fields match the unshifted naive hour label for every minute. This validates the mechanical join, but does not establish the electricity timestamp's timezone.

The supplied summary is a **minute-weighted description of repeated hourly weather**: {int(summary_df.matches_rounded_3dp.sum())}/{len(summary_df)} checked statistics match to the supplied three decimal places. Its count of {source_rows:,} is not that many independent weather observations. Use the hourly source for daily weather aggregation. In particular, summing a precipitation value repeated across 60 minute rows would multiply the hourly quantity; the daily file sums the original hourly values once.

## Timestamp and publication limits

The timezone diagnostic compares unshifted clock labels with a fixed UTC+1 interpretation using full-history consumption correlations. All eight supplied rows were reproduced using hourly means of **original electricity readings, excluding estimated minutes**, with maximum absolute numerical difference {result['timezone_diagnostic_max_absolute_reproduction_error']:.12g}. Correlation cannot identify the true source clock and must not select a timezone using validation/test consumption. The electricity contract therefore retains its original clock-label convention and its existing daily eligibility rules.

The provided CSVs do not include the download URL, requested coordinates, units response, source model/product, retrieval timestamp, original timezone response, forecast issue times, or historical release/revision vintages. `utc_hour` is a supplied label. The filenames identify Sceaux, but the actual request coordinates are not embedded. Column names resemble Open-Meteo, which is an inference rather than confirmed provenance.

Open-Meteo documents its historical archive as a reanalysis service and distinguishes historical weather from archived forecasts. Consequently, a historical weather archive is not proof that the same values were published at a past forecast origin. Its official documentation is relevant background, not evidence that this exact CSV came from that service.[1]

## Prepared features and safe use

`data/weather_daily_utc.csv` aggregates the source hourly data by its supplied UTC-date labels. Values remain in the file's reported units because a units response was not supplied. `data/weather_features_by_origin.csv` preserves all {len(candidate):,} electricity calendar dates and contains explicitly delayed candidates:

- Weather daily values from **origin minus seven days**.
- A seven-day temperature mean ending at origin minus seven days.
- The latest source weather date, completeness flag, and an explicit unresolved historical-vintage flag.

There are {int(candidate.candidate_features_complete.sum()):,} origins with complete candidates. The seven-day buffer excludes target-period weather and makes these event dates safely earlier than the origin under plausible nearby clock offsets. It **does not certify publication/revision availability** or replace absent metadata. These columns are retrospective research candidates; they must not be described as certified real-time forecasting features. They remain fixed throughout a 30-day forecast issued at one origin.

The primary Phase 3 consumption/calendar comparison can proceed. Weather remains a separate Phase 4 comparison. Its source/timezone/vintage limitations must be disclosed before any result is described as evidence of operational forecast improvement. Do not substitute observed weather of the target period for an archived forecast.

## Tariff attachment scope

The supplied table has {len(tariff)} brackets and {len(vectors)} test vectors. All {len(tariff_df)} tariff-type/vector pairs agree arithmetically with progressive application of the supplied rates. Supplied levy amounts equal 0.001 JOD per kWh, and the supplied totals equal energy plus that levy. This is cross-file arithmetic only: the source booklet, current rates, eligibility, discounts, levies, minimum bills, and whole-bill treatment are **not independently verified here**. Do not use this audit to mark the tariff engine or legal-rule verification complete.

## Outputs and reproducibility

Run `python src/weather_audit.py` from the Phase 3 package or its original project layout. The audit expects the unchanged source attachments in `upload/` and Phase 2 artifacts in `outputs/phase2_final/`, relative to the workspace root. `weather_source_manifest.csv` records SHA-256 hashes; `weather_quality_checks.csv` contains {len(checks)} executed checks. This script performs no model training and does not modify inputs.

## References

[1] Open-Meteo, Historical Weather API documentation: https://open-meteo.com/en/docs/historical-weather-api

[2] UCI, Individual Household Electric Power Consumption: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption. The official description identifies a single Sceaux household, minute-level measurements, and the 2006–2010 period; it does not establish an explicit timezone conversion for this project.
"""
    (out / "weather_handoff.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run()
