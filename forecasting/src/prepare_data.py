"""Reproduce QudraGrid's origin-safe daily forecasting inputs (no fitted model).

The Phase 2 labels remain unchanged. Historical inputs are reconstructed from
original minute readings, replacing flagged estimates by a past-only carry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
PHASE2 = WORKSPACE / "outputs" / "phase2_final"
LOOKBACK = 28
HORIZON = 30
SEED = 42
PARTITIONS = {
    "train": ("2006-12-16", "2009-09-19"),
    "validation": ("2009-09-20", "2010-04-23"),
    "test": ("2010-04-24", "2010-11-26"),
}
CALENDAR_COLUMNS = [
    "weekday_sin", "weekday_cos", "month_sin", "month_cos",
    "is_weekend", "day_of_year_sin", "day_of_year_cos",
]
HISTORY_COLUMNS = ["causal_input_kwh"] + CALENDAR_COLUMNS + ["original_coverage_fraction"]
HISTORICAL_FEATURES = [
    "origin_lag_1", "origin_lag_2", "origin_lag_3", "origin_lag_7",
    "origin_lag_14", "origin_lag_28", "rolling_mean_7", "rolling_mean_14",
    "rolling_mean_28", "rolling_std_7", "rolling_std_28", "rolling_min_28",
    "rolling_max_28", "week_mean_difference", "history_original_fraction",
]
TABULAR_COLUMNS = HISTORICAL_FEATURES + ["horizon"] + ["target_" + c for c in CALENDAR_COLUMNS]


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def calendar_features(dates) -> pd.DataFrame:
    idx = pd.DatetimeIndex(dates)
    return pd.DataFrame({
        "weekday_sin": np.sin(2 * np.pi * idx.dayofweek / 7),
        "weekday_cos": np.cos(2 * np.pi * idx.dayofweek / 7),
        "month_sin": np.sin(2 * np.pi * (idx.month - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (idx.month - 1) / 12),
        "is_weekend": (idx.dayofweek >= 5).astype(float),
        "day_of_year_sin": np.sin(2 * np.pi * (idx.dayofyear - 1) / 365.25),
        "day_of_year_cos": np.cos(2 * np.pi * (idx.dayofyear - 1) / 365.25),
    }, index=idx)


def origin_features(history: pd.DataFrame) -> dict:
    vals = history.causal_input_kwh.to_numpy(dtype=float)
    out = {f"origin_lag_{lag}": float(vals[-lag]) for lag in [1, 2, 3, 7, 14, 28]}
    out.update({f"rolling_mean_{k}": float(vals[-k:].mean()) for k in [7, 14, 28]})
    out.update({f"rolling_std_{k}": float(vals[-k:].std(ddof=0)) for k in [7, 28]})
    out.update({
        "rolling_min_28": float(vals.min()),
        "rolling_max_28": float(vals.max()),
        "week_mean_difference": float(vals[-7:].mean() - vals[-14:-7].mean()),
        "history_original_fraction": float(history.original_coverage_fraction.mean()),
    })
    return out


def build_arrays(daily: pd.DataFrame, origin_positions: list[int], targets_known: bool = True) -> dict:
    packs = {k: [] for k in ["X_history", "X_future_calendar", "y", "origins", "target_dates", "target_original_only", "baseline_pred", "X_tabular"]}
    records = []
    for i in origin_positions:
        origin = daily.index[i]
        hist = daily.iloc[i - LOOKBACK + 1:i + 1]
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        c = calendar_features(dates)
        f = origin_features(hist)
        x = pd.DataFrame({name: [value] * HORIZON for name, value in f.items()})
        x["horizon"] = np.arange(1, HORIZON + 1)
        for name in CALENDAR_COLUMNS:
            x["target_" + name] = c[name].to_numpy()
        targets = daily.reindex(dates)
        vals = targets.y_kwh.to_numpy(dtype=float) if targets_known else np.full(HORIZON, np.nan)
        orig_only = targets.eligible_100pct.fillna(False).to_numpy(dtype=bool) if targets_known else np.zeros(HORIZON, dtype=bool)
        baseline = np.resize(hist.causal_input_kwh.to_numpy(dtype=float)[-7:], HORIZON)
        packs["X_history"].append(hist[HISTORY_COLUMNS].to_numpy(dtype=np.float64))
        packs["X_future_calendar"].append(c[CALENDAR_COLUMNS].to_numpy(dtype=np.float64))
        packs["X_tabular"].append(x[TABULAR_COLUMNS].to_numpy(dtype=np.float64))
        packs["y"].append(vals)
        packs["origins"].append(str(origin.date()))
        packs["target_dates"].append(dates.strftime("%Y-%m-%d").to_numpy())
        packs["target_original_only"].append(orig_only)
        packs["baseline_pred"].append(baseline)
        for h, date in enumerate(dates):
            records.append({"forecast_origin": str(origin.date()), "target_date": str(date.date()),
                            "horizon": h + 1, "actual_kwh": vals[h],
                            "target_original_only": bool(orig_only[h]),
                            "target_has_estimates": bool(targets.iloc[h].has_estimated_readings) if targets_known else None,
                            "baseline_prediction_kwh": baseline[h]})
    arrays = {k: np.asarray(v) for k, v in packs.items()}
    arrays["origins"] = arrays["origins"].astype("U10")
    arrays["target_dates"] = arrays["target_dates"].astype("U10")
    return {"arrays": arrays, "metadata": pd.DataFrame(records)}


def run(phase2_dir: str | Path | None = None) -> dict:
    for part in ["data", "outputs", "config", "provenance"]:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    phase2_base = Path(phase2_dir).resolve() if phase2_dir is not None else PHASE2
    source = phase2_base / "data" / "clean_dataset_v1.csv"
    source_target = phase2_base / "outputs" / "forecast_daily_target_calendar.csv"
    minute = pd.read_csv(source, usecols=["Date", "Time", "Global_active_power", "is_estimated"])
    ts = pd.to_datetime(minute.Date + " " + minute.Time)
    assert ts.is_monotonic_increasing and not ts.duplicated().any()
    assert (ts.diff().dropna() == pd.Timedelta(minutes=1)).all()
    original = minute.Global_active_power.mask(minute.is_estimated.astype(bool))
    # This operation never consults a later reading; long-gap days remain ineligible.
    causal = original.ffill()
    last_original_pos = pd.Series(np.arange(len(minute)), dtype=float).mask(original.isna()).ffill()
    age = np.arange(len(minute)) - last_original_pos.to_numpy()
    agg = pd.DataFrame({"date": minute.Date, "input_kwh": causal / 60,
                        "original_kwh": original / 60, "carry_age_minutes": age,
                        "original_minute": original.notna().astype(int)}).groupby("date").agg(
        causal_total_kwh=("input_kwh", "sum"), original_energy_kwh=("original_kwh", "sum"),
        max_carry_age_minutes=("carry_age_minutes", "max"), original_minutes_recomputed=("original_minute", "sum"))
    agg.index = pd.to_datetime(agg.index)
    daily = pd.read_csv(source_target, parse_dates=["date"]).set_index("date")
    daily = daily.join(agg)
    assert daily.index.equals(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    assert (daily.original_minutes == daily.original_minutes_recomputed).all()
    assert np.allclose(daily.loc[daily.eligible_100pct, "y_kwh"], daily.loc[daily.eligible_100pct, "causal_total_kwh"], atol=1e-10)
    # An additional72-minute carry cap (5% of a day). Daily completeness alone
    # does not imply this across midnight; the extra cap removes no days here.
    daily["input_eligible"] = daily.eligible_95pct & (daily.max_carry_age_minutes <= 72)
    daily["causal_input_kwh"] = daily.causal_total_kwh.where(daily.input_eligible)
    daily["original_coverage_fraction"] = daily.original_minutes / 1440
    daily["causal_minus_phase2_kwh"] = daily.causal_input_kwh - daily.y_kwh
    daily = daily.join(calendar_features(daily.index))
    assert int(daily.input_eligible.sum()) == int(daily.eligible_95pct.sum())
    daily.to_csv(ROOT / "data" / "forecast_daily_modeling_calendar.csv", index_label="date")

    dictionary = {
        "tabular_feature_columns": TABULAR_COLUMNS,
        "history_feature_columns": HISTORY_COLUMNS,
        "future_calendar_feature_columns": CALENDAR_COLUMNS,
        "target": "y_kwh: unchanged Phase 2 daily total including flagged estimates on 95%-eligible days",
        "historical_consumption": "Original minute active power, flagged estimates discarded and replaced by previous original reading; daily totals only on full 95%-eligible dates",
        "lags": {str(k): f"y_input[t-{k-1}]; lag relative to first future date t+1, fixed for all 30 horizons" for k in [1,2,3,7,14,28]},
        "rolling": "Uncentered historical windows ending at origin; standard deviations use ddof=0",
        "weekday_calendar": "Monday=0, Saturday/Sunday weekend; original French household source dates",
        "year_cycle": "sin/cos of (day_of_year-1)/365.25; deterministic calendar feature",
        "quality": "Historical original coverage is input; realized future quality flags are evaluation metadata only",
    }
    dump_json(ROOT / "config" / "feature_dictionary.json", dictionary)
    summary = []
    eligibility = []
    for part, (start, end) in PARTITIONS.items():
        indices = []
        for i in range(LOOKBACK-1, len(daily)-HORIZON):
            dates = daily.index[i+1:i+1+HORIZON]
            if dates[0] < pd.Timestamp(start) or dates[-1] > pd.Timestamp(end):
                continue
            input_ok = bool(daily.iloc[i-LOOKBACK+1:i+1].input_eligible.all())
            target_ok = bool(daily.iloc[i+1:i+1+HORIZON].eligible_95pct.all())
            eligibility.append({"partition": part, "forecast_origin": str(daily.index[i].date()),
                                "history_28_days_eligible": input_ok, "all_30_targets_eligible": target_ok,
                                "common_eligible": input_ok and target_ok})
            if input_ok and target_ok:
                indices.append(i)
        pack = build_arrays(daily, indices)
        arrays, meta = pack["arrays"], pack["metadata"]
        assert arrays["X_history"].shape == (len(indices),28,9)
        assert arrays["X_future_calendar"].shape == (len(indices),30,7)
        assert arrays["y"].shape == (len(indices),30)
        for name in ["X_history", "X_future_calendar", "X_tabular", "y", "baseline_pred"]:
            assert np.isfinite(arrays[name]).all(), (part, name)
        assert (meta.target_date > meta.forecast_origin).all()
        np.savez_compressed(ROOT / "data" / f"shared_{part}.npz", **arrays)
        meta.insert(0, "partition", part)
        meta.to_csv(ROOT / "data" / f"metadata_{part}.csv", index=False)
        tab = pd.DataFrame(arrays["X_tabular"].reshape(-1,len(TABULAR_COLUMNS)), columns=TABULAR_COLUMNS)
        tab["y_kwh"] = arrays["y"].reshape(-1)
        tab.to_csv(ROOT / "data" / f"tabular_{part}.csv", index=False)
        summary.append({"partition":part,"start_date":start,"end_date":end,"origins":len(indices),
                        "predictions":len(meta),"first_origin":str(daily.index[indices[0]].date()),
                        "last_origin":str(daily.index[indices[-1]].date()),
                        "fully_original_target_predictions":int(meta.target_original_only.sum()),
                        "estimated_target_predictions":int((~meta.target_original_only).sum()),
                        "distinct_target_days":int(meta.target_date.nunique())})
    assert [r["origins"] for r in summary] == [735,92,87]
    pd.DataFrame(summary).to_csv(ROOT / "outputs" / "shared_sample_counts.csv", index=False)
    pd.DataFrame(eligibility).to_csv(ROOT / "outputs" / "origin_eligibility.csv", index=False)
    inference_positions = [i for i in range(LOOKBACK-1,len(daily)) if daily.iloc[i-LOOKBACK+1:i+1].input_eligible.all()]
    demo = build_arrays(daily, [inference_positions[-1]], targets_known=False)
    np.savez_compressed(ROOT / "data" / "shared_inference.npz", **demo["arrays"])
    demo["metadata"].to_csv(ROOT / "data" / "metadata_inference.csv", index=False)
    pd.DataFrame(demo["arrays"]["X_tabular"].reshape(-1,len(TABULAR_COLUMNS)),columns=TABULAR_COLUMNS).to_csv(ROOT/"data"/"tabular_inference.csv",index=False)
    quality = {
        "source_rows":len(minute),"calendar_days":len(daily),
        "eligible_95pct_days":int(daily.eligible_95pct.sum()),
        "estimated_minutes_on_eligible_days":int(daily.loc[daily.eligible_95pct,"estimated_minutes"].sum()),
        "eligible_days_with_any_estimate":int((daily.eligible_95pct & daily.has_estimated_readings).sum()),
        "days_input_total_changed_by_causal_reconstruction":int((daily.causal_minus_phase2_kwh.abs()>1e-10).sum()),
        "max_absolute_input_change_kwh":float(daily.causal_minus_phase2_kwh.abs().max()),
        "max_carry_minutes_on_eligible_days":float(daily.loc[daily.eligible_95pct,"max_carry_age_minutes"].max()),
        "additional_days_excluded_by_72_minute_cap":int((daily.eligible_95pct & ~daily.input_eligible).sum()),
        "source_cleaning_code_found":False,
        "original_cleaning_causality_certified":False,
        "forecast_input_reconstruction_causal":True,
        "targets_unchanged":True,
        "estimated_label_caveat":"95%-eligible targets may contain the original estimates; report 100%-original target-day sensitivity, not a claim of fully observed ground truth.",
    }
    dump_json(ROOT / "outputs" / "causal_input_audit.json", quality)
    daily.loc[daily.eligible_95pct & daily.has_estimated_readings,["y_kwh","causal_input_kwh","causal_minus_phase2_kwh","estimated_minutes","max_carry_age_minutes"]].to_csv(ROOT/"outputs"/"estimated_day_input_reconstruction.csv",index_label="date")
    protocol = {
        "project":"QudraGrid — Group 17", "phase":"3", "seed":SEED,
        "protocol_revision":"1.1 — target-label provenance refinement before final held-out testing",
        "model_seeds":{"XGBoost":42,"TabArena_CatBoost":1701,"GRU":1703,"LSTM":1703},
        "target":"daily household active energy, kWh/day", "horizon":HORIZON,
        "lookback":LOOKBACK,"lookback_status":"Preselected four-week starting configuration; not claimed optimal; retained to limit validation overfitting and unify model comparisons.",
        "origin":"End of day t after its observations are available", "partitions":PARTITIONS,
        "input_source":"Causally reconstructed original-minute history, see causal_input_audit.json",
        "labels":"Unchanged Phase 2 y_kwh; 95% original completeness",
        "common_cohort":"All 28 input days and all30 target days eligible; fullcalendar retained; same735/92/87 origins for every method",
        "tabular_strategy":"Stacked direct regression; fixed origin features + horizon + known target calendar",
        "recurrent_strategy":"28-day history encoder and known future-calendar input; explicit30daily outputs",
        "baseline":"Repeat final7causally available daily values through all30horizons",
        "training_target_mask":"Train losses and target scalers use only100%-original target-day elements; keep every shared origin and all30outputs. Original Phase2 estimated-label provenance is unverified.",
        "selection":"Original-only validation MAE; report both primary95% and original-only MAE/RMSE. Freeze before finaltest.",
        "label_mask_refinement_reason":"Independent protocol audit found that causally reconstructed inputs alone do not resolve potentially noncausal original imputation in training labels. Masking estimated label elements avoids this risk without deleting whole30daywindows.",
        "comparison":"Common rolling origins; future observations within a forecast never become inputs; later origins may use newly observed history",
        "negative_prediction_policy":"Clip learned daily predictions at zero, fixed before validation; record clipping counts",
        "weather_primary":"Excluded pending source/as-of provenance; separate documented experiment only if usable",
        "future_quality":"Retrospective scoring masks only; not model features",
        "demonstration_origin":demo["arrays"]["origins"][0],
        "demonstration_status":"Historical30dayforecast beyond final full input day; not currentJordanianforecast; no claim of observed futurelabels",
        "sample_counts":summary,
    }
    dump_json(ROOT/"config"/"forecasting_protocol.json",protocol)
    source_manifest={str(source):sha256(source),str(source_target):sha256(source_target)}
    dump_json(ROOT/"provenance"/"source_checksums.json",source_manifest)
    dump_json(ROOT/"outputs"/"data_validation_checks.json",{
        "source_chronological_unique_minutes":True,"source_minute_continuity":True,
        "full_daily_calendar_preserved":True,"original_counts_recomputed_match":True,
        "fully_original_input_totals_match_labels":True,"labels_unchanged":True,
        "all30_labels_inside_partition":True,"same_origins_all_methods":True,
        "no_nonfinite_training_features_or_labels":True,
        "causal_reconstruction_past_only":True,"sample_counts_match_phase2_audit":True,
        "no_future_quality_predictors":True,"no_model_fitted_in_preparation":True,
    })
    print(json.dumps({"sample_counts":summary,"quality":quality,"inference_origin":protocol["demonstration_origin"]},indent=2))
    return protocol


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-dir",type=Path,default=None,help="Path to an unpacked completed Phase2 package containing data/ and outputs/")
    args=parser.parse_args()
    run(args.phase2_dir)
