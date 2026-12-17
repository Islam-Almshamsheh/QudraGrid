from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tariff_engine import calculate_tariff
from llm_recommendations import build_facts, get_recommendations
STATIC_RECOMMENDATIONS = [
        ("Spread out high-use activities", "Avoid running several high-consumption appliances at the same time when practical."),
        ("Review evening electricity use", "Check which activities contribute to higher use during the evening and adjust schedules where convenient."),
        ("Keep an eye on unusual days", "When a day looks different from your normal pattern, review the appliances and activities used that day."),
        ("Check the remaining household use", "Review devices that are not covered by the three measured groups, especially equipment that operates for long periods."),
        ("Plan around expected consumption", "Use the 30-day forecast as a guide when planning household electricity use."),
    ]
ROOT = Path(__file__).resolve().parent
P2 = ROOT / "data" / "phase2"
P3 = ROOT / "data" / "phase3"

st.set_page_config(
    page_title="QudraGrid | Smart Energy",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Overview",
    "Consumption Analytics",
    "Peak Demand & Anomalies",
    "Residual & Sub-metering Analysis",
    "Forecasting & Cost Estimation",
    "Recommendations",
]


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    file_path = ROOT / path
    if not file_path.is_file():
        return pd.DataFrame()
    return pd.read_csv(file_path)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict[str, Any]:
    file_path = ROOT / path
    if not file_path.is_file():
        return {}
    with file_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    return value if isinstance(value, dict) else {}


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if pd.notna(number) else default
    except (TypeError, ValueError):
        return default


# Phase 2 outputs are the verified summaries generated from the Phase 1 dataset.
D = {
    "kpis": load_csv("data/phase2/consumption_summary_kpis.csv"),
    "daily": load_csv("data/phase2/daily_consumption_primary_cohort.csv"),
    "hourly": load_csv("data/phase2/hourly_consumption_profile.csv"),
    "weekday": load_csv("data/phase2/weekday_consumption_profile.csv"),
    "weekend": load_csv("data/phase2/weekday_vs_weekend_summary.csv"),
    "peak_events": load_csv("data/phase2/peak_minute_events.csv"),
    "peak_hour": load_csv("data/phase2/peak_pattern_hour.csv"),
    "peak_weekday": load_csv("data/phase2/peak_pattern_weekday.csv"),
    "peak_heatmap": load_csv("data/phase2/peak_pattern_weekday_hour.csv"),
    "daily_anomalies": load_csv("data/phase2/anomaly_daily_candidates.csv"),
    "sub_summary": load_csv("data/phase2/task24_category_energy_summary.csv"),
    "sub_daily": load_csv("data/phase2/task24_daily_energy_and_quality_full_calendar.csv"),
    "peak_summary": load_json("data/phase2/task23_summary.json"),
}

# Phase 3 selected LSTM forecast only. No alternative-model outputs are loaded.
FORECAST = load_csv("data/phase3/forcast_30d.csv")
BILL_REFERENCE = load_json("data/phase3/bill_forcast.json")
if not FORECAST.empty:
    FORECAST["date"] = pd.to_datetime(FORECAST["date"], errors="coerce")
    FORECAST["forecast_kwh"] = pd.to_numeric(FORECAST["forecast_kwh"], errors="coerce")
    FORECAST = FORECAST.dropna(subset=["date", "forecast_kwh"]).sort_values("date").reset_index(drop=True)

for key in ("daily", "peak_events", "daily_anomalies", "sub_daily"):
    if not D[key].empty:
        date_column = "date" if "date" in D[key].columns else ("start" if "start" in D[key].columns else "timestamp")
        if date_column in D[key].columns:
            D[key][date_column] = pd.to_datetime(D[key][date_column], errors="coerce")


def metric_value(name: str, fallback: float = 0.0) -> float:
    frame = D["kpis"]
    if frame.empty or not {"metric", "value"}.issubset(frame.columns):
        return fallback
    values = frame.loc[frame["metric"].astype(str) == name, "value"]
    return safe_float(values.iloc[0], fallback) if not values.empty else fallback


def money(value: float) -> str:
    return f"{value:,.2f} JOD"


def current_tariff_profile() -> str:
    return st.session_state.get("tariff_profile", "supported")


def chart_style(fig: go.Figure, height: int = 330) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#26384D", "family": "Arial, sans-serif"},
        legend_title_text="",
        hoverlabel={"bgcolor": "#FFFFFF", "font": {"color": "#14243D"}},
    )
    fig.update_xaxes(showgrid=False, linecolor="#DCE4ED", tickfont={"color": "#26384D"})
    fig.update_yaxes(gridcolor="#E8EDF3", zeroline=False, tickfont={"color": "#26384D"})
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def hero(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<section class="hero"><h1>{title}</h1><p>{subtitle}</p></section>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str) -> None:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# One correctly-scoped style block; no raw CSS is rendered in the page body.
st.markdown(
    """
    <style>
      .stApp, [data-testid="stAppViewContainer"] { background:#EEF2F6; color:#14243D; }
      [data-testid="stHeader"] { background:rgba(238,242,246,.96); }
      .block-container { max-width:1500px; padding-top:1.15rem; padding-bottom:2rem; }
      [data-testid="stSidebar"] { background:#101D32; }
      [data-testid="stSidebar"] * { color:#F5F7FA; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label { color:#F5F7FA !important; }
      .hero { background:linear-gradient(110deg,#14243D,#203B5B); padding:1.2rem 1.45rem;
              border-radius:14px; color:#FFFFFF; margin-bottom:1.05rem; border:1px solid #314A68; }
      .hero h1 { margin:0; color:#FFFFFF; font-size:1.85rem; font-weight:800; }
      .hero p { margin:.35rem 0 0; color:#E2EAF3; font-size:.98rem; }
      .kpi-card { background:#FFFFFF; border:1px solid #DCE4ED; border-radius:13px;
                  padding:16px 17px; min-height:94px; box-shadow:0 1px 3px rgba(15,23,42,.05); }
      .kpi-label { color:#52657D; font-size:.86rem; font-weight:650; }
      .kpi-value { color:#14243D; font-size:1.55rem; font-weight:800; margin-top:9px; }
      h2, h3, h4 { color:#14243D; }
      p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color:#26384D; }
      div[data-baseweb="select"] > div { background:#FFFFFF !important; border-color:#BCC9D8 !important; }
      div[data-baseweb="select"] * { color:#14243D !important; }
      [data-baseweb="popover"], [role="listbox"] { background:#FFFFFF !important; }
      [role="option"] { color:#14243D !important; background:#FFFFFF !important; }
      [role="option"]:hover { background:#EAF0F6 !important; }
      [data-baseweb="calendar"] { background:#FFFFFF !important; color:#14243D !important; }
      input, textarea { color:#14243D !important; background:#FFFFFF !important; }
      [data-testid="stNumberInput"] button { color:#14243D !important; background:#F8FAFC !important; }
      [data-testid="stDataFrame"] { background:#FFFFFF; border:1px solid #DCE4ED; border-radius:10px; }
      [data-testid="stAlert"] { border-radius:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Navigation only. The tariff profile selector intentionally does not appear here.
with st.sidebar:
    st.markdown("## ⚡ QudraGrid")
    st.caption("SMART HOUSEHOLD ENERGY")
    page = st.radio("NAVIGATION", PAGES, label_visibility="visible")
    st.divider()
    st.caption("QudraQrid Team")

# Verify the linked LSTM forecast and its corresponding bill file.
forecast_total = float(FORECAST["forecast_kwh"].sum()) if not FORECAST.empty else 0.0
bill_total = safe_float(BILL_REFERENCE.get("total_kwh"), -1.0)
bill_file_matches_forecast = bool(
    not FORECAST.empty
    and len(FORECAST) == 30
    and abs(forecast_total - bill_total) <= 1e-6
    and str(BILL_REFERENCE.get("source_model", "")).upper() == "LSTM"
)

# Shared overview figures.
primary_total = metric_value("total_energy_in_primary_cohort_kwh")
average_daily = metric_value("mean_daily_energy_kwh")
peak_kw = safe_float(D["peak_summary"].get("highest_original_minute_kw"))
profile = current_tariff_profile()
if bill_file_matches_forecast:
    bill_key = "bill_supported" if profile == "supported" else "bill_non_supported"
    stored_bill = BILL_REFERENCE.get(bill_key, {})
    overview_cost = safe_float(stored_bill.get("estimated_energy_cost_jod"), calculate_tariff(forecast_total, profile)["estimated_energy_cost_jod"])
else:
    overview_cost = calculate_tariff(forecast_total, profile)["estimated_energy_cost_jod"] if forecast_total else 0.0


# -----------------------------------------------------------------------------
# 1. OVERVIEW — four headline measures only.
# -----------------------------------------------------------------------------
if page == "Overview":
    hero("Welcome to QudraGrid")
    cols = st.columns(4)
    with cols[0]:
        kpi("Total consumption", f"{primary_total:,.1f} kWh")
    with cols[1]:
        kpi("Average consumption", f"{average_daily:,.2f} kWh/day")
    with cols[2]:
        kpi("Peak consumption", f"{peak_kw:,.2f} kW")
    with cols[3]:
        kpi("Estimated cost", money(overview_cost))


# -----------------------------------------------------------------------------
# 2. CONSUMPTION ANALYTICS — daily use and time patterns.
# -----------------------------------------------------------------------------
elif page == "Consumption Analytics":
    hero("Consumption Analytics", "Explore household electricity use over time.")
    daily = D["daily"].copy()
    if daily.empty:
        st.warning("Consumption history is not available in the project data.")
    else:
        daily = daily.dropna(subset=["date"]).sort_values("date")
        min_date = daily["date"].min().date()
        max_date = daily["date"].max().date()
        selected = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="consumption_date_range",
        )
        if isinstance(selected, (tuple, list)):
            start_date = selected[0]
            end_date = selected[1] if len(selected) > 1 else selected[0]
        else:
            start_date = end_date = selected
        if start_date and end_date:
            daily = daily[daily["date"].dt.date.between(start_date, end_date)]

        if daily.empty:
            st.info("There are no eligible readings in the selected date range.")
        else:
            cols = st.columns(3)
            with cols[0]:
                kpi("Average daily use", f"{daily['energy_kwh_including_estimates'].mean():.2f} kWh")
            with cols[1]:
                kpi("Highest daily use", f"{daily['energy_kwh_including_estimates'].max():.2f} kWh")
            with cols[2]:
                kpi("Days shown", f"{len(daily):,}")

            trend = px.line(
                daily,
                x="date",
                y="energy_kwh_including_estimates",
                labels={"date": "Date", "energy_kwh_including_estimates": "Daily use (kWh)"},
                title="Daily electricity consumption",
            )
            trend.update_traces(line_color="#C15A1C", line_width=2)
            chart_style(trend, 350)

    st.markdown("### Time-based patterns")
    left, right = st.columns(2)
    with left:
        hourly = D["hourly"]
        if not hourly.empty:
            fig = px.line(
                hourly,
                x="hour",
                y="mean_hourly_energy_kwh",
                markers=True,
                labels={"hour": "Hour of day", "mean_hourly_energy_kwh": "Average use (kWh)"},
                title="Average use by hour",
            )
            fig.update_traces(line_color="#C15A1C", line_width=2)
            fig.update_xaxes(dtick=2)
            chart_style(fig, 310)
    with right:
        weekday = D["weekday"].copy()
        if not weekday.empty:
            fig = px.bar(
                weekday,
                x="weekday",
                y="mean",
                labels={"weekday": "Day", "mean": "Average daily use (kWh)"},
                title="Average use by day",
            )
            fig.update_traces(marker_color="#203B5B")
            chart_style(fig, 310)

    weekend = D["weekend"].copy()
    if not weekend.empty:
        weekend["Day type"] = weekend["is_weekend"].map(
            {True: "Weekend (Saturday–Sunday)", False: "Weekdays (Monday–Friday)"}
        )
        fig = px.bar(
            weekend,
            x="Day type",
            y="mean",
            labels={"mean": "Average daily use (kWh)"},
            title="Weekdays compared with weekends",
        )
        fig.update_traces(marker_color=["#203B5B", "#C15A1C"])
        chart_style(fig, 290)


# -----------------------------------------------------------------------------
# 3. PEAK DEMAND & ANOMALIES — plain-language summaries.
# -----------------------------------------------------------------------------
elif page == "Peak Demand & Anomalies":
    hero("Peak Demand & Anomalies", "See when electricity demand is highest and review unusual days.")
    summary = D["peak_summary"]
    highest = safe_float(summary.get("highest_original_minute_kw"))
    event_count = int(safe_float(summary.get("peak_events")))
    longest = int(safe_float(summary.get("longest_observed_event_minutes")))
    unusual_days = D["daily_anomalies"]
    if not unusual_days.empty and "candidate" in unusual_days:
        unusual_days = unusual_days[as_bool(unusual_days["candidate"])].copy()

    cols = st.columns(4)
    with cols[0]:
        kpi("Highest recorded demand", f"{highest:.2f} kW")
    with cols[1]:
        kpi("High-demand periods", f"{event_count:,}")
    with cols[2]:
        kpi("Longest high-demand period", f"{longest:,} min")
    with cols[3]:
        kpi("Unusual days", f"{len(unusual_days):,}")

    left, right = st.columns(2)
    with left:
        peak_hour = D["peak_hour"]
        if not peak_hour.empty:
            fig = px.bar(
                peak_hour,
                x="hour",
                y="peak_minutes_pct",
                labels={"hour": "Hour of day", "peak_minutes_pct": "High-demand time (%)"},
                title="When high demand occurs",
            )
            fig.update_traces(marker_color="#C15A1C")
            fig.update_xaxes(dtick=2)
            chart_style(fig, 320)
    with right:
        peak_weekday = D["peak_weekday"].copy()
        if not peak_weekday.empty:
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            peak_weekday["Day"] = peak_weekday["weekday_num"].astype(int).map(lambda n: days[n])
            fig = px.bar(
                peak_weekday,
                x="Day",
                y="peak_minutes_pct",
                labels={"peak_minutes_pct": "High-demand time (%)"},
                title="High demand by day",
            )
            fig.update_traces(marker_color="#203B5B")
            chart_style(fig, 320)

    events = D["peak_events"].copy()
    if not events.empty:
        st.markdown("### Highest-demand periods")
        events["start"] = pd.to_datetime(events["start"], errors="coerce")
        events = events.sort_values("max_demand_kw", ascending=False).head(12)
        display_events = pd.DataFrame({
            "Date": events["start"].dt.strftime("%d %b %Y"),
            "Start": events["start"].dt.strftime("%H:%M"),
            "Duration": events["duration_minutes"].round(0).astype("Int64").astype(str) + " min",
            "Average demand": events["mean_demand_kw"].map(lambda x: f"{x:.2f} kW"),
            "Highest demand": events["max_demand_kw"].map(lambda x: f"{x:.2f} kW"),
        })
        st.dataframe(display_events, width="stretch", hide_index=True)

    if not unusual_days.empty:
        st.markdown("### Days with unusual consumption")
        unusual_days = unusual_days.sort_values("modified_z", key=lambda values: values.abs(), ascending=False).head(15)
        display_anomalies = pd.DataFrame({
            "Date": pd.to_datetime(unusual_days["timestamp"], errors="coerce").dt.strftime("%d %b %Y"),
            "Pattern": unusual_days["direction"].map({"high": "Higher than usual", "low": "Lower than usual"}).fillna("Different from usual"),
            "Daily use": unusual_days["energy_kwh"].map(lambda x: f"{x:.2f} kWh"),
        })
        st.dataframe(display_anomalies, width="stretch", hide_index=True)
    st.caption("Unusual readings are prompts for review; they do not by themselves identify a fault or its cause.")


# -----------------------------------------------------------------------------
# 4. RESIDUAL & SUB-METERING ANALYSIS — measured groups and remaining use.
# -----------------------------------------------------------------------------
elif page == "Residual & Sub-metering Analysis":
    hero("Residual & Sub-metering Analysis", "See how household electricity use is shared across the measured groups.")
    groups = D["sub_summary"].copy()
    if groups.empty:
        st.warning("Sub-metering results are not available in the project data.")
    else:
        name_map = {
            "Kitchen group": "Kitchen",
            "Laundry-room group": "Laundry",
            "Water-heater / AC group": "Water heater / air conditioning",
            "Unmetered residual": "Remaining household use",
        }
        groups["Display group"] = groups["category_label"].map(name_map).fillna(groups["category_label"])
        groups = groups.sort_values("category_energy_kwh", ascending=False)
        fig = px.pie(
            groups,
            names="Display group",
            values="category_energy_kwh",
            hole=0.48,
            title="Share of household electricity use",
            color="Display group",
            color_discrete_map={
                "Kitchen": "#C15A1C",
                "Laundry": "#496B8A",
                "Water heater / air conditioning": "#203B5B",
                "Remaining household use": "#AAB8C8",
            },
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        chart_style(fig, 360)

    daily_groups = D["sub_daily"].copy()
    if not daily_groups.empty:
        if "eligible_95pct" in daily_groups:
            daily_groups = daily_groups[as_bool(daily_groups["eligible_95pct"])].copy()
        daily_groups["date"] = pd.to_datetime(daily_groups["date"], errors="coerce")
        daily_groups = daily_groups.dropna(subset=["date"])
        value_columns = [
            "primary_kitchen_kwh",
            "primary_laundry_kwh",
            "primary_water_heater_air_conditioner_kwh",
            "primary_unmetered_residual_kwh",
        ]
        value_columns = [column for column in value_columns if column in daily_groups.columns]
        if value_columns:
            long = daily_groups.melt(
                id_vars=["date"],
                value_vars=value_columns,
                var_name="group",
                value_name="energy_kwh",
            )
            group_names = {
                "primary_kitchen_kwh": "Kitchen",
                "primary_laundry_kwh": "Laundry",
                "primary_water_heater_air_conditioner_kwh": "Water heater / air conditioning",
                "primary_unmetered_residual_kwh": "Remaining household use",
            }
            long["group"] = long["group"].map(group_names)
            fig = px.area(
                long,
                x="date",
                y="energy_kwh",
                color="group",
                labels={"date": "Date", "energy_kwh": "Daily use (kWh)", "group": "Group"},
                title="Daily electricity use by group",
                color_discrete_map={
                    "Kitchen": "#C15A1C",
                    "Laundry": "#496B8A",
                    "Water heater / air conditioning": "#203B5B",
                    "Remaining household use": "#AAB8C8",
                },
            )
            chart_style(fig, 370)

    st.caption("Remaining household use is the difference between total household use and the three measured groups. It can include other loads and measurement differences.")


# -----------------------------------------------------------------------------
# 5. FORECASTING & COST ESTIMATION — LSTM data and Jordanian tariff.
# -----------------------------------------------------------------------------
elif page == "Forecasting & Cost Estimation":
    hero("Forecasting & Cost Estimation", "View the 30-day forecast and estimate the electricity cost using Jordanian residential rates.")
    if FORECAST.empty or len(FORECAST) != 30:
        st.error("The 30-day LSTM forecast file is missing or does not contain 30 valid daily values.")
    else:
        first_day = FORECAST["date"].min().strftime("%d %b %Y")
        last_day = FORECAST["date"].max().strftime("%d %b %Y")
        cols = st.columns(2)
        with cols[0]:
            kpi("Forecast period", f"{first_day} – {last_day}")
        with cols[1]:
            kpi("Total forecast use", f"{forecast_total:,.2f} kWh")
        fig = px.line(
            FORECAST,
            x="date",
            y="forecast_kwh",
            markers=True,
            labels={"date": "Date", "forecast_kwh": "Forecast use (kWh)"},
            title="Daily electricity forecast",
        )
        fig.update_traces(line_color="#C15A1C", line_width=2.5)
        chart_style(fig, 370)
        display_forecast = FORECAST.rename(columns={"date": "Date", "forecast_kwh": "Forecast use (kWh)"}).copy()
        display_forecast["Date"] = display_forecast["Date"].dt.strftime("%d %b %Y")
        display_forecast["Forecast use (kWh)"] = display_forecast["Forecast use (kWh)"].map(lambda x: f"{x:.2f}")
        with st.expander("View daily forecast values"):
            st.dataframe(display_forecast, width="stretch", hide_index=True)

    st.markdown("### Jordanian residential tariff calculator")
    selected_profile = st.selectbox(
        "Residential tariff",
        options=["supported", "non_supported"],
        format_func=lambda value: "Supported (eligible and registered)" if value == "supported" else "Non-supported",
        key="tariff_profile",
        help="Choose Supported only if the household is eligible and registered for the electricity support scheme.",
    )
    default_kwh = float(round(forecast_total, 6))
    monthly_kwh = st.number_input(
        "Consumption for this 30-day period (kWh)",
        min_value=0.0,
        max_value=100000.0,
        value=default_kwh,
        step=10.0,
        help="The starting value is the total of the LSTM 30-day forecast. You can change it to estimate another usage level.",
    )

    use_saved_bill = bool(bill_file_matches_forecast and abs(monthly_kwh - forecast_total) <= 1e-6)
    if use_saved_bill:
        bill_key = "bill_supported" if selected_profile == "supported" else "bill_non_supported"
        result = BILL_REFERENCE[bill_key]
    else:
        result = calculate_tariff(monthly_kwh, selected_profile)

    cols = st.columns(3)
    with cols[0]:
        kpi("Energy charge", money(safe_float(result.get("energy_charge_jod"))))
    with cols[1]:
        kpi("Fixed support credit", money(safe_float(result.get("fixed_support_credit_jod"))))
    with cols[2]:
        kpi("Estimated energy cost", money(safe_float(result.get("estimated_energy_cost_jod"))))

    breakdown = pd.DataFrame(result.get("breakdown", []))
    if not breakdown.empty:
        breakdown = breakdown.rename(columns={
            "bracket": "Tariff band",
            "kwh": "Use (kWh)",
            "rate_jod_per_kwh": "Rate (JOD/kWh)",
            "charge_jod": "Charge (JOD)",
        })
        for column in ("Use (kWh)", "Rate (JOD/kWh)", "Charge (JOD)"):
            if column in breakdown:
                breakdown[column] = pd.to_numeric(breakdown[column], errors="coerce").map(lambda x: f"{x:,.3f}")
        st.dataframe(breakdown, width="stretch", hide_index=True)
    if selected_profile == "supported":
        st.caption("Supported rates and credits apply only to eligible, registered households.")
    st.caption("Estimate covers energy charges only; taxes, fuel adjustments, meter fees and other bill items are excluded.")

    if not bill_file_matches_forecast:
        st.warning("The saved bill summary does not match the current 30-day LSTM forecast. The calculator is using the tariff engine directly.")


# -----------------------------------------------------------------------------
# 6. RECOMMENDATIONS — AI-phrased from computed results, static fallback.
# -----------------------------------------------------------------------------
elif page == "Recommendations":
    hero("Recommendations", "Simple ways to monitor and manage household electricity use.")

    try:
        forecast_total = pd.read_csv("data/phase3/forcast_30d.csv").iloc[:, 1].sum()
        facts = build_facts("data/phase2", forecast_total=forecast_total)
    except Exception:
        facts = None

    if facts:
        recommendations, used_llm = get_recommendations(facts, STATIC_RECOMMENDATIONS)
    else:
        recommendations, used_llm = STATIC_RECOMMENDATIONS, False

    if used_llm:
        st.caption("Wording generated by an AI from the dashboard's computed results.")

    for title, description in recommendations:
        st.markdown(
            f'<div class="kpi-card" style="margin-bottom:12px;min-height:auto;">'
            f'<div class="kpi-label" style="font-size:.98rem;color:#14243D;">{title}</div>'
            f'<div style="color:#52657D;margin-top:7px;">{description}</div></div>',
            unsafe_allow_html=True,
        )