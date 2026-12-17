"""LLM-phrased recommendations for QudraGrid (dashboard page 6).

Python computes every number (build_facts). The LLM only chooses topics and
phrases sentences. Every answer is validated, cached, and falls back to the
static text if anything fails. Backend order: Ollama (local) -> Gemini -> static.
"""

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# Change this whenever you edit SYSTEM or _is_safe, otherwise the cache keeps old answers.
PROMPT_VERSION = "v7"
MIN_NUMERIC = 3  # at least this many recommendations must quote a number from the data
MIN_ITEMS = 4  # accept 4 or 5 valid recommendations; bad items are dropped, not the whole answer

# ---- Local model (Ollama) ----
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

# ---- Gemini fallback (model names change often: run list_models.py) ----
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]

SYSTEM = """You are an energy analyst writing recommendations for a household electricity dashboard.
You receive computed results as JSON. Write exactly 5 recommendations that follow from these results.
Rules:
- Choose the topics yourself, based on what stands out in the data (peak hours, weekday vs weekend, seasons, sub-metering shares, forecast).
- Each item has: "title" (max 8 words), "description" (one sentence, max 30 words), and "based_on" (the exact JSON key your recommendation is based on, e.g. "top_use_hours").
- Each description MUST include at least one number from the JSON, copied exactly.
- Recommendations must be about reviewing, checking, shifting or planning use, drawn from the data. Do not invent appliance tips unrelated to the data.
- Write hours exactly as given (e.g. "20:00").
- NEVER mention savings, money, JOD, or percentage reductions.
- Never write generic filler like "may help reduce use".
- This is a historical French household demonstration; do not describe it as a Jordanian home.
- Meaning of the data: top_use_hours are the hours with the highest average use across ALL days (do not say "weekdays"). avg_weekend_kwh_per_day is the CURRENT weekend average; avg_weekday_kwh_per_day is the weekday average. forecast_30d_kwh is a prediction, not a target.
- Never set numeric targets or goals (no "aim for", "match", "reach"). Use numbers only to describe what the data shows.
- Do not talk about measurement accuracy or verifying meters.
- Every recommendation must tell the user what to look at or plan, in plain language.
- Prefer covering: peak hours, weekend vs weekday, the Water Heater / AC share (the largest measured group), the remaining share, the seasons, and the 30-day forecast.
- Refer to the forecast as "the 30-day forecast on the Forecasting page". Never say "upcoming", "next" or "coming" about the forecast or about seasons.
- "Remaining Household Use" is NOT a measured group: it is the part of total use not covered by the measured groups (Kitchen, Laundry, Water Heater / AC). Describe it that way.
- When comparing weekend and weekday, give BOTH numbers, each with "kWh per day".
- Return JSON only: [{"title": "...", "description": "...", "based_on": "..."}]"""

LOCAL_SYSTEM = (
    SYSTEM
    + """
Return a JSON object exactly like:
{"recommendations": [{"title": "...", "description": "...", "based_on": "..."}]}"""
)


def build_facts(phase2_dir="data/phase2", forecast_total=None):
    d = Path(phase2_dir)
    hourly = pd.read_csv(d / "hourly_consumption_profile.csv")
    top = hourly.nlargest(3, "mean_hourly_energy_kwh")
    wk = pd.read_csv(d / "weekday_vs_weekend_summary.csv")
    key = wk.columns[0]
    weekday = float(wk.loc[wk[key].astype(str) == "False", "mean"].iloc[0])
    weekend = float(wk.loc[wk[key].astype(str) == "True", "mean"].iloc[0])
    season = pd.read_csv(d / "seasonal_daily_consumption_profile.csv").set_index(
        "season"
    )

    facts = {
        "top_use_hours": [f"{int(h):02d}:00" for h in top["hour"]],
        "avg_weekday_kwh_per_day": round(weekday, 2),
        "avg_weekend_kwh_per_day": round(weekend, 2),
        "weekend_vs_weekday_pct_higher": round((weekend / weekday - 1) * 100, 1),
        "winter_avg_kwh_per_day": round(float(season.loc["Winter", "mean"]), 2),
        "summer_avg_kwh_per_day": round(float(season.loc["Summer", "mean"]), 2),
        # TODO: read these from the Phase 2 Task 2.4 output file instead of typing them.
        "sub_metering_share_pct": {
            "Kitchen": 6.16,
            "Laundry": 7.13,
            "Water Heater / AC": 35.52,
            "Remaining Household Use": 51.19,
        },
        "forecast_30d_kwh": round(float(forecast_total), 2) if forecast_total else None,
    }
    return {k: v for k, v in facts.items() if v is not None}


def _numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _allowed_numbers(facts_json):
    """Numbers in the facts, plus their honest roundings (e.g. 35.52 -> 35.5, 36)."""
    allowed = _numbers(facts_json) | {"30"}
    for n in list(allowed):
        try:
            x = float(n)
        except ValueError:
            continue
        allowed.add(f"{x:.1f}")
        allowed.add(str(round(x)))
    return allowed


def _all_keys(facts):
    keys = set()
    for k, v in facts.items():
        keys.add(k)
        if isinstance(v, dict):
            keys.update(v.keys())
    return keys


BANNED = re.compile(
    r"\bsav(e|es|ed|ing|ings)\b|JOD|dinar|cheaper|%\s*(less|lower|reduc|cut)"
    r"|may help reduce use|\baim(ing)?\b|\btarget|\bgoal\b|\baccurate|\bverify\b",
    re.I,
)


def _based_on_ok(based, keys):
    """Lenient: 'a.b', 'a b' or ['a', 'b'] are fine if they name at least one real field."""
    text = " ".join(map(str, based)) if isinstance(based, list) else str(based)
    text = text.lower()
    return any(k.lower() in text for k in keys)


def _item_problem(r, keys, allowed):
    """Returns None if the item is fine, otherwise a short reason."""
    if not isinstance(r, dict) or not {"title", "description", "based_on"} <= set(r):
        return "an item is missing title, description or based_on"
    if not _based_on_ok(r["based_on"], keys):
        return f"based_on '{r['based_on']}' does not name any field of the JSON"
    title, desc = str(r["title"]), str(r["description"])
    if BANNED.search(f"{title} {desc}"):
        return f"forbidden wording in '{title}' (savings, targets, verify, accuracy or filler)"
    bad = sorted(_numbers(desc) - allowed)
    if bad:
        return f"numbers {bad} in '{title}' are not in the JSON"
    return None


def _validate(recs, facts_json):
    """Returns (valid [(title, description)], problems). Bad items are dropped."""
    facts = json.loads(facts_json)
    keys, allowed = _all_keys(facts), _allowed_numbers(facts_json)
    if not isinstance(recs, list):
        return [], ["the answer is not a list of recommendations"]
    good, problems, titles = [], [], set()
    for r in recs:
        p = _item_problem(r, keys, allowed)
        if p is None:
            t = str(r["title"]).strip().lower()
            if t in titles:
                p = f"duplicate title '{r['title']}'"
            else:
                titles.add(t)
                good.append((str(r["title"]).strip(), str(r["description"]).strip()))
        if p:
            problems.append(p)
    good = good[:5]
    with_numbers = sum(1 for _, d in good if _numbers(d))
    if good and with_numbers < MIN_NUMERIC:
        problems.append(
            f"only {with_numbers} descriptions quote a number from the JSON; "
            f"at least {MIN_NUMERIC} must"
        )
        return [], problems
    return good, problems


def _call_ollama(facts_json):
    import requests

    messages = [
        {"role": "system", "content": LOCAL_SYSTEM},
        {"role": "user", "content": facts_json},
    ]
    problems = []
    for _ in range(3):
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.2},
                    "messages": messages,
                },
                timeout=180,
            )
            r.raise_for_status()
            text = r.json()["message"]["content"]
            data = json.loads(text)
        except Exception as e:
            problems.append(str(e)[:120])
            continue
        recs = data.get("recommendations") if isinstance(data, dict) else data
        good, bad = _validate(recs, facts_json)
        if len(good) >= MIN_ITEMS:
            return good
        reason = "; ".join(bad) or "fewer than 5 recommendations were returned"
        problems.append(reason)
        # tell the model what was wrong and let it try again
        messages += [
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": (
                    f"Rejected: {reason}. Rewrite all 5 recommendations fixing this. "
                    "Use ONLY numbers that appear in the JSON, exactly as given, and a based_on "
                    "that is a field name of the JSON. Return the same JSON format."
                ),
            },
        ]
    raise ValueError("Ollama: " + " || ".join(problems))


def _api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


def _call_gemini(facts_json):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_api_key())
    problems = []
    for model in MODELS:
        for _ in range(2):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=facts_json,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM,
                        response_mime_type="application/json",
                        max_output_tokens=2000,
                        temperature=0.3,
                    ),
                )
            except Exception as e:
                problems.append(f"{model}: {str(e)[:120]}")
                time.sleep(2)
                continue
            text = (resp.text or "").replace("```json", "").replace("```", "").strip()
            try:
                recs = json.loads(text)
            except json.JSONDecodeError:
                problems.append(f"{model}: not valid JSON -> {text[:150]}")
                continue
            good, bad = _validate(recs, facts_json)
            if len(good) >= MIN_ITEMS:
                return good
            problems.append(
                f"{model}: " + ("; ".join(bad) or "too few recommendations")
            )
    raise ValueError("Gemini: " + " || ".join(problems))


def _call_llm(facts_json):
    # Use Gemini on Streamlit Cloud when an API key is available.
    if _api_key():
        return _call_gemini(facts_json)

    # Only use Ollama when explicitly enabled locally.
    if os.environ.get("USE_LOCAL_OLLAMA") == "1":
        return _call_ollama(facts_json)

    raise ValueError("No AI provider configured")


@st.cache_data(ttl=3600, show_spinner="Preparing recommendations...")
def _cached(facts_json, version):
    return _call_llm(facts_json)


def get_recommendations(facts, fallback):
    """Returns (list of (title, description), used_llm)."""
    try:
        return _cached(json.dumps(facts, sort_keys=True), PROMPT_VERSION), True
    except Exception as e:
        st.info(
            "AI recommendations are temporarily unavailable. "
            "Showing default suggestions."
        )
        return fallback, False
