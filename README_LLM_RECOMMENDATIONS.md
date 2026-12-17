# QudraGrid: LLM-Generated Recommendations (Dashboard Page 6)

This document records how the Recommendations page moved from a static list to recommendations phrased by an LLM from the dashboard's computed results, including the experiments that failed on the way. A visual summary is in `docs/LLM_Recommendations_Report.html`.

> The existing `README.md` describes the dashboard itself. This file covers only the LLM work. Merge it into `README.md` if you prefer a single file.

## 1. What changed

| Before | After |
|---|---|
| Five fixed sentences in `app.py` | Five recommendations written by an LLM from real numbers in the Phase 2 and Phase 3 outputs |
| Same text for every dataset | Text changes with the data (peak hours, weekend gap, seasons, sub-metering, forecast) |

**Rule:** Python computes every number. The LLM only chooses topics and phrases sentences. It never calculates, and it must not invent savings figures.

## 2. How it works

```
Phase 2 / Phase 3 files -> build_facts() -> small JSON of facts
  -> LLM (Ollama first, Gemini second) -> JSON recommendations
  -> validator -> cache (1 hour) -> Streamlit page
  -> if anything fails: the original static text (fallback)
```

**Data sent to the model** (numbers only, no raw rows):

| Fact | Source file |
|---|---|
| `top_use_hours` (20:00, 21:00, 19:00) | `data/phase2/hourly_consumption_profile.csv` |
| `avg_weekday_kwh_per_day` 24.85, `avg_weekend_kwh_per_day` 29.64, `weekend_vs_weekday_pct_higher` 19.3 | `weekday_vs_weekend_summary.csv` |
| `winter_avg_kwh_per_day` 33.98, `summer_avg_kwh_per_day` 17.43 | `seasonal_daily_consumption_profile.csv` |
| `sub_metering_share_pct` (Kitchen 6.16, Laundry 7.13, Water Heater / AC 35.52, Remaining 51.19) | Phase 2 Task 2.4 (currently typed in `build_facts`, see limitations) |
| `forecast_30d_kwh` 1019.87 | sum of `data/phase3/forcast_30d.csv` |

**Validator rules** (`_validate`): each recommendation is checked on its own. It needs `title`, `description` and `based_on`; `based_on` must name at least one field of the facts (`a.b`, `a b` or a list are accepted); every number in a description must exist in the facts (honest rounding such as 35.52 -> 35.5 is allowed); banned wording (savings, JOD, targets such as "aim for", "verify accurate", the filler "may help reduce use"); titles must be unique. A bad item is dropped. The answer is accepted when at least 4 valid items remain and at least 3 of them quote a number from the data. Otherwise the model is told the exact reason and asked again (up to 3 times), then the next backend runs, then the static text is shown.

**Cache:** `st.cache_data` for 1 hour, keyed by the facts and `PROMPT_VERSION`. Change `PROMPT_VERSION` in `llm_recommendations.py` whenever you edit the prompt or validator, otherwise Streamlit keeps serving the old answer.

## 3. Files

| File | Role |
|---|---|
| `llm_recommendations.py` (new; reference copy delivered with this README) | facts, prompt, validator, Ollama and Gemini calls, cache, fallback |
| `app.py` (edited) | page 6 calls `build_facts` and `get_recommendations`; the old list is kept as `STATIC_RECOMMENDATIONS` |
| `.streamlit/secrets.toml` (new, never commit) | Gemini key |
| `requirements.txt` (edited) | add `requests` and `google-genai` |
| `list_models.py`, `test_llm.py` (optional helpers) | list available Gemini models, print a raw model reply |

## 4. Run from scratch (new Windows computer)

This section assumes nothing is installed. Commands are for Windows PowerShell. A tested reference copy of the main file is provided as `llm_recommendations.py` next to this README.

**Requirements:** Windows 10/11, about 5 GB free disk (the local model is about 2 GB), 8 GB RAM recommended, internet for the downloads (once).

### Step 0. Install the tools
1. **Python 3.12** from `python.org`. On the first installer screen, tick **Add python.exe to PATH**.
2. **VS Code** from `code.visualstudio.com` (optional, but this guide uses its terminal).
3. **Ollama** from `ollama.com/download`.

Close and reopen VS Code after installing so the new commands are found.

### Step 1. Open the project
1. Unzip `QudraGrid_Final_Project` and open the folder that contains `app.py` in VS Code (File > Open Folder).
2. Open a terminal: Terminal > New Terminal. All commands below run here.
3. Check:
```powershell
python --version
dir app.py
```
You should see a Python 3.x version and `app.py` listed.

### Step 2. Create a virtual environment (recommended)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process Bypass` once and repeat. The prompt now starts with `(.venv)`. If you skip this step, packages install globally, which also works.

### Step 3. Install the Python packages
```powershell
python -m pip install -r requirements.txt
python -m pip install requests google-genai
```
Add `requests` and `google-genai` as new lines in `requirements.txt` so the next person gets them automatically.

### Step 4. Add the LLM module
Copy `llm_recommendations.py` into the project folder, next to `app.py`.

### Step 5. Edit `app.py` (three changes)

**a) Imports at the top** (add `pandas` if it is not imported yet):
```python
import pandas as pd
from llm_recommendations import build_facts, get_recommendations
```

**b) Keep the old list as the fallback**, near the top after the imports. Copy your five existing tuples exactly:
```python
STATIC_RECOMMENDATIONS = [
    ("Spread out high-use activities", "Avoid running several high-consumption appliances at the same time when practical."),
    ("Review evening electricity use", "Check which activities contribute to higher use during the evening and adjust schedules where convenient."),
    ("Keep an eye on unusual days", "When a day looks different from your normal pattern, review the appliances and activities used that day."),
    ("Check the remaining household use", "Review devices that are not covered by the three measured groups, especially equipment that operates for long periods."),
    ("Plan around expected consumption", "Use the 30-day forecast as a guide when planning household electricity use."),
]
```

**c) Replace the whole page 6 block** (`elif page == "Recommendations":`) with:
```python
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
```
Save every file (Ctrl+S). A white dot on the editor tab means it is not saved.

### Step 6. Set up the local model
```powershell
ollama pull llama3.2
ollama run llama3.2
```
Type `hi`, wait for a reply, then type `/bye`. Ollama keeps running in the background; if it does not, start it with `ollama serve` in a second terminal. For a stronger computer use `ollama pull qwen2.5:7b` and set `OLLAMA_MODEL = "qwen2.5:7b"` in `llm_recommendations.py`.

### Step 7. Gemini fallback (optional)
1. Create a free key at `aistudio.google.com/apikey`. Keys starting with `AQ.` are the current valid format.
2. Create the folder `.streamlit` (with the dot) next to `app.py`, and inside it the file `secrets.toml`:
```toml
GEMINI_API_KEY = "your-key-here"
```
3. Add `.streamlit/secrets.toml` to `.gitignore`.
4. Model names change often. Create `list_models.py`:
```python
import streamlit as st
from google import genai

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []):
        print(m.name)
```
Run `python list_models.py` and put flash models (name without the `models/` prefix) into `MODELS` in `llm_recommendations.py`. Skip this whole step if you only want the local model.

### Step 8. Check the data files exist
```powershell
dir data\phase2
dir data\phase3
```
Needed: `hourly_consumption_profile.csv`, `weekday_vs_weekend_summary.csv`, `seasonal_daily_consumption_profile.csv` in `data\phase2`, and `forcast_30d.csv` in `data\phase3` (the spelling without the second "e" is intentional and used across the project).

### Step 9. Test before opening the dashboard
Facts (no LLM involved):
```powershell
python -c "from llm_recommendations import build_facts; print(build_facts(forecast_total=1019.87))"
```
You should see the peak hours `['20:00', '21:00', '19:00']`, the weekday and weekend averages and the sub-metering shares. A Streamlit "No runtime found" warning is harmless here.

LLM (bypasses the cache):
```powershell
python -c "import json; from llm_recommendations import build_facts, _call_llm; f=build_facts(forecast_total=1019.87); [print(t,'|',d) for t,d in _call_llm(json.dumps(f, sort_keys=True))]"
```
Expected: five `title | description` lines, each containing numbers from the facts. The first call can take a minute while the model loads into memory.

Existing project tests (confirms nothing else broke):
```powershell
python -m unittest discover -s tests -v
```

### Step 10. Run the dashboard
```powershell
python -m streamlit run app.py
```
Open the address printed in the terminal (usually `http://localhost:8501`; another port is used if 8501 is busy). Go to **Recommendations**.

- **"Wording generated by an AI..." caption + numbers in the text:** the LLM path works.
- **Yellow warning with a reason:** the static fallback is shown; read the reason and use the troubleshooting table.

### Step 11. Before a presentation
1. Start Ollama (or confirm it runs) and open the Recommendations page once so the answer is cached for one hour.
2. After any change to the prompt or validator, change `PROMPT_VERSION`, stop Streamlit with `Ctrl+C` and start it again.
3. Read the five recommendations yourself; the validator checks numbers, not meaning.

### Quick command summary
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install requests google-genai
ollama pull llama3.2
python -m streamlit run app.py
```

## 5. Experiment log

| # | What we tried | What happened | Outcome |
|---|---|---|---|
| 1 | Static list in `app.py` | Works, but generic | Goal: data-driven text |
| 2 | Online API design, first with a paid provider | Team needed a free option | Switched to Gemini free tier |
| 3 | Gemini model `gemini-flash-latest` | `404 NOT_FOUND` | Model names change; listed real names |
| 4 | `from google import genai` | Editor warning, package missing | `pip install google-genai` |
| 5 | Key in `secrets.toml` in project root | Streamlit did not read it | Moved to `.streamlit/secrets.toml` |
| 6 | Key pasted inside an `input()` prompt | `API key not valid` | Our mistake: a command string was sent as the key. `AQ.` keys are valid |
| 7 | `list_models.py` | Worked, returned model list | Chose `gemini-3.8-flash` |
| 8 | `gemini-3.8-flash` | `503 UNAVAILABLE` (high demand) | Added retries and a model list |
| 9 | `gemini-2.5-flash-lite` | `404`, not available to new users | Replaced with `gemini-3.5-flash-lite` |
| 10 | Decision | Online free tier was unreliable for a live demo | Installed Ollama (`llama3.2`) as primary, Gemini as fallback |
| 11 | First generated output | Same filler in every card and invented tips (thermostat, cold-water washing) | Stricter prompt |
| 12 | Edited prompt, page unchanged | Stale cache (1 hour) | Added `PROMPT_VERSION` to the cache key |
| 13 | Let the model choose topics | Works, but needs checking | Added `based_on` field and validator |
| 14 | Output review | "aiming for 29.64" (the weekend value itself), "verify accuracy", "on weekdays" | Banned target and verification wording; clarified data meaning in the prompt |
| 15 | Local model answered, but the whole answer was rejected 3 times | One bad item (or a rounded number) failed all five; the rejection reason was hidden; Gemini had no key | Validate item by item, allow honest rounding, accept 4 valid items, send the rejection reason back to the model, show reasons in the warning |
| 16 | Gemini fallback without a key | `No API key was provided` | Fallback is now skipped when no key is set, with a clear message |
| 17 | Rejections now visible: `based_on` written as `sub_metering_share_pct.Water Heater / AC` or two fields in one string; forecast item without a number | The validator was too literal, not the model | Lenient `based_on` matching; numbers are required in at least 3 items instead of every item (invented numbers are still always rejected) |

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| Page shows the old static text, yellow warning | Read the reason in the warning; see rows below |
| `ollama is not recognized` | Close and reopen the terminal or VS Code |
| Warning mentions `Ollama:` connection error | Start Ollama (`ollama serve`) |
| Warning lists reasons (for example `numbers [...] are not in the JSON`) | The model used a number or phrase not allowed; it retries with feedback. If it keeps happening, use a larger local model such as `qwen2.5:7b` |
| `Gemini skipped (no API key set)` | Normal when only the local model is used |
| Gemini `404` | Wrong or retired model name; run `list_models.py` |
| Gemini `503` or `429` | High demand or quota; wait or switch model |
| Change not visible | Bump `PROMPT_VERSION`, restart Streamlit |
| `No such file` for CSV | Run Streamlit from the project folder |

## 7. Limitations and next steps

- Sub-metering shares are typed into `build_facts`; read them from the Task 2.4 output file instead.
- Task 2.3 results (peak periods, unusual days) are not yet in the facts, so no recommendation covers them.
- The validator proves numbers exist in the facts, not that they are used sensibly. Read the output before presenting.
- The data is a historical French household (Dec 2006 to Nov 2010) and the forecast is 26 Nov to 25 Dec 2010. Weekend means Saturday and Sunday here, not Friday and Saturday.
- A small local model is less fluent than a hosted one; the validator and fallback exist for that reason.

## 8. Security

- Never paste an API key into a command, a chat or a screenshot; keep it only in `.streamlit/secrets.toml`.
- A key that was shown anywhere should be deleted at `aistudio.google.com/apikey` and replaced.
- Do not commit `.streamlit/secrets.toml`.
