# QudraGrid

**Intelligent Household Electricity Analytics & 30-Day Forecasting with Illustrative Jordanian Tariff Estimation**  
Group 17 — Samsung Innovation Campus AI Capstone (2026).

This GitHub-oriented **application code repository** contains the original Streamlit dashboard unchanged, its original tariff/recommendation modules, the actual model training and inference code, frozen original one-layer LSTM artifacts, prepared evaluation data, scientific experiment records and supporting analyses. Separate Samsung submission forms and historical report HTML exports are intentionally **not** packaged.

> **Important:** The dashboard displays a **precomputed historical LSTM forecast** for November 26 – December 25, 2010. Although the trained LSTM checkpoint and runnable inference replay are included, the dashboard is **not currently wired to run the model on live user uploads**. The UCI data come from one French household, not Jordanian smart meters. Jordanian tariff estimates are illustrative energy charges rather than complete bills.

## Run the dashboard

Python **3.11 or 3.12** recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The six existing pages are: Overview, Consumption Analytics, Peak Demand & Anomalies, Residual & Sub-metering Analysis, Forecasting & Cost Estimation, and Recommendations. The dashboard runs from `data/phase2/` and `data/phase3/` without retraining models. Optional LLM advice falls back to factual suggestions when no API configuration is supplied.

## Repository structure

```text
QudraGrid/
├── app.py                         Original Streamlit dashboard (unchanged)
├── tariff_engine.py               Jordanian residential tariff calculations
├── llm_recommendations.py         Grounded recommendations and optional LLM
├── data/phase2/                   Dashboard analytics extracts
├── data/phase3/                   Saved LSTM forecast and cost exports
├── forecasting/
│   ├── src/                      Original ML/DL training and inference code
│   ├── models/                   Original model checkpoints, including frozen LSTM
│   ├── data/                     Prepared train/validation & historical replay inputs
│   ├── extended_experiments/     Extended model trial source code
│   ├── config/                   Forecasting protocols and feature definitions
│   ├── logs/                     Original model experiment logs
│   └── outputs/                  Original validation and forecast evidence
├── research/phase2/              EDA notebook and evidence, without HTML reports
├── research/phase3/              Model cards, 95 experiment records, charts, notebook
├── source_data/phase1/           Cleaned dataset (lossless .csv.gz), cleaning notebook
├── source_data/phase2/           Additional Phase 2 source tables
├── scripts/                      Verification, LSTM replay, dataset restore
├── tests/                        Original dashboard/tariff unit and smoke tests
└── docs/                         Technical model and tariff documentation
```

## Model-selection decision

- **Task:** Predict 30 consecutive daily kWh values from the preceding 28 days.
- **Main algorithms compared:** XGBoost, CatBoost (via TabArena), GRU and LSTM; Seasonal Naive is the baseline.
- **Extended validation experiments:** LightGBM and TabM; additional GRU/LSTM depth and seed studies.
- **Selected/frozen:** Original one-layer LSTM, by original-only validation MAE **4.523476 kWh** before the original test was opened.
- **Frozen primary Test MAE:** LSTM **3.648018 kWh**. CatBoost produced the lowest observed Test MAE (**3.442743 kWh**) but was not retrospectively selected on test outcomes.
- The original Test partition has already been used; it must not be reused for new model selection.

## Verification

```bash
python -m unittest discover -s tests -v
python tests/smoke_test_dashboard.py
python scripts/verify_repository.py
python scripts/restore_clean_data.py --verify-only
```

For an independent replay of the actual frozen LSTM's saved 30-day demonstration (optional PyTorch dependency):

```bash
python -m pip install -r research/phase3/requirements_review.txt
python scripts/replay_historical_lstm.py
```

The LSTM replay does not train a model or alter the official forecast file. If you want to regenerate the source cleaned dataset, run `python scripts/restore_clean_data.py`; the archive is checksum-protected. To retrain the historical models from scratch, refer to the separate **full Phase 3 research archive** with its environment-specific documentation; this streamlined code repository is not a bit-for-bit copy of the complete research archive.

## Documentation and ownership

- `docs/` contains the forecasting deployment contract, LSTM model card, tariff assumptions and data licensing guidance.
- `research/phase3/evidence/unified_experiment_register.csv` records 95 traceable experiments, including discontinued and exploratory runs; it does not mean 95 algorithms.
- The historical results are for **one household in France**, and do not establish forecasting accuracy for Jordanian households.
- Do not put `.env`, Streamlit credentials, API keys, user meter data or personal files in the repository.
- **Start as a private GitHub repository.** Obtain team approval and assess third-party data/model licenses before making it public.
- The dashboard's original inline Streamlit HTML/CSS styling remains unchanged by design; this package contains no separate `.html` report files.

## Publish to GitHub

Unzip this folder first. Create a **private, empty** `QudraGrid` repository on GitHub with no auto-generated README, `.gitignore` or license, then run in the extracted `QudraGrid/` directory:

```bash
git init
git branch -M main
git add .
git commit -m "Initial QudraGrid capstone source"
git remote add origin https://github.com/YOUR_USERNAME/QudraGrid.git
git push -u origin main
```

GitHub authentication is required. The ZIP itself is **not** the Git repository; extract it and upload/push its contents. For browser-only upload, GitHub limits individual files; use Git CLI for the full folder and verify the commit afterwards.
