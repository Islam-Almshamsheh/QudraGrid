# Clean code release — changes and limitations

- The files `app.py`, `tariff_engine.py`, `llm_recommendations.py`, `list_models.py`, `tariff_config.json`, `requirements.txt`, all `data/phase2/` and `data/phase3/` extracts, and original unit tests were copied **byte-for-byte** from the user-uploaded `QudraGrid_Final_Project.zip`.
- The original frozen 1-layer LSTM checkpoint, training-fitted scaler and configuration are copied unchanged from the verified Phase 3 research handoff. The relevant original model source is retained under `forecasting/src/`.
- `scripts/replay_historical_lstm.py` was adjusted only to look for the model under `forecasting/`; the dashboard was not edited.
- Excluded from this GitHub code release: Samsung Word/PowerPoint deliverable forms, `.html` report exports, duplicate ZIP archives, Python caches and copied development checkpoints not needed to run the app.
- The comprehensive separate Phase 3 research ZIP remains the archival source for full original checksum-verification/reproduction; this repository retains its primary source/model/log/validation evidence but is intentionally streamlined.
- No live meter integration, real user upload forecasting or confirmed production deployment is claimed. The dashboard displays a historical frozen-model forecast.
