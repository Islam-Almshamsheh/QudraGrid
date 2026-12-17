"""Read-only structural audit for the clean QudraGrid repository."""
import csv
from pathlib import Path
import hashlib
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
required=['app.py','llm_recommendations.py','tariff_engine.py','requirements.txt',
          'data/phase2/consumption_summary_kpis.csv','data/phase3/dashboard_selected_forecast.csv',
          'forecasting/models/lstm/weights.pt','forecasting/models/lstm/scaler.json',
          'forecasting/models/lstm/configuration.json','forecasting/src/recurrent_models.py',
          'forecasting/data/shared_inference.npz','research/phase3/evidence/unified_experiment_register.csv',
          'source_data/phase1/clean_dataset_v1.csv.gz']
errors=[]
for name in required:
    if not (ROOT/name).is_file(): errors.append('Missing '+name)
files=[p for p in ROOT.rglob('*') if p.is_file()]
for p in files:
    if p.suffix.lower() in {'.html','.htm','.docx','.pptx','.xlsx','.zip'}:
        errors.append('Unexpected non-code archive or document '+str(p.relative_to(ROOT)))
    if p.stat().st_size>100_000_000:errors.append('GitHub 100 MB file limit '+str(p.relative_to(ROOT)))
    if p.name in {'.env','secrets.toml'}:errors.append('Unwanted private file '+str(p.relative_to(ROOT)))
ledger=ROOT/'research/phase3/evidence/unified_experiment_register.csv'
if ledger.exists():
    with ledger.open(encoding='utf-8',newline='') as fh:n=sum(1 for _ in csv.DictReader(fh))
    if n!=95:errors.append('Experiment ledger has '+str(n)+' records, expected 95')
else:n=0
pats=[re.compile(r'AIza[0-9A-Za-z_\-]{32,}'),re.compile(r'gh[pousr]_[A-Za-z0-9_]{20,}'),re.compile(r'github_pat_[A-Za-z0-9_]{20,}'),re.compile(r'\bAKIA[0-9A-Z]{16}\b'),re.compile(r'sk-[A-Za-z0-9_]{28,}')]
for p in files:
    if p.suffix.lower() in {'.py','.json','.md','.toml','.yml','.yaml','.txt'} and p.stat().st_size<8_000_000:
        if any(pat.search(p.read_text(encoding='utf-8',errors='ignore')) for pat in pats):
            errors.append('Potential embedded token: '+str(p.relative_to(ROOT)))
print('Repository audit:', 'PASS' if not errors else 'FAIL', '| files:',len(files),'| experiment records:',n)
for x in errors:print(' -',x)
if errors:sys.exit(1)
