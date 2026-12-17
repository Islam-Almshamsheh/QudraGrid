"""Lightweight page-logic smoke test; stubs Streamlit UI methods, not a browser run."""
from __future__ import annotations

import contextlib
import runpy
import sys
import types


class FakeStreamlit(types.ModuleType):
    def __init__(self, selected_page: str):
        super().__init__("streamlit")
        self._selected_page = selected_page
        self.session_state = {}
        self.sidebar = contextlib.nullcontext()

    def cache_data(self, **kwargs):
        return lambda fn: fn

    def set_page_config(self, **kwargs):
        pass

    def markdown(self, *args, **kwargs):
        pass

    def caption(self, *args, **kwargs):
        pass

    def divider(self):
        pass

    def radio(self, *args, **kwargs):
        return self._selected_page

    def columns(self, spec):
        count = spec if isinstance(spec, int) else len(spec)
        return [contextlib.nullcontext() for _ in range(count)]

    def date_input(self, label, value=None, **kwargs):
        return value

    def selectbox(self, label, options, **kwargs):
        key = kwargs.get("key")
        value = options[0]
        if key:
            self.session_state[key] = value
        return value

    def number_input(self, label, value=0.0, **kwargs):
        return value

    def plotly_chart(self, *args, **kwargs):
        pass

    def dataframe(self, *args, **kwargs):
        pass

    def expander(self, *args, **kwargs):
        return contextlib.nullcontext()

    def error(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def write(self, *args, **kwargs):
        pass


sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

PAGES = [
    "Overview",
    "Consumption Analytics",
    "Peak Demand & Anomalies",
    "Residual & Sub-metering Analysis",
    "Forecasting & Cost Estimation",
    "Recommendations",
]

for page in PAGES:
    sys.modules["streamlit"] = FakeStreamlit(page)
    runpy.run_path("app.py", run_name="__main__")
    print(f"PASS page logic: {page}")
