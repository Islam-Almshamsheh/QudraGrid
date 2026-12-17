import json
import unittest
from pathlib import Path

import pandas as pd

from tariff_engine import calculate_tariff

ROOT = Path(__file__).resolve().parents[1]


class TestLSTMForecastFiles(unittest.TestCase):
    def test_thirty_day_lstm_forecast_and_bill_match(self):
        forecast = pd.read_csv(ROOT / "data/phase3/forcast_30d.csv", parse_dates=["date"])
        bill = json.loads((ROOT / "data/phase3/bill_forcast.json").read_text(encoding="utf-8"))
        selected = pd.read_csv(ROOT / "data/phase3/dashboard_selected_forecast.csv", parse_dates=["target_date"])

        self.assertEqual(len(forecast), 30)
        self.assertEqual(forecast["date"].nunique(), 30)
        self.assertTrue(forecast["date"].is_monotonic_increasing)
        self.assertEqual(str(forecast["date"].min().date()), "2010-11-26")
        self.assertEqual(str(forecast["date"].max().date()), "2010-12-25")
        self.assertEqual(len(selected), 30)
        self.assertAlmostEqual(forecast["forecast_kwh"].sum(), selected["predicted_kwh"].sum(), places=8)
        self.assertEqual(bill["source_model"], "LSTM")
        self.assertAlmostEqual(forecast["forecast_kwh"].sum(), bill["total_kwh"], places=8)

        for profile, key in (("supported", "bill_supported"), ("non_supported", "bill_non_supported")):
            calculated = calculate_tariff(float(forecast["forecast_kwh"].sum()), profile)
            self.assertAlmostEqual(calculated["estimated_energy_cost_jod"], bill[key]["estimated_energy_cost_jod"], places=6)


if __name__ == "__main__":
    unittest.main()
