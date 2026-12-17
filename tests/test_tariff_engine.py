import math
import unittest

from tariff_engine import calculate_tariff


class TestJordanianTariffEngine(unittest.TestCase):
    def test_supported_progressive_brackets(self):
        self.assertAlmostEqual(calculate_tariff(300, "supported")["energy_charge_jod"], 15.0)
        self.assertAlmostEqual(calculate_tariff(301, "supported")["energy_charge_jod"], 15.1)
        self.assertAlmostEqual(calculate_tariff(600, "supported")["energy_charge_jod"], 45.0)
        self.assertAlmostEqual(calculate_tariff(601, "supported")["energy_charge_jod"], 45.2)

    def test_non_supported_progressive_brackets(self):
        self.assertAlmostEqual(calculate_tariff(1000, "non_supported")["energy_charge_jod"], 120.0)
        self.assertAlmostEqual(calculate_tariff(1001, "non_supported")["energy_charge_jod"], 120.15)

    def test_supported_fixed_credits(self):
        expected = {50: 0.0, 51: 2.5, 200: 2.5, 201: 2.0, 600: 2.0, 601: 0.0}
        for kwh, credit in expected.items():
            with self.subTest(kwh=kwh):
                self.assertEqual(calculate_tariff(kwh, "supported")["fixed_support_credit_jod"], credit)

    def test_non_supported_has_no_credit(self):
        self.assertEqual(calculate_tariff(500, "non_supported")["fixed_support_credit_jod"], 0.0)

    def test_invalid_inputs(self):
        for value in (-1, float("nan"), float("inf"), True, "not-a-number"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_tariff(value, "supported")
        with self.assertRaises(ValueError):
            calculate_tariff(100, "unknown")

    def test_zero_consumption(self):
        self.assertEqual(calculate_tariff(0, "supported")["estimated_energy_cost_jod"], 0.0)


if __name__ == "__main__":
    unittest.main()
