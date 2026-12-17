"""Jordanian residential electricity tariff calculator (energy charges only)."""
from __future__ import annotations

import math
from typing import Any

TARIFFS: dict[str, list[dict[str, Any]]] = {
    "supported": [
        {"label": "1–300 kWh", "limit": 300.0, "rate_jod": 0.050},
        {"label": "301–600 kWh", "limit": 600.0, "rate_jod": 0.100},
        {"label": "Above 600 kWh", "limit": None, "rate_jod": 0.200},
    ],
    "non_supported": [
        {"label": "1–1,000 kWh", "limit": 1000.0, "rate_jod": 0.120},
        {"label": "Above 1,000 kWh", "limit": None, "rate_jod": 0.150},
    ],
}


def calculate_tariff(monthly_kwh: float, profile: str = "supported") -> dict[str, Any]:
    """Return a progressive residential energy-charge estimate in JOD.

    Supported fixed credits are applied only in the consumption bands stated in
    the included EMRC 2025 tariff reference. This is not a complete bill.
    """
    if isinstance(monthly_kwh, bool):
        raise ValueError("monthly_kwh must be a finite non-negative number")
    try:
        kwh = float(monthly_kwh)
    except (TypeError, ValueError) as exc:
        raise ValueError("monthly_kwh must be a finite non-negative number") from exc
    if not math.isfinite(kwh) or kwh < 0:
        raise ValueError("monthly_kwh must be a finite non-negative number")
    if profile not in TARIFFS:
        raise ValueError("profile must be 'supported' or 'non_supported'")

    remaining = kwh
    previous_limit = 0.0
    breakdown: list[dict[str, Any]] = []
    energy_charge = 0.0
    for bracket in TARIFFS[profile]:
        limit = bracket["limit"]
        capacity = remaining if limit is None else max(0.0, limit - previous_limit)
        used = min(remaining, capacity)
        charge = used * float(bracket["rate_jod"])
        breakdown.append({
            "bracket": bracket["label"],
            "kwh": round(used, 8),
            "rate_jod_per_kwh": float(bracket["rate_jod"]),
            "charge_jod": round(charge, 8),
        })
        energy_charge += charge
        remaining -= used
        if limit is not None:
            previous_limit = float(limit)
        if remaining <= 1e-10:
            break
    if remaining > 1e-7:
        raise RuntimeError("Tariff brackets did not cover the entered consumption")

    fixed_credit = 0.0
    credit_note = "No fixed monthly support credit applies at this consumption level."
    if profile == "supported":
        if 51 <= kwh <= 200:
            fixed_credit = 2.50
            credit_note = "A JOD 2.50 fixed support credit applies to eligible registered households in this usage band."
        elif 201 <= kwh <= 600:
            fixed_credit = 2.00
            credit_note = "A JOD 2.00 fixed support credit applies to eligible registered households in this usage band."

    return {
        "monthly_kwh": round(kwh, 8),
        "profile": profile,
        "energy_charge_jod": round(energy_charge, 6),
        "fixed_support_credit_jod": round(fixed_credit, 6),
        "estimated_energy_cost_jod": round(max(0.0, energy_charge - fixed_credit), 6),
        "breakdown": breakdown,
        "credit_note": credit_note,
        "tariff_effective_date": "2025-01-01",
        "scope_note": "Energy charges only; excludes taxes, fuel-price adjustments, meter fees, arrears and other bill items.",
    }
