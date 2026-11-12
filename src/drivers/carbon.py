"""First-order carbon-cost adjustment to the step-2 M0 stack price.

M0 was built with the step-2 EUA proxy (73.86 €/t in 2025, H1-2026 VWAP
76.02 €/t in every 2026 month). Replacing that proxy with official quarterly
DEHSt auction VWAPs changes the carbon leg of SRMC by (EF/η)·ΔEUA.

Mid-band efficiencies are ASSUMED midpoints of the step-2 efficiency ranges.
Emission factors are the same IPCC 2006 Table 2.2 defaults used in step 2.
This is a local linear correction, not a re-cleared stack.
"""
from __future__ import annotations

import numpy as np

# IPCC 2006 Guidelines Vol. 2 Ch. 2 Table 2.2 default CO2 factors
# kg/TJ → t/MWh_th
EF_T_PER_MWH_TH = {
    "lignite": 101_000 * 3.6e-6,
    "hard_coal": 94_600 * 3.6e-6,
    "gas": 56_100 * 3.6e-6,
    "oil": 74_100 * 3.6e-6,
}

# ASSUMED midpoints of step-2 efficiency ranges
MID_ETA = {
    "lignite": 0.37,
    "hard_coal": 0.40,
    "gas_ccgt": 0.53,
    "gas_peaker": 0.36,
    "oil": 0.33,
}

FUEL_OF = {
    "lignite": "lignite",
    "hard_coal": "hard_coal",
    "gas_ccgt": "gas",
    "gas_peaker": "gas",
    "oil": "oil",
}


def carbon_intensity_t_per_mwh_e(marginal: str) -> float:
    """tCO2 / MWh_e for the mid-band of a step-2 technology. 0 for surplus/must-run."""
    if not isinstance(marginal, str):
        return 0.0
    # Must-run and surplus bids are not set by the carbon leg of SRMC in M0.
    if marginal == "surplus" or marginal.endswith("_mustrun"):
        return 0.0
    if marginal not in MID_ETA:
        return 0.0
    return EF_T_PER_MWH_TH[FUEL_OF[marginal]] / MID_ETA[marginal]


def m0_carbon_adjusted(m0, marginal, eua_used, eua_new):
    """M0 plus first-order carbon correction, €/MWh."""
    intensity = np_intensity(marginal)
    return np.asarray(m0, dtype=float) + intensity * (
        np.asarray(eua_new, dtype=float) - np.asarray(eua_used, dtype=float)
    )


def np_intensity(marginal):
    return np.array([carbon_intensity_t_per_mwh_e(m) for m in marginal], dtype=float)
