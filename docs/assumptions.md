# Assumptions

| ID | Item | Treatment |
| --- | --- | --- |
| A-C1 | Mid-band electrical efficiency used in the first-order M0 carbon adjustment | **ASSUMED** midpoints of the step-2 efficiency ranges: lignite 0.37, hard coal 0.40, CCGT 0.53, gas peaker 0.36, oil 0.33 |
| A-C2 | IPCC 2006 Table 2.2 default CO₂ factors | Same values as step 2 (not re-derived) |
| A-C3 | Must-run and surplus hours in the carbon adjustment | No carbon add-on: those M0 bids are not set by the carbon leg of SRMC |
| A-C4 | October 2026 EUA | **Proxy**: Q3 2026 official VWAP 82.52 €/t is carried; no official October monthly report was found on 2026-11-12 |
| A-C5 | 2025 EUA in the quarterly series | Calendar-year 2025 German auction VWAP 73.86 €/t (flat), as in the lab reference table |
| A-C6 | HGB hyperparameters | `max_depth=3`, `max_iter=200`, `learning_rate=0.06`, `l2_regularization=0.1`, `random_state=0` (ASSUMED) |
| A-C7 | Train / test split | Same as step 2: calendar 2025 vs 2026-01 → 2026-10, Europe/Berlin |
| A-C8 | H2 window | June–October 2026, matching the step-2 underpricing months |

Pink Sheet conversions to €/MWh_th are inherited from step 2 and are not re-estimated here.
