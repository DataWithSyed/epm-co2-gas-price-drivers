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

## v0.2.0 additions

| ID | Item | Treatment |
| --- | --- | --- |
| A-C9 | Information set for the as-of auction EUA | Latest German auction with `auction_date <= delivery date − 1 day`. **ASSUMED** from the schedule: EEX auctions clear ~11:00 CET, SDAC gate 12:00 CET D−1 |
| A-C10 | Mid-December → early January | No auctions; the last December price is carried (never back-filled) |
| A-C11 | DEHSt monthly average | Used only as an **ex-post** reference model, because it includes auctions after the delivery day |
| A-C12 | HAC bandwidth | Newey-West Bartlett lag 7 (one week of daily data) for coefficient SEs and DM tests (ASSUMED) |
