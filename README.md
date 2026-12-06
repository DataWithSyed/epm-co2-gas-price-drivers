# epm-co2-gas-price-drivers

**Step 3** of the [European Power Market Lab](https://github.com/DataWithSyed/eu-power-market-lab): regression and ML **attribution of the DE-LU day-ahead price** to gas, coal, carbon and residual load, reusing the step-2 panel and the uncalibrated **M0 stack price** as a structural feature, and asking why that stack underpriced H2-2026.

![Daily-mean DE-LU day-ahead price versus the stack and statistical drivers](figures/01_daily_price_drivers.png)

## v0.2.0 update: every official EUA auction (2026-12-06)

v0.1's 2025 carbon input was a flat annual VWAP, so it could not identify any carbon effect in the training year. v0.2.0 parses **all 96 German EUA auctions** (2024-10-04 → 2026-10-30) from the official DEHSt reports, checks every row (revenue = volume × price; 25 monthly averages reconcile within 0.005 €/t; recomputed 2025 VWAP 73.860 vs official 73.86) and builds an **ex-ante as-of series** (last auction on or before D−1). Full write-up: [`docs/auction_eua.md`](docs/auction_eua.md).

| | v0.1 (annual / quarterly EUA) | v0.2 (as-of auction EUA) |
|---|---:|---:|
| 2025 EUA range used | 73.86 flat | 61.01 – 83.65 €/t |
| 2025 EUA share of daily R² (Shapley-Owen) | 0.000 | **0.045** |
| 2025-trained EUA coefficient (€/MWh per €/t) | not identified | **0.44** (95 % HAC CI 0.12–0.75; CCGT 0.38 … coal 0.85 t/MWh) |
| Daily OLS drivers, test MAE 2026-01..10 | 17.60 | **16.75** (DM p = 0.002) |
| Hourly OLS drivers, test MAE | 23.94 | 23.85 (not significant, p = 0.35) |
| M0 + carbon update, test MAE | 25.98 | 25.93 (vs v0.1 p = 0.79) |
| Share of Jun–Oct 2026 M0 bias closed | 7.3 % | **8.4 %** |
| October 2026 EUA | 82.52 (Q3 carry) | 86.47 (official October report) |

Carbon is now identified and helps daily accuracy, but a first-order carbon update still closes under a tenth of the H2-2026 underpricing, so the v0.1 conclusion below stands. The v0.1 tables are reproduced unchanged by `run_attribution.py`.

![Per-auction EUA versus the v0.1 inputs, and monthly M0 bias with each carbon update](figures/04_auction_eua.png)

## Problem

How much of the German day-ahead price do fuels, carbon and residual load explain, once the step-2 merit-order stack is on the table? The uncalibrated stack (M0) tracked 2025 well and then **underpriced June–October 2026** (step-2 monthly bias about −29 to −43 €/MWh). This repo tests whether a licence-clean EUA update, a statistical driver model, or a gradient-boosting model can account for that gap — and records what did **not** help.

## Method

1. **Panel.** 16,056 hours, 2025-01-01 → 2026-10-31, shipped from [`epm-merit-order-model`](https://github.com/DataWithSyed/epm-merit-order-model): Energy-Charts / SMARD DE-LU prices and residual load (**CC BY 4.0**), the M0 stack price, and monthly World Bank Pink Sheet gas and coal. Train = calendar **2025** (8,760 h / 365 days). Test = **2026-01 → 2026-10** (7,296 h / 304 days). Same split as step 2.
2. **EUA update, not daily futures.** Energy-Charts has no commodity endpoints. Daily TTF / API2 / EUA futures are exchange products and are **not** used. Official DEHSt German auction VWAPs were transcribed from the Q1–Q3 2026 reports on 2026-11-12: **75.95 / 76.12 / 82.52 €/t**. October has no official monthly report in that retrieval, so the Q3 VWAP is **carried as a labelled proxy**. The step-2 series kept a flat H1-2026 VWAP of **76.02 €/t** through every 2026 month.
3. **First-order M0 carbon adjustment.** For each hour, M0 is shifted by (EF/η)·ΔEUA using the same IPCC 2006 factors as step 2 and **ASSUMED** mid-band efficiencies. Surplus and must-run hours are not adjusted. This is not a re-cleared stack.
4. **Attribution.** Exact Shapley-Owen decomposition of OLS R² on daily means (gas, coal, quarterly EUA, residual load). The 2025 decomposition is the training-window attribution; a 2026 decomposition is reported separately and labelled in-sample, because that is the year in which EUA actually moves.
5. **Predictive models**, fit on 2025 only: mean baseline; OLS residual load; OLS fuels+EUA; OLS all four drivers; OLS on M0; OLS on the EUA-adjusted M0; OLS on M0 + EUA gap + evening + residual load; and a small `HistGradientBoostingRegressor` (depth 3).

## Key measured results

All numbers come from `python scripts/run_attribution.py` (`results/summary.json`, `results/metrics.csv`, `results/by_month.csv`).

### Out-of-sample (2026-01 → 2026-10)

| Model | Freq. | Test MAE | Test RMSE | Test bias | Test corr | Test R² |
|---|---|---:|---:|---:|---:|---:|
| Uncalibrated M0 stack (step 2) | hourly | 27.06 | 42.47 | −18.96 | 0.840 | 0.632 |
| M0 + quarterly EUA adjust | hourly | **25.98** | 41.33 | −17.67 | 0.846 | 0.652 |
| **OLS drivers** (load + gas + coal + EUA) | hourly | **23.94** | **36.06** | **+1.86** | **0.861** | **0.735** |
| HGB (drivers + M0 + hour) | hourly | 40.64 | 56.84 | −22.09 | 0.722 | 0.341 |
| **OLS drivers** | daily | **17.60** | **23.86** | −3.48 | **0.861** | **0.724** |
| OLS on M0 | daily | 26.49 | 34.01 | −23.58 | 0.844 | 0.440 |
| HGB (drivers + M0) | daily | 34.23 | 44.21 | −29.41 | 0.688 | 0.053 |
| Residual load only | daily | 39.39 | 50.88 | −35.47 | 0.600 | −0.255 |
| Fuels + EUA only | daily | 45.83 | 59.34 | −36.96 | −0.276 | −0.707 |

The 2025-trained **linear driver model beats the stack out of sample** (hourly MAE 23.94 vs 27.06, and almost unbiased). The same model on daily means reaches test R² 0.72. Two honest negatives: **gradient boosting over-fit 2025** and was worse than both OLS and M0 on the test window; and **fuels or residual load used alone** do not travel (test R² negative), because 2026 is a different price *level*. Adding the 2026 EUA gap and an evening dummy to M0 also failed out of sample — the gap is identically zero in the 2025 training year, so the coefficient cannot be learned there.

### Variance attribution (Shapley-Owen OLS R²)

| Window | R² | Residual load | Gas | Coal | EUA |
|---|---:|---:|---:|---:|---:|
| 2025 train, daily (n=365) | 0.851 | **0.767** | 0.039 | 0.044 | **0.000** |
| 2026 test, daily, in-sample (n=304) | 0.806 | **0.516** | 0.111 | 0.097 | 0.082 |
| Full sample, daily, in-sample | 0.814 | **0.505** | **0.157** | 0.028 | 0.124 |

In 2025 the official EUA series is a **flat** annual VWAP (73.86 €/t), so carbon cannot explain any of that year's variance — that is a data limitation, not a finding that carbon does not matter. Once 2026 quarterly VWAPs are allowed to move, EUA's Shapley share is about **8–12%** of daily R², still behind residual load and, on the full sample, behind gas.

![Shapley-Owen daily R² shares in 2025 versus 2026](figures/02_shapley_attribution.png)

### Why the stack underpriced H2-2026

June–October 2026 (3,673 hours; diagnostic, not a test score): realised DA mean **131.25 €/MWh**, M0 mean **96.00**, bias **−35.25**. Updating M0 for official Q3 EUA (82.52 vs the flat 76.02 proxy) lifts the stack by only **2.57 €/MWh** and closes **7.3%** of that bias (adjusted bias **−32.68**). In July–October the closed share is 7–11%; in June the EUA gap is almost zero and the bias is already **−29.36**. A more accurate carbon proxy therefore **does not explain** the H2 underpricing.

The physical residual stack actually looks *looser* in H2, not tighter:

| | 2026 H1 (Jan–May) | 2026 H2 (Jun–Oct) |
|---|---:|---:|
| Realised DA mean €/MWh | 96.52 | **131.25** |
| M0 mean €/MWh | 94.08 | 96.00 |
| Residual load mean MW | 29,682 | **22,837** |
| Stack utilisation | 0.40 | 0.29 |
| Gas €/MWh_th (Pink Sheet) | 42.51 | **64.70** |
| M0 surplus-hour share | 11.8% | **20.4%** |
| M0 gas-peaker share | 9.9% | 3.8% |
| Residual-load slope, in-sample €/GW | 2.91 | **4.23** |

Realised prices rose while residual load and stack utilisation *fell*, and the isolated stack spent a fifth of H2 hours at its surplus price of 0. M0 barely moved (94 → 96) even though monthly gas rose from 42.5 to 64.7 €/MWh_th, because lower residual demand put coal, lignite or surplus on the margin more often. The market did not follow that textbook clearing: the in-sample load slope steepened (2.91 → 4.23 €/GW). That is consistent with opportunity-cost / scarcity pricing that the isolated stack does not carry, not with a missing 6.5 €/t carbon increment.

![Monthly M0 bias with and without the quarterly EUA adjustment](figures/03_monthly_stack_bias.png)

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_attribution.py    # v0.1 results; ships its own panel; no network required
python scripts/run_auction_eua.py    # v0.2 per-auction EUA analysis (uses the shipped auction CSV)
python scripts/fetch_dehst_auctions.py  # optional: re-download + re-parse the DEHSt reports (needs network + pdftotext)
pytest -q
```

## Tests

`pytest -q`: **17 passed**. v0.2 adds tests for the DEHSt parser (both euro formats, secondary-market rows skipped, revenue mismatch rejected), internal consistency of the 96 shipped auctions against the official monthly and annual aggregates, no same-day lookahead in the as-of EUA, HAC OLS and the DM sign. The v0.1 tests cover the train/test split and the absence of lookahead, official DEHSt VWAPs in the reference tables, zero carbon intensity on surplus and must-run hours, the sign and magnitude of the CCGT EUA adjustment, Shapley values summing to R², and an OLS fit that cannot see test-set y.

## Assumptions and limitations

Labelled **ASSUMED** mid-band efficiencies and October EUA carry: [`docs/assumptions.md`](docs/assumptions.md). Sources and licences: [`docs/sources.md`](docs/sources.md). Short version of the limits: no daily fuel or futures EUA; 2025 EUA is flat; the carbon adjustment is first-order, not a re-cleared stack; HGB and several nested OLS specifications did not help out of sample; 2026 Shapley and H2 slopes are in-sample diagnostics. Full list: [`docs/limitations.md`](docs/limitations.md).

## Related work

This is step 3 of the [European Power Market Lab](https://github.com/DataWithSyed/eu-power-market-lab). It builds on [`epm-merit-order-model`](https://github.com/DataWithSyed/epm-merit-order-model) and [`epm-data-pipeline`](https://github.com/DataWithSyed/epm-data-pipeline). It does not repeat [`clean-spreads-fuel-switching-de`](https://github.com/DataWithSyed/clean-spreads-fuel-switching-de) (clean spark/dark spreads and a switching CO₂ price) or [`de-day-ahead-price-forecasting`](https://github.com/DataWithSyed/de-day-ahead-price-forecasting) (that comparison is step 5).

## Licence

MIT for code and documentation. Upstream Energy-Charts / SMARD data remain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). World Bank Pink Sheet is CC BY 4.0. Official DEHSt auction averages remain DEHSt / EEX public figures — always attribute. This repository does not place market orders and does not claim real-money performance.
