# v0.2.0: official per-auction EUA prices

v0.1 had one structural blind spot: the only licence-clean carbon series in the panel was an **annual** 2025 VWAP (73.86 €/t, flat all year) and quarterly 2026 VWAPs, with October 2026 carried from Q3. A flat 2025 series cannot identify a carbon coefficient in the 2025 training year, so the v0.1 "OLS drivers" model effectively had no carbon term (its 2025 EUA coefficient is 0 to machine precision, and its test predictions are identical to a gas + coal + residual-load model).

v0.2.0 replaces that with every German primary-market EUA auction in the window, transcribed from the official DEHSt reports.

## Data

`scripts/fetch_dehst_auctions.py` downloads nine DEHSt reports (Q4 2024 for the December 2024 seed, Q1–Q4 2025, Q1–Q3 2026, and the **October 2026 monthly report**, which was not online on 2026-11-12 but is now), runs `pdftotext -layout`, and parses Table 1 (one row per auction) with `drivers.dehst.parse_auction_rows`. PDFs are cached in `data/raw/dehst/` and are not committed. The parsed official figures are in:

- `data/reference/eua_dehst_auctions.csv`: 96 auctions, 2024-10-04 → 2026-10-30 (45 in 2025, 40 in Jan–Oct 2026), with volume, bid volume, cover ratio, bidders, clearing price, revenue and source URL.
- `data/reference/eua_dehst_monthly.csv`: the reported monthly averages (25 months; `*` = simple average, `**` = volume-weighted, as flagged by DEHSt).

Checks, all enforced in code and tests:

| Check | Result |
|---|---|
| Revenue = volume × clearing price, every auction | 96 / 96 within €1 (rows failing this are rejected) |
| Recomputed monthly average (simple or VWAP per DEHSt flag) vs reported | max abs diff **0.005 €/t** over 25 months; auctioned volumes match exactly |
| Recomputed calendar-2025 VWAP vs the official annual figure used in step 2 | **73.860 vs 73.86 €/t** |
| Recomputed Jan–Oct 2026 VWAP vs the figure in the October 2026 report text | **79.86 vs 79.86 €/t** |
| October 2026 | official monthly average **86.47 €/t**; v0.1 carried the Q3 VWAP **82.52** (3.95 €/t too low) |

2025 auction prices ranged **61.01 → 83.65 €/t**, 2026 **66.69 → 91.34 €/t**. 2025 was not flat at all; the flat line was an artefact of using an annual average.

## Ex-ante EUA series

`eua_auction_asof_eur_t` is the latest clearing price with `auction_date <= delivery date − 1 day`. German EEX auctions clear around 11:00 CET and the SDAC day-ahead gate closes at 12:00 CET on D−1, so the D−1 auction is known when bidding for D (**ASSUMED** from the published schedule; same-day auctions are never used, which is enforced by a test). Between mid-December and the first January auction there is no auction, so the 12 December 2025 price is carried for ~4 weeks. The DEHSt monthly average is also tested, labelled **ex-post** because it averages auctions after the delivery day.

## Results (`python scripts/run_auction_eua.py` → `results/auction_eua/`)

### Carbon is now identified in 2025

Shapley-Owen decomposition of daily OLS R² (gas, coal, EUA, residual load):

| Window | EUA series | R² | Residual load | Gas | Coal | EUA |
|---|---|---:|---:|---:|---:|---:|
| 2025 train (n=365) | v0.1 annual (flat) | 0.851 | 0.767 | 0.039 | 0.044 | 0.000 |
| 2025 train | **as-of auction** | **0.856** | 0.720 | 0.043 | 0.048 | **0.045** |
| 2026 test, in-sample (n=304) | v0.1 quarterly | 0.806 | 0.516 | 0.111 | 0.097 | 0.082 |
| 2026 test, in-sample | as-of auction | 0.798 | 0.467 | 0.132 | 0.119 | 0.079 |
| full, in-sample (n=669) | as-of auction | 0.811 | 0.443 | 0.229 | 0.038 | 0.101 |

The 2025-trained EUA coefficient is **0.44 €/MWh per €/t** (Newey-West lag-7 SE 0.16, 95 % CI **0.12–0.75**). Read as an implied marginal carbon intensity, it sits between the IPCC-default / mid-band intensities of a CCGT (0.38 t/MWh) and hard coal (0.85) or lignite (0.98), which is the physically plausible range for a German price set by a mix of gas and coal. 2026 in-sample gives 0.90 (CI 0.37–1.44) and the full sample 0.68 (CI 0.26–1.09). These are reduced-form coefficients, not structural pass-through rates (gas and coal are still monthly, so within-month fuel moves that co-move with EUA can load on the carbon term).

### Out of sample (fit 2025, test 2026-01 → 2026-10)

| Model (OLS, gas + coal + EUA + residual load) | Freq. | Test MAE | RMSE | Bias | R² |
|---|---|---:|---:|---:|---:|
| v0.1 quarterly EUA (= no EUA term in practice) | daily | 17.60 | 23.86 | −3.48 | 0.724 |
| **as-of auction EUA** (ex-ante) | daily | **16.75** | **23.15** | −1.97 | **0.741** |
| DEHSt monthly average (ex-post, reference only) | daily | 16.44 | 22.93 | +1.59 | 0.750 |
| v0.1 quarterly EUA | hourly | 23.94 | 36.06 | +1.86 | 0.735 |
| as-of auction EUA | hourly | 23.85 | 36.02 | +2.55 | 0.736 |

Diebold-Mariano on daily absolute errors (HAC lag 7, HLN correction): as-of auction vs v0.1 daily model **−0.85 €/MWh, DM −3.11, p = 0.002**. The hourly model's gain (−0.09 €/MWh on daily-mean absolute error) is **not significant** (p = 0.35): hour-to-hour variance is dominated by residual load, so a weekly carbon step adds little there.

### M0 carbon adjustment and the H2-2026 underpricing

M0 shifted by (EF/η) × (as-of auction EUA − step-2 proxy), now in 2025 as well:

| Window | M0 MAE | + quarterly (v0.1) | + as-of auction (v0.2) |
|---|---:|---:|---:|
| 2025 train | 17.65 | 17.65 | 17.76 |
| 2026 test | 27.06 | 25.98 | **25.93** |
| Jun–Oct 2026 bias | −35.25 | −32.68 (7.3 % closed) | **−32.31 (8.4 % closed)** |

The auction adjustment beats raw M0 on the test window (DM p = 0.0001) but is **statistically indistinguishable** from the v0.1 quarterly adjustment (−0.05 €/MWh, p = 0.79). In 2025 it makes MAE slightly worse (17.65 → 17.76): M0 already *over*-priced Feb, Nov and Dec 2025, and the higher auction prices in those months push it further up. Using the official October figure (86.47 instead of 82.52) closes a little more of October's bias (−32.78 → −31.10 €/MWh).

## Conclusion

Better carbon data fixes the identification problem and gives a plausible, significant reduced-form carbon coefficient that improves daily out-of-sample accuracy. It still **does not explain the H2-2026 stack underpricing**: even with every official auction price, a first-order carbon update closes only 8.4 % of the June–October bias. The v0.1 diagnosis (scarcity / opportunity-cost pricing not carried by the isolated stack) stands.

## Limitations

- Auction clearing prices track the secondary spot closely (DEHSt reports differences of a few cents) but are not the futures prices generators hedge with.
- Gas and coal remain monthly Pink Sheet benchmarks; the EUA series is now finer than the fuel series, so the EUA coefficient may absorb some within-month fuel co-movement.
- No auctions between mid-December and early January: the as-of series is stale there.
- The M0 adjustment is still first-order (no re-cleared stack, ASSUMED mid-band efficiencies).
- Bidding-day timing (auction known at the D−1 gate) is ASSUMED from the published schedule, not verified auction by auction.
