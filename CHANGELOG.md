# Changelog

## 0.2.0 (2026-12-06)

- New `drivers.dehst`: parser for Table 1 of the official DEHSt German auction reports, with a revenue = volume × price check on every row and a monthly reconciliation against the reported averages.
- New `scripts/fetch_dehst_auctions.py`: downloads 9 DEHSt reports (Q4 2024 – October 2026) and writes `data/reference/eua_dehst_auctions.csv` (96 auctions) and `eua_dehst_monthly.csv` (25 months). PDFs are not committed.
- Panel gains an ex-ante as-of auction EUA (`auction_date <= D-1`), the DEHSt monthly average (ex-post), and an M0 carbon adjustment on the auction series for 2025 and 2026.
- New `drivers.inference`: Newey-West HAC OLS and Diebold-Mariano (HLN) tests.
- New `scripts/run_auction_eua.py` → `results/auction_eua/`, `figures/04_auction_eua.png`, write-up `docs/auction_eua.md`.
- Results: 2025 EUA share of daily R² 0.000 → 0.045; 2025 EUA coefficient 0.44 €/MWh per €/t (95 % CI 0.12–0.75); daily OOS MAE 17.60 → 16.75 (DM p 0.002); hourly gain not significant; H2 bias closed 8.4 % vs 7.3 %.
- October 2026 official average (86.47 €/t) found; v0.1's carried 82.52 proxy is documented but left in the v0.1 pipeline so v0.1 results stay reproducible byte for byte.
- 17 tests (6 new).

## 0.1.0 (2026-11-12)

- Step 3 of the European Power Market Lab: OLS / HGB attribution, Shapley-Owen R², quarterly DEHSt EUA update, H2-2026 underpricing diagnosis. 11 tests.
