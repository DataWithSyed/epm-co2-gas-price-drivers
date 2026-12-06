# Limitations

- **v0.2.0 update:** per-auction official DEHSt prices (96 auctions) now make EUA vary within 2025 and replace the October carry in the v0.2 analysis; see [`auction_eua.md`](auction_eua.md). The bullets below describe the v0.1 pipeline, which is kept unchanged for reproducibility.
- **No daily fuel or EUA futures.** Gas and coal are monthly Pink Sheet benchmarks. Official DEHSt EUA figures are quarterly VWAPs (plus monthly auction averages). Intra-month fuel and carbon variation is therefore flattened, and 2025 EUA does not vary at all in this panel.
- **The EUA update is still an auction-average proxy**, not a secondary-market close. October 2026 is a labelled Q3 carry.
- **The M0 carbon adjustment is first-order**, using ASSUMED mid-band efficiencies. It is not a re-cleared merit-order stack, so it cannot capture band switching when EUA changes.
- **Linear fuel coefficients are only weakly identified** when a series barely moves (2025 EUA; coal in several months). A negative 2025 coal coefficient is an artefact, not a structural elasticity.
- **Gradient boosting over-fit the 2025 window** and was worse than OLS and than the uncalibrated stack out of sample. That is a measured result, not a reason to prefer the ML model.
- Fits that include `eua_gap` cannot learn a carbon increment from 2025, because that gap is identically zero in the training year.
- H1/H2 residual-load slopes and 2026 Shapley values are **in-sample diagnostics**, not out-of-sample scores.
- This is an explanatory back-cast on realised residual load, not a forecast (that is series step 5). No exchange orders, no real-money claims.
- v0.2.0: the as-of auction EUA is finer than the monthly fuel series, so its coefficient may absorb within-month fuel co-movement; auction timing at the D−1 gate is ASSUMED; the December–January auction pause leaves a stale value.
