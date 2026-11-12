# Processed inputs

Derived from step 2 of the European Power Market Lab, [`epm-merit-order-model`](https://github.com/DataWithSyed/epm-merit-order-model).

| File | Contents | Attribution |
| --- | --- | --- |
| `hourly_analysis_base.csv.gz` | 16,056 hourly rows, 2025-01-01 → 2026-10-31 (Europe/Berlin delivery hours). Day-ahead price, residual load, load, net trade (Energy-Charts / SMARD, **CC BY 4.0**), plus the step-2 `M0_stack` price, rolling-C3 price, residual demand, utilisation and marginal technology. | Energy-Charts.info / Bundesnetzagentur \| SMARD.de; M0 from step 2 |
| `monthly_drivers.csv` | World Bank Pink Sheet gas / coal / Brent, ECB USD/EUR, and the step-2 **H1-2026** DEHSt EUA proxy of 76.02 €/t carried through 2026. | World Bank Pink Sheet (CC BY 4.0); ECB; DEHSt / EEX |

EUA updates used in this repo (official quarterly / monthly auction averages, not futures) live in `data/reference/`. Raw API JSON and DEHSt PDFs are not redistributed.
