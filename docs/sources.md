# Data sources, licences and attribution

This repo reuses the step-2 analysis panel and adds official DEHSt auction-average EUA updates. It does **not** fetch or redistribute daily exchange futures.

| Dataset | Source | Licence / status | Attribution |
| --- | --- | --- | --- |
| DE-LU day-ahead price, DE public generation, load, residual load, net trade | Energy-Charts / SMARD, via [`epm-merit-order-model`](https://github.com/DataWithSyed/epm-merit-order-model) | **CC BY 4.0** | Energy-Charts.info / Bundesnetzagentur \| SMARD.de |
| M0 stack price, utilisation, marginal technology | Step-2 model output | Derived | [`epm-merit-order-model`](https://github.com/DataWithSyed/epm-merit-order-model) |
| Natural gas Europe, SA coal, Brent, ECB FX | World Bank Pink Sheet + ECB, already in the step-2 monthly drivers | Pink Sheet **CC BY 4.0**; ECB public | World Bank Commodity Price Data (The Pink Sheet); ECB |
| EUA carbon **proxy** (legacy, step 2) | DEHSt H1-2026 German auction VWAP 76.02 €/t, carried through 2026 | Official public DEHSt / EEX figures (not futures) | DEHSt / EEX |
| EUA carbon **update** | Official DEHSt quarterly VWAPs (Q1 75.95, Q2 76.12, Q3 82.52 €/t) and monthly auction averages for Jan–Sep 2026, transcribed from the Q1–Q3 2026 reports on 2026-11-12 | Official public DEHSt reports | DEHSt, [Q1](https://www.dehst.de/SharedDocs/downloads/EN/auctioning/2026/2026_report_Q1.pdf?__blob=publicationFile), [Q2](https://www.dehst.de/SharedDocs/downloads/EN/auctioning/2026/2026_report_Q2.pdf?__blob=publicationFile), [Q3](https://www.dehst.de/SharedDocs/downloads/EN/auctioning/2026/2026_report_Q3.pdf?__blob=publicationFile) |
| EUA **per-auction** clearing prices (v0.2.0) | All 96 German EUA auctions 2024-10-04 → 2026-10-30, Table 1 of the DEHSt reports 2024 Q4, 2025 Q1–Q4, 2026 Q1–Q3 and the October 2026 monthly report, parsed on 2026-12-06 by `scripts/fetch_dehst_auctions.py` (URLs per row in `data/reference/eua_dehst_auctions.csv`) | Official public DEHSt reports (source: EEX, DEHSt) | DEHSt / EEX |

(v0.1 note) October 2026 had **no official monthly DEHSt report** in this retrieval (English and German `2026_report_10` / `2026_Bericht_10` URLs returned 404 on 2026-11-12). The Q3 VWAP is carried as a labelled proxy for October only.

## What was checked and not used

- Energy-Charts API (OpenAPI inspected 2026-11-12) has **no** TTF, API2, coal or EUA commodity endpoints. Its `/price` series is electricity day-ahead only.
- Daily TTF, API2 and EUA **futures** closes are exchange products (ICE / EEX / vendor terminals). They are **not** fetched or redistributed here.
- ICE secondary-market ranges quoted inside DEHSt PDFs (LSEG Workspace) are **not** copied into the analysis files.

Fuels therefore remain **monthly** Pink Sheet benchmarks, as in the lab pipeline.

On 2026-12-06 the October 2026 monthly report ([2026_report_10](https://www.dehst.de/SharedDocs/downloads/EN/auctioning/2026/2026_report_10.pdf?__blob=publicationFile)) was available: official October average **86.47 €/t**. It is used in the v0.2.0 analysis; the v0.1 files keep the labelled 82.52 carry so v0.1 results remain reproducible.
