#!/usr/bin/env python3
"""Download the official DEHSt auction reports, parse Table 1 and write the reference CSVs.

Needs network access and ``pdftotext`` (poppler-utils). The PDFs are cached in
``data/raw/dehst/`` (git-ignored) and are not redistributed; only the parsed
official figures are written to ``data/reference/``.

    python scripts/fetch_dehst_auctions.py
"""
from __future__ import annotations

import subprocess
import sys
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drivers.dehst import parse_auction_rows, parse_monthly_lines, reconcile_monthly  # noqa: E402
from drivers.paths import REFERENCE  # noqa: E402

BASE = "https://www.dehst.de/SharedDocs/downloads/EN/auctioning/{year}/{name}.pdf?__blob=publicationFile"
# Reports used. Later reports supersede earlier ones for the monthly summary table.
REPORTS = [
    (2024, "2024_report_Q4"),  # December 2024 auctions seed the as-of series for early January 2025
    (2025, "2025_report_Q1"),
    (2025, "2025_report_Q2"),
    (2025, "2025_report_Q3"),
    (2025, "2025_report_Q4"),
    (2026, "2026_report_Q1"),
    (2026, "2026_report_Q2"),
    (2026, "2026_report_Q3"),
    (2026, "2026_report_10"),
]
RAW = ROOT / "data" / "raw" / "dehst"


def fetch(year: int, name: str) -> str:
    RAW.mkdir(parents=True, exist_ok=True)
    pdf = RAW / f"{name}.pdf"
    url = BASE.format(year=year, name=name)
    if not pdf.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "epm-co2-gas-price-drivers/0.2"})
        with urllib.request.urlopen(req, timeout=60) as r:
            pdf.write_bytes(r.read())
    txt = pdf.with_suffix(".txt")
    subprocess.run(["pdftotext", "-layout", str(pdf), str(txt)], check=True, capture_output=True)
    return txt.read_text(encoding="utf-8", errors="replace")


def main() -> None:
    auctions, monthly = [], []
    for year, name in REPORTS:
        text = fetch(year, name)
        url = BASE.format(year=year, name=name)
        a = parse_auction_rows(text, source=url)
        m = parse_monthly_lines(text, year, source=url)
        print(f"{name}: {len(a)} auctions, {len(m)} monthly lines")
        auctions.append(a)
        monthly.append(m)
    a = pd.concat(auctions).drop_duplicates("auction_date", keep="last").sort_values("auction_date")
    m = pd.concat(monthly).drop_duplicates("month", keep="last").sort_values("month")
    m = m[m["month"].isin(a["auction_date"].dt.strftime("%Y-%m"))]
    rec = reconcile_monthly(a, m)
    bad = rec[(rec["diff_eur_t"].abs() > 0.006) | (rec["volume_diff_t"] != 0)]
    if len(bad):
        raise SystemExit(f"Monthly reconciliation failed:\n{bad}")
    a = a.assign(auction_date=a["auction_date"].dt.strftime("%Y-%m-%d"), retrieved=str(date.today()))
    a.to_csv(REFERENCE / "eua_dehst_auctions.csv", index=False)
    m.assign(retrieved=str(date.today())).to_csv(REFERENCE / "eua_dehst_monthly.csv", index=False)
    print(f"wrote {len(a)} auctions ({a['auction_date'].min()} .. {a['auction_date'].max()}), "
          f"{len(m)} months; max |monthly diff| {rec['diff_eur_t'].abs().max():.4f} EUR/t")


if __name__ == "__main__":
    main()
