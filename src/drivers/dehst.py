"""Parse official DEHSt German EUA auction reports (Table 1, one row per auction).

DEHSt publishes quarterly and monthly PDF reports on the German primary-market
auctions of EU ETS 1 allowances held on EEX. Table 1 lists every auction:
date, auction volume, bid volume, cover ratio, bidders, successful bidders,
clearing price and revenue. This module parses the text produced by
``pdftotext -layout`` from those PDFs. The PDFs themselves are not shipped;
only the transcribed auction table is (official public figures, attributed to
DEHSt / EEX).

Every parsed row is checked: revenue must equal volume x clearing price to the
cent-rounding tolerance, otherwise the row is rejected loudly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# 10/01/2025  1,607,000  3,368,000  2.10  25  15  € 70.63  € 113,502,410
_ROW = re.compile(
    r"^\s*(?P<date>\d{2}/\d{2}/20\d{2})\s+"
    r"(?P<volume>\d{1,3}(?:,\d{3})+)\s+"
    r"(?P<bid>\d{1,3}(?:,\d{3})+)\s+"
    r"(?P<cover>\d+\.\d+)\s+"
    r"(?P<bidders>\d+)\s+"
    r"(?P<successful>\d+)\s+"
    r"€\s?(?P<price>\d+\.\d{2})\s+"
    r"€\s?(?P<revenue>\d{1,3}(?:,\d{3})+)\s*$"
)

# January  6,428,000 13,736,500 *2.14 *25 *18 *€ 76.87 € 494,104,290  (Table 1 monthly line)
_MONTH_LINE = re.compile(
    r"^\s*(?P<month>January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+(?:EUA\s+)?"
    r"(?P<volume>\d{1,3}(?:,\d{3})+)\s+(?P<bid>\d{1,3}(?:,\d{3})+)\s+"
    r"\*{0,2}\d+\.\d+\s+\*{0,2}\d+\s+\*{0,2}\d+\s+"
    r"(?P<flag>\*{1,2})€\s?(?P<price>\d+[.,]\d{2})\s+€\s?(?P<revenue>\d{1,3}(?:,\d{3})+)\s*$"
)

MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "January", "February", "March", "April", "May", "June", "July",
            "August", "September", "October", "November", "December",
        ]
    )
}


class AuctionParseError(ValueError):
    pass


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def parse_auction_rows(text: str, source: str = "") -> pd.DataFrame:
    """All Table-1 auction rows in a ``pdftotext -layout`` dump.

    Rows from the secondary-market comparison table do not match (they carry
    no volumes). Duplicated dates (a date printed in two tables) are dropped
    after checking they agree.
    """
    rows = []
    for line in text.splitlines():
        m = _ROW.match(line)
        if not m:
            continue
        d = m.groupdict()
        volume = _int(d["volume"])
        price = float(d["price"])
        revenue = _int(d["revenue"])
        # DEHSt revenue is volume x price, printed to the euro.
        if abs(volume * price - revenue) > 1.0:
            raise AuctionParseError(
                f"{source}: revenue check failed on {d['date']}: "
                f"{volume} x {price} = {volume * price:.2f} vs {revenue}"
            )
        rows.append(
            {
                "auction_date": pd.Timestamp(pd.to_datetime(d["date"], format="%d/%m/%Y")),
                "volume_t": volume,
                "bid_volume_t": _int(d["bid"]),
                "cover_ratio": float(d["cover"]),
                "bidders": int(d["bidders"]),
                "successful_bidders": int(d["successful"]),
                "price_eur_t": price,
                "revenue_eur": revenue,
                "source": source,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    dup = df.duplicated("auction_date", keep=False)
    if dup.any():
        g = df[dup].groupby("auction_date")["price_eur_t"].nunique()
        if (g > 1).any():
            raise AuctionParseError(f"{source}: conflicting duplicate auction rows {list(g[g > 1].index)}")
        df = df.drop_duplicates("auction_date", keep="first")
    return df.sort_values("auction_date").reset_index(drop=True)


def parse_monthly_lines(text: str, year: int, source: str = "") -> pd.DataFrame:
    """Monthly summary lines (reported monthly average price, flag * or **)."""
    rows = []
    for line in text.splitlines():
        m = _MONTH_LINE.match(line)
        if not m:
            continue
        d = m.groupdict()
        rows.append(
            {
                "month": f"{year}-{MONTHS[d['month']]:02d}",
                "volume_t": _int(d["volume"]),
                "reported_price_eur_t": float(d["price"].replace(",", ".")),
                "reported_kind": "vwap" if d["flag"] == "**" else "average",
                "revenue_eur": _int(d["revenue"]),
                "source": source,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates("month", keep="first").reset_index(drop=True)


def reconcile_monthly(auctions: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    """Recompute monthly simple mean and VWAP from the auction rows and compare."""
    a = auctions.copy()
    a["month"] = a["auction_date"].dt.strftime("%Y-%m")
    g = a.groupby("month")
    rec = pd.DataFrame(
        {
            "n_auctions": g.size(),
            "simple_mean_eur_t": g["price_eur_t"].mean(),
            "vwap_eur_t": g["revenue_eur"].sum() / g["volume_t"].sum(),
            "volume_t_sum": g["volume_t"].sum(),
            "revenue_eur_sum": g["revenue_eur"].sum(),
        }
    ).reset_index()
    out = rec.merge(monthly, on="month", how="outer", suffixes=("", "_reported"))
    recomputed = np.where(out["reported_kind"] == "vwap", out["vwap_eur_t"], out["simple_mean_eur_t"])
    out["recomputed_eur_t"] = recomputed
    out["diff_eur_t"] = out["recomputed_eur_t"] - out["reported_price_eur_t"]
    out["volume_diff_t"] = out["volume_t_sum"] - out["volume_t"]
    return out


@dataclass(frozen=True)
class AsOfRule:
    """Which auctions are known when the day-ahead bid for delivery day D is made.

    German EEX auctions clear around 11:00 CET; the SDAC gate closes at 12:00
    CET on D-1. An auction held on D-1 is therefore known; ``lag_days=1``
    means 'latest auction with auction_date <= D - 1'.
    """

    lag_days: int = 1


def eua_asof_daily(auctions: pd.DataFrame, dates, rule: AsOfRule = AsOfRule()) -> pd.DataFrame:
    """Latest clearing price known at the D-1 gate for each delivery date.

    Returns a frame indexed by delivery date with ``eua_auction_asof_eur_t``
    and the date of the auction it came from. Dates before the first auction
    get NaN (never back-filled).
    """
    a = auctions[["auction_date", "price_eur_t"]].copy()
    a["auction_date"] = pd.to_datetime(a["auction_date"])
    a = a.sort_values("auction_date").rename(columns={"auction_date": "source_auction_date"})
    d = pd.DataFrame({"date": pd.to_datetime(pd.Index(dates)).normalize()}).drop_duplicates()
    d["known_at"] = d["date"] - pd.Timedelta(days=rule.lag_days)
    d = d.sort_values("known_at")
    merged = pd.merge_asof(
        d, a, left_on="known_at", right_on="source_auction_date", direction="backward"
    )
    merged = merged.rename(columns={"price_eur_t": "eua_auction_asof_eur_t"})
    return merged.set_index("date").sort_index()[["eua_auction_asof_eur_t", "source_auction_date"]]
