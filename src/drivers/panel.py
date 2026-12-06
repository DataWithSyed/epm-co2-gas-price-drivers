"""Assemble the attribution panel from shipped step-2 artefacts and DEHSt EUA updates."""
from __future__ import annotations

import pandas as pd

from drivers.carbon import m0_carbon_adjusted
from drivers.dehst import AsOfRule, eua_asof_daily
from drivers.paths import PROCESSED, REFERENCE

TRAIN_START = pd.Timestamp("2025-01-01", tz="Europe/Berlin")
TRAIN_END = pd.Timestamp("2026-01-01", tz="Europe/Berlin")  # exclusive
TEST_END = pd.Timestamp("2026-11-01", tz="Europe/Berlin")  # exclusive
H2_START = pd.Timestamp("2026-06-01", tz="Europe/Berlin")

STEP2_EUA_2025 = 73.86
STEP2_EUA_2026 = 76.02  # H1 VWAP carried through 2026 in the step-2 panel


def _load_base() -> pd.DataFrame:
    path = PROCESSED / "hourly_analysis_base.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Europe/Berlin")
    df = df.copy()
    df["timestamp"] = ts
    return df


def _load_monthly_drivers() -> pd.DataFrame:
    drv = pd.read_csv(PROCESSED / "monthly_drivers.csv")
    drv["month"] = pd.PeriodIndex(drv["month"].astype(str), freq="M")
    return drv


def _eua_quarterly_map() -> pd.DataFrame:
    ref = pd.read_csv(REFERENCE / "eua_dehst_quarterly.csv")
    rows = []
    for _, r in ref.iterrows():
        start = pd.Period(pd.Timestamp(r["start"]), freq="M")
        end = pd.Period(pd.Timestamp(r["end"]), freq="M")
        cur = start
        while cur <= end:
            rows.append(
                {
                    "month": cur,
                    "eua_quarterly_eur_t": float(r["eua_eur_t"]),
                    "eua_quarterly_note": r["period_note"],
                }
            )
            cur += 1
    return pd.DataFrame(rows).drop_duplicates("month", keep="last")


def _eua_monthly_2026() -> pd.DataFrame:
    ref = pd.read_csv(REFERENCE / "eua_dehst_monthly_2026.csv")
    ref["month"] = pd.PeriodIndex(ref["month"].astype(str), freq="M")
    return ref.rename(columns={"eua_eur_t": "eua_monthly_eur_t"})[
        ["month", "eua_monthly_eur_t", "kind", "period_note"]
    ]


def load_auctions() -> pd.DataFrame:
    """Official DEHSt German EUA auction results (one row per auction)."""
    a = pd.read_csv(REFERENCE / "eua_dehst_auctions.csv", parse_dates=["auction_date"])
    return a.sort_values("auction_date").reset_index(drop=True)


def load_official_monthly() -> pd.DataFrame:
    m = pd.read_csv(REFERENCE / "eua_dehst_monthly.csv")
    m["month"] = pd.PeriodIndex(m["month"].astype(str), freq="M")
    return m


def add_auction_eua(df: pd.DataFrame, rule: AsOfRule = AsOfRule()) -> pd.DataFrame:
    """v0.2: per-auction EUA columns.

    * ``eua_auction_asof_eur_t``: latest German auction clearing price known at
      the D-1 day-ahead gate (ex-ante, step series, ~weekly updates).
    * ``eua_monthly_official_eur_t``: DEHSt reported monthly average (ex-post:
      it includes auctions after the delivery day within the month).
    * ``m0_eua_auction_adjusted``: M0 shifted by (EF/eta) x (as-of auction EUA
      - step-2 proxy), in 2025 as well as 2026.
    """
    out = df.copy()
    dates = pd.to_datetime(out["date"].astype(str))
    asof = eua_asof_daily(load_auctions(), dates.unique(), rule)
    out["eua_auction_asof_eur_t"] = dates.map(asof["eua_auction_asof_eur_t"]).to_numpy()
    out["eua_auction_source_date"] = dates.map(asof["source_auction_date"]).to_numpy()
    mon = load_official_monthly()[["month", "reported_price_eur_t"]].rename(
        columns={"reported_price_eur_t": "eua_monthly_official_eur_t"}
    )
    out = out.merge(mon, on="month", how="left", validate="many_to_one")
    out["eua_gap_auction"] = out["eua_auction_asof_eur_t"] - out["eua_step2_eur_t"]
    out["m0_eua_auction_adjusted"] = m0_carbon_adjusted(
        out["M0_stack"], out["marginal"], out["eua_step2_eur_t"], out["eua_auction_asof_eur_t"]
    )
    return out


def build_panel(auction_eua: bool = True) -> pd.DataFrame:
    df = _load_base()
    df["month"] = df["timestamp"].dt.tz_localize(None).dt.to_period("M")
    df["date"] = df["timestamp"].dt.tz_convert("Europe/Berlin").dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["evening"] = df["hour"].isin([19, 20, 21]).astype(int)
    df["year"] = df["timestamp"].dt.year

    drv = _load_monthly_drivers()
    keep = [
        "month",
        "gas_usd_mmbtu",
        "coal_usd_t",
        "brent_usd_bbl",
        "usd_per_eur",
        "gas_eur_mwh_th",
        "coal_eur_mwh_th",
        "oil_eur_mwh_th",
        "eua_eur_t",
    ]
    df = df.merge(drv[keep], on="month", how="left", validate="many_to_one")
    df = df.rename(columns={"eua_eur_t": "eua_step2_eur_t"})

    df = df.merge(_eua_quarterly_map(), on="month", how="left", validate="many_to_one")
    monthly = _eua_monthly_2026()
    df = df.merge(
        monthly[["month", "eua_monthly_eur_t"]],
        on="month",
        how="left",
        validate="many_to_one",
    )
    # 2025 has no monthly auction table in this repo: fall back to the annual VWAP.
    df["eua_monthly_eur_t"] = df["eua_monthly_eur_t"].fillna(df["eua_quarterly_eur_t"])

    df["eua_gap_quarterly"] = df["eua_quarterly_eur_t"] - df["eua_step2_eur_t"]
    df["m0_eua_adjusted"] = m0_carbon_adjusted(
        df["M0_stack"], df["marginal"], df["eua_step2_eur_t"], df["eua_quarterly_eur_t"]
    )
    df["m0_error"] = df["da_price_eur_mwh"] - df["M0_stack"]
    df["m0_adj_error"] = df["da_price_eur_mwh"] - df["m0_eua_adjusted"]

    df["split"] = "other"
    in_train = (df["timestamp"] >= TRAIN_START) & (df["timestamp"] < TRAIN_END)
    in_test = (df["timestamp"] >= TRAIN_END) & (df["timestamp"] < TEST_END)
    df.loc[in_train, "split"] = "train"
    df.loc[in_test, "split"] = "test"
    df["is_h2_2026"] = (df["timestamp"] >= H2_START) & (df["timestamp"] < TEST_END)
    if auction_eua:
        df = add_auction_eua(df)
    return df


def daily_panel(hourly: pd.DataFrame | None = None) -> pd.DataFrame:
    if hourly is None:
        hourly = build_panel()
    num_cols = [
        "da_price_eur_mwh",
        "M0_stack",
        "C3_rolling90_linear",
        "m0_eua_adjusted",
        "residual_load_mw",
        "demand_mw",
        "utilisation",
        "load_mw",
        "net_trade_mw",
        "gas_eur_mwh_th",
        "coal_eur_mwh_th",
        "eua_step2_eur_t",
        "eua_quarterly_eur_t",
        "eua_monthly_eur_t",
        "eua_gap_quarterly",
        "m0_error",
        "m0_adj_error",
        "evening",
    ]
    num_cols += [c for c in ("eua_auction_asof_eur_t", "eua_monthly_official_eur_t", "eua_gap_auction",
                             "m0_eua_auction_adjusted") if c in hourly.columns]
    g = hourly.groupby("date", sort=True)
    out = g[num_cols].mean()
    out["n_hours"] = g.size()
    out["month"] = pd.PeriodIndex(pd.to_datetime(out.index).strftime("%Y-%m"), freq="M")
    # split / h2 flags are constant within a calendar date
    flags = g[["split", "is_h2_2026"]].first()
    out = out.join(flags)
    return out.reset_index()
