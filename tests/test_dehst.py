import numpy as np
import pandas as pd
import pytest

from drivers.dehst import AuctionParseError, eua_asof_daily, parse_auction_rows, parse_monthly_lines, reconcile_monthly
from drivers.inference import diebold_mariano, ols_hac
from drivers.panel import build_panel, load_auctions, load_official_monthly

FIXTURE = """
Table 1:        Overview of German EUA auctions in the first quarter of 2025
 10/01/2025         1,607,000     3,368,000          2.10         25             15    € 70.63      € 113,502,410
 17/01/2025         1,607,000     3,182,500          1.98         22             20    € 77.30      € 124,221,100
 January            6,428,000    13,736,500         *2.14        *25            *18   *€ 76.87      € 494,104,290
 10/10/2025        1,691,000        3,102,000          1.83          22            13    €79.22       €133,961,020
 10/10/2025               EUA Spot 4th TP                     €79.22                    €–0.07                           –0.09%
 December             3,777,000        7,194,500       **1.91        24            20    **€ 66.66      € 251,772,460
"""


def test_parser_reads_both_euro_formats_and_skips_secondary_table():
    a = parse_auction_rows(FIXTURE, "fixture")
    assert list(a["auction_date"].dt.strftime("%Y-%m-%d")) == ["2025-01-10", "2025-01-17", "2025-10-10"]
    assert a["price_eur_t"].tolist() == [70.63, 77.30, 79.22]
    m = parse_monthly_lines(FIXTURE, 2025, "fixture")
    assert dict(zip(m["month"], m["reported_kind"])) == {"2025-01": "average", "2025-12": "vwap"}


def test_parser_rejects_revenue_mismatch():
    bad = " 10/01/2025  1,607,000  3,368,000  2.10  25  15  € 70.63  € 113,000,000"
    with pytest.raises(AuctionParseError):
        parse_auction_rows(bad, "bad")


def test_reference_auctions_are_internally_consistent_and_match_official_aggregates():
    a = load_auctions()
    assert len(a) == 96
    assert ((a["volume_t"] * a["price_eur_t"] - a["revenue_eur"]).abs() <= 1.0).all()
    y25 = a[a["auction_date"].dt.year == 2025]
    # calendar-2025 VWAP must equal the official annual figure used in step 2 (73.86)
    assert abs(y25["revenue_eur"].sum() / y25["volume_t"].sum() - 73.86) < 0.005
    m = load_official_monthly()
    m = m.assign(month=m["month"].astype(str))
    rec = reconcile_monthly(a, m[m["month"].isin(a["auction_date"].dt.strftime("%Y-%m"))])
    assert rec["diff_eur_t"].abs().max() <= 0.006
    assert (rec["volume_diff_t"] == 0).all()


def test_asof_uses_only_auctions_before_the_delivery_day():
    a = pd.DataFrame({"auction_date": pd.to_datetime(["2025-01-10", "2025-01-17"]), "price_eur_t": [70.0, 80.0]})
    out = eua_asof_daily(a, pd.to_datetime(["2025-01-10", "2025-01-11", "2025-01-17", "2025-01-18"]))
    assert np.isnan(out["eua_auction_asof_eur_t"].iloc[0])  # auction day itself is not known for same-day delivery
    assert out["eua_auction_asof_eur_t"].iloc[1:].tolist() == [70.0, 70.0, 80.0]


def test_panel_auction_eua_has_no_lookahead_and_varies_in_2025():
    df = build_panel()
    assert df["eua_auction_asof_eur_t"].notna().all()
    lag = pd.to_datetime(df["date"].astype(str)) - pd.to_datetime(df["eua_auction_source_date"])
    assert (lag >= pd.Timedelta(days=1)).all()
    y25 = df[df["year"] == 2025]["eua_auction_asof_eur_t"]
    assert y25.nunique() > 40 and y25.max() - y25.min() > 20
    surplus = df["marginal"] == "surplus"
    assert np.allclose(df.loc[surplus, "m0_eua_auction_adjusted"], df.loc[surplus, "M0_stack"])


def test_ols_hac_matches_ols_point_estimates_and_dm_sign():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = 1.0 + X @ np.array([2.0, -0.5]) + rng.normal(scale=0.1, size=300)
    r = ols_hac(y, X, lag=5)
    beta = np.linalg.lstsq(np.column_stack([np.ones(300), X]), y, rcond=None)[0]
    assert np.allclose(r["beta"], beta)
    assert (r["se"] > 0).all()
    better = np.abs(rng.normal(size=300))
    dm = diebold_mariano(better, better + 0.5 + rng.normal(scale=0.1, size=300))
    assert dm["mean_loss_diff"] == pytest.approx(-0.5, abs=0.03)
    assert dm["dm_stat"] < 0 and dm["p_value"] < 1e-6
