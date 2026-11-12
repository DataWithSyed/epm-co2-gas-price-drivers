import pandas as pd

from drivers.paths import REFERENCE


def test_official_quarterly_vwaps_match_transcribed_dehst_figures():
    q = pd.read_csv(REFERENCE / "eua_dehst_quarterly.csv").set_index("period")
    assert abs(q.loc["2026Q1", "eua_eur_t"] - 75.95) < 1e-9
    assert abs(q.loc["2026Q2", "eua_eur_t"] - 76.12) < 1e-9
    assert abs(q.loc["2026Q3", "eua_eur_t"] - 82.52) < 1e-9
    assert "dehst.de" in q.loc["2026Q3", "source_url"]
    # October is explicitly a carry, not a new official monthly figure
    assert q.loc["2026Q3_carry_oct", "kind"] == "quarterly_vwap_carried"


def test_monthly_table_has_jan_sep_and_labelled_october():
    m = pd.read_csv(REFERENCE / "eua_dehst_monthly_2026.csv").set_index("month")
    assert abs(m.loc["2026-01", "eua_eur_t"] - 86.88) < 1e-9
    assert abs(m.loc["2026-09", "eua_eur_t"] - 84.95) < 1e-9
    assert m.loc["2026-10", "kind"] == "quarterly_vwap_carried"
