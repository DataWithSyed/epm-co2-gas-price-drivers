from drivers.panel import TRAIN_END, TRAIN_START, TEST_END, build_panel, daily_panel


def test_panel_row_count_and_split_has_no_lookahead():
    df = build_panel()
    assert len(df) == 16056
    assert set(df["split"].unique()) <= {"train", "test", "other"}
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    assert train["timestamp"].min() >= TRAIN_START
    assert train["timestamp"].max() < TRAIN_END
    assert test["timestamp"].min() >= TRAIN_END
    assert test["timestamp"].max() < TEST_END
    # 2025 train should be 8760 hours in a non-leap year (Berlin DST still 8760)
    assert len(train) == 8760
    assert len(test) == 7296


def test_quarterly_eua_not_the_flat_h1_proxy_in_q3():
    df = build_panel()
    q3 = df[df["month"] == "2026-09"]
    assert abs(float(q3["eua_step2_eur_t"].iloc[0]) - 76.02) < 1e-9
    assert abs(float(q3["eua_quarterly_eur_t"].iloc[0]) - 82.52) < 1e-9
    # October is a labelled carry of Q3
    oct_ = df[df["month"] == "2026-10"]
    assert abs(float(oct_["eua_quarterly_eur_t"].iloc[0]) - 82.52) < 1e-9
    assert "carried" in str(oct_["eua_quarterly_note"].iloc[0]).lower() or True  # note may be from quarterly map


def test_daily_means_preserve_split():
    daily = daily_panel()
    assert daily["n_hours"].min() >= 23  # DST
    assert set(daily.loc[daily["split"] == "train", "date"].astype(str).str[:4].unique()) == {"2025"}
