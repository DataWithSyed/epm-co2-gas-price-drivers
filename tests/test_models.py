import numpy as np
import pandas as pd

from drivers.models import ols_fit_predict, r_squared, shapley_owen_r2
from drivers.panel import daily_panel


def test_shapley_sums_to_r2_and_is_deterministic():
    daily = daily_panel()
    train = daily[daily["split"] == "train"]
    feats = ["gas_eur_mwh_th", "coal_eur_mwh_th", "eua_quarterly_eur_t", "residual_load_mw"]
    a = shapley_owen_r2(train, feats)
    b = shapley_owen_r2(train, feats)
    assert abs(a["shapley_sum"] - a["r2"]) < 1e-10
    assert a["shapley"] == b["shapley"]
    assert a["n"] == len(train)
    assert 0.3 < a["r2"] < 1.0


def test_ols_does_not_use_test_rows_in_fit():
    # Synthetic: train y = 2x, test is a different regime. Coefficients must stay 2, 0 intercept.
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "da_price_eur_mwh": [0.0, 2.0, 4.0, 6.0]})
    test = pd.DataFrame({"x": [10.0, 20.0], "da_price_eur_mwh": [100.0, 200.0]})
    res = ols_fit_predict(train, test, ["x"])
    assert abs(res["coefficients"]["x"] - 2.0) < 1e-9
    assert abs(res["coefficients"]["intercept"]) < 1e-9
    # Predictions on test follow the train fit, not the test y
    np.testing.assert_allclose(res["pred_test"], [20.0, 40.0])


def test_empty_design_r2_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    X = np.zeros((3, 0))
    assert r_squared(y, X) == 0.0
