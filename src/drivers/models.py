"""OLS, Shapley-Owen R² attribution, and a light gradient-boosting benchmark."""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

from drivers.metrics import regression_metrics

DAILY_DRIVERS = [
    "gas_eur_mwh_th",
    "coal_eur_mwh_th",
    "eua_quarterly_eur_t",
    "residual_load_mw",
]


def _xy(df: pd.DataFrame, features: list[str], target: str = "da_price_eur_mwh"):
    cols = features + [target]
    clean = df[cols].dropna()
    X = clean[features].to_numpy(dtype=float)
    y = clean[target].to_numpy(dtype=float)
    return clean, X, y


def ols_fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str = "da_price_eur_mwh",
) -> dict:
    tr, Xtr, ytr = _xy(train, features, target)
    te, Xte, yte = _xy(test, features, target)
    model = LinearRegression()
    model.fit(Xtr, ytr)
    pred_tr = model.predict(Xtr)
    pred_te = model.predict(Xte)
    coefs = {"intercept": float(model.intercept_)}
    coefs.update({f: float(c) for f, c in zip(features, model.coef_)})
    return {
        "features": features,
        "coefficients": coefs,
        "train": regression_metrics(ytr, pred_tr),
        "test": regression_metrics(yte, pred_te),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "pred_test": pred_te,
        "y_test": yte,
        "test_index": te.index,
    }


def r_squared(y: np.ndarray, X: np.ndarray) -> float:
    if X.size == 0:
        return 0.0
    model = LinearRegression()
    model.fit(X, y)
    pred = model.predict(X)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 0.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot


def shapley_owen_r2(df: pd.DataFrame, features: list[str], target: str = "da_price_eur_mwh") -> dict:
    """Exact Shapley-Owen decomposition of OLS R² (all 2^p subsets)."""
    clean, X, y = _xy(df, features, target)
    p = len(features)
    r2_subset: dict[tuple[int, ...], float] = {(): 0.0}
    for k in range(1, p + 1):
        for subset in combinations(range(p), k):
            r2_subset[subset] = r_squared(y, X[:, list(subset)])
    phi = {}
    for j in range(p):
        total = 0.0
        others = [i for i in range(p) if i != j]
        for k in range(0, p):
            for subset in combinations(others, k):
                weight = factorial(k) * factorial(p - k - 1) / factorial(p)
                with_j = tuple(sorted(subset + (j,)))
                total += weight * (r2_subset[with_j] - r2_subset[subset])
        phi[features[j]] = float(total)
    full = r2_subset[tuple(range(p))]
    return {
        "r2": float(full),
        "shapley": phi,
        "shapley_sum": float(sum(phi.values())),
        "n": int(len(clean)),
        "features": features,
    }


def hgb_fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str = "da_price_eur_mwh",
    random_state: int = 0,
) -> dict:
    tr, Xtr, ytr = _xy(train, features, target)
    te, Xte, yte = _xy(test, features, target)
    model = HistGradientBoostingRegressor(
        max_depth=3,
        max_iter=200,
        learning_rate=0.06,
        l2_regularization=0.1,
        random_state=random_state,
    )
    model.fit(Xtr, ytr)
    pred_tr = model.predict(Xtr)
    pred_te = model.predict(Xte)
    perm = permutation_importance(
        model, Xte, yte, n_repeats=20, random_state=random_state, scoring="r2"
    )
    importance = {
        f: {"mean": float(m), "std": float(s)}
        for f, m, s in zip(features, perm.importances_mean, perm.importances_std)
    }
    return {
        "features": features,
        "train": regression_metrics(ytr, pred_tr),
        "test": regression_metrics(yte, pred_te),
        "permutation_importance_test": importance,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "pred_test": pred_te,
        "y_test": yte,
        "test_index": te.index,
    }
