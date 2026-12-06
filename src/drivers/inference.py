"""Small inference helpers: Newey-West HAC standard errors and Diebold-Mariano tests."""
from __future__ import annotations

from math import erf, sqrt

import numpy as np


def _norm_sf(z: float) -> float:
    return 0.5 * (1.0 - erf(z / sqrt(2.0)))


def newey_west_lrv(u: np.ndarray, lag: int) -> float:
    """Bartlett-kernel long-run variance of a mean-zero series."""
    u = np.asarray(u, dtype=float)
    n = len(u)
    v = float(u @ u) / n
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        v += 2.0 * w * float(u[k:] @ u[:-k]) / n
    return v


def ols_hac(y: np.ndarray, X: np.ndarray, lag: int = 7) -> dict:
    """OLS with an intercept and Newey-West (Bartlett) HAC covariance."""
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, dtype=float)])
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    xe = X * e[:, None]
    s = xe.T @ xe
    for j in range(1, min(lag, n - 1) + 1):
        w = 1.0 - j / (lag + 1.0)
        g = xe[j:].T @ xe[:-j]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.diag(cov))
    return {"beta": beta, "se": se, "t": beta / se, "n": n, "resid": e}


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 7) -> dict:
    """DM test on d = loss_a - loss_b (negative mean = A better), HLN small-sample factor.

    Two-sided p-value from the normal approximation after the Harvey-Leybourne-Newbold
    correction with forecast horizon h = 1 (lag only sets the HAC bandwidth).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    mean = float(d.mean())
    lrv = newey_west_lrv(d - mean, lag)
    stat = mean / sqrt(lrv / n) if lrv > 0 else float("nan")
    h = 1
    hln = sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat_hln = stat * hln
    p = 2.0 * _norm_sf(abs(stat_hln))
    return {"mean_loss_diff": mean, "dm_stat": float(stat_hln), "p_value": float(p), "n": n, "nw_lag": lag}
