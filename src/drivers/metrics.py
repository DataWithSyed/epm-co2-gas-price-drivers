from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    err = p - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    if y.std(ddof=0) == 0 or p.std(ddof=0) == 0:
        corr = float("nan")
        r2 = float("nan")
    else:
        corr = float(np.corrcoef(y, p)[0, 1])
        ss_res = float(np.sum((y - p) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot else float("nan")
    return {
        "n": int(y.size),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "corr": corr,
        "r2": r2,
    }


def metrics_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
