#!/usr/bin/env python3
"""v0.2: re-run the attribution with official per-auction DEHSt EUA prices.

Uses data/reference/eua_dehst_auctions.csv (written by fetch_dehst_auctions.py);
no network needed. Writes results/auction_eua/ and figures/04_auction_eua.png.
v0.1 outputs (run_attribution.py) are not touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drivers.carbon import EF_T_PER_MWH_TH, MID_ETA, FUEL_OF  # noqa: E402
from drivers.dehst import reconcile_monthly  # noqa: E402
from drivers.inference import diebold_mariano, ols_hac  # noqa: E402
from drivers.metrics import regression_metrics  # noqa: E402
from drivers.models import ols_fit_predict, shapley_owen_r2  # noqa: E402
from drivers.panel import build_panel, daily_panel, load_auctions, load_official_monthly  # noqa: E402
from drivers.paths import FIGURES, RESULTS  # noqa: E402

OUT = RESULTS / "auction_eua"
BASE = ["gas_eur_mwh_th", "coal_eur_mwh_th", "residual_load_mw"]
EUA_VARIANTS = {
    "quarterly_v01": "eua_quarterly_eur_t",
    "auction_asof": "eua_auction_asof_eur_t",
    "monthly_official_expost": "eua_monthly_official_eur_t",
}


def js(o):
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def drop(r):
    return {k: v for k, v in r.items() if k not in {"pred_test", "y_test", "test_index"}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    auctions = load_auctions()
    monthly = load_official_monthly()
    m_str = monthly.assign(month=monthly["month"].astype(str))
    rec = reconcile_monthly(auctions, m_str[m_str["month"].isin(auctions["auction_date"].dt.strftime("%Y-%m"))])
    rec.to_csv(OUT / "monthly_reconciliation.csv", index=False)

    hourly = build_panel()
    daily = daily_panel(hourly)
    tr_d, te_d = daily[daily["split"] == "train"], daily[daily["split"] == "test"]
    tr_h, te_h = hourly[hourly["split"] == "train"], hourly[hourly["split"] == "test"]

    y25 = auctions[auctions["auction_date"].dt.year == 2025]
    y26 = auctions[auctions["auction_date"].dt.year == 2026]
    data = {
        "n_auctions": int(len(auctions)),
        "first_auction": str(auctions["auction_date"].min().date()),
        "last_auction": str(auctions["auction_date"].max().date()),
        "n_2025": int(len(y25)),
        "n_2026_jan_oct": int(len(y26)),
        "price_2025_min_max": [float(y25["price_eur_t"].min()), float(y25["price_eur_t"].max())],
        "price_2026_min_max": [float(y26["price_eur_t"].min()), float(y26["price_eur_t"].max())],
        "vwap_2025_recomputed": float(y25["revenue_eur"].sum() / y25["volume_t"].sum()),
        "vwap_2026_jan_oct_recomputed": float(y26["revenue_eur"].sum() / y26["volume_t"].sum()),
        "max_abs_monthly_reconciliation_diff": float(rec["diff_eur_t"].abs().max()),
        "oct_2026_official_monthly": float(monthly.loc[monthly["month"].astype(str) == "2026-10", "reported_price_eur_t"].iloc[0]),
        "oct_2026_v01_carried_proxy": 82.52,
        "asof_daily_std_2025": float(tr_d["eua_auction_asof_eur_t"].std()),
        "asof_daily_std_2026": float(te_d["eua_auction_asof_eur_t"].std()),
        "asof_rule": "latest auction with auction_date <= delivery date - 1 day (EEX ~11:00 CET, SDAC gate 12:00 CET D-1)",
    }

    # 1) Shapley-Owen R2 (daily), EUA variants
    shap = {}
    for name, col in EUA_VARIANTS.items():
        f = ["gas_eur_mwh_th", "coal_eur_mwh_th", col, "residual_load_mw"]
        shap[name] = {
            "train_2025": shapley_owen_r2(tr_d, f),
            "test_2026_insample": shapley_owen_r2(te_d, f),
            "full_insample": shapley_owen_r2(daily[daily["split"].isin(["train", "test"])], f),
        }

    # 2) Out-of-sample OLS (fit 2025, test 2026-01..10)
    oos, preds_d, preds_h = {}, {}, {}
    for name, col in EUA_VARIANTS.items():
        f = BASE[:2] + [col] + BASE[2:]
        rd = ols_fit_predict(tr_d, te_d, f)
        rh = ols_fit_predict(tr_h, te_h, f)
        oos[f"daily_{name}"] = drop(rd)
        oos[f"hourly_{name}"] = drop(rh)
        preds_d[name] = pd.Series(rd["pred_test"], index=rd["test_index"])
        preds_h[name] = pd.Series(rh["pred_test"], index=rh["test_index"])
    rd = ols_fit_predict(tr_d, te_d, BASE)
    oos["daily_no_eua"] = drop(rd)
    preds_d["no_eua"] = pd.Series(rd["pred_test"], index=rd["test_index"])

    # 3) DM tests on daily absolute errors (NW lag 7, HLN)
    y_d = te_d["da_price_eur_mwh"]
    dm = {}
    ae = {k: (y_d - v.reindex(y_d.index)).abs() for k, v in preds_d.items()}
    dm["daily_auction_vs_quarterly"] = diebold_mariano(ae["auction_asof"].to_numpy(), ae["quarterly_v01"].to_numpy())
    dm["daily_auction_vs_no_eua"] = diebold_mariano(ae["auction_asof"].to_numpy(), ae["no_eua"].to_numpy())
    te_h2 = te_h.copy()
    for k in ("auction_asof", "quarterly_v01"):
        te_h2[f"ae_{k}"] = (te_h2["da_price_eur_mwh"] - preds_h[k].reindex(te_h2.index)).abs()
    te_h2["ae_m0"] = (te_h2["da_price_eur_mwh"] - te_h2["M0_stack"]).abs()
    te_h2["ae_m0q"] = (te_h2["da_price_eur_mwh"] - te_h2["m0_eua_adjusted"]).abs()
    te_h2["ae_m0a"] = (te_h2["da_price_eur_mwh"] - te_h2["m0_eua_auction_adjusted"]).abs()
    dl = te_h2.groupby("date")[["ae_auction_asof", "ae_quarterly_v01", "ae_m0", "ae_m0q", "ae_m0a"]].mean()
    dm["hourly_auction_vs_quarterly_daily_mae"] = diebold_mariano(dl["ae_auction_asof"], dl["ae_quarterly_v01"])
    dm["m0_auction_adj_vs_m0"] = diebold_mariano(dl["ae_m0a"], dl["ae_m0"])
    dm["m0_auction_adj_vs_m0_quarterly_adj"] = diebold_mariano(dl["ae_m0a"], dl["ae_m0q"])

    # 4) Identification: EUA coefficient (EUR/MWh per EUR/t = implied tCO2/MWh) with HAC SE
    phys = {k: EF_T_PER_MWH_TH[FUEL_OF[k]] / MID_ETA[k] for k in MID_ETA}
    ident = {}
    for label, part in {"train_2025": tr_d, "test_2026_insample": te_d,
                        "full_insample": daily[daily["split"].isin(["train", "test"])]}.items():
        f = BASE[:2] + ["eua_auction_asof_eur_t"] + BASE[2:]
        clean = part[f + ["da_price_eur_mwh"]].dropna()
        r = ols_hac(clean["da_price_eur_mwh"].to_numpy(), clean[f].to_numpy(), lag=7)
        ident[label] = {
            "n": r["n"],
            "coef": dict(zip(["intercept"] + f, r["beta"].tolist())),
            "se_nw7": dict(zip(["intercept"] + f, r["se"].tolist())),
            "eua_ci95": [float(r["beta"][3] - 1.96 * r["se"][3]), float(r["beta"][3] + 1.96 * r["se"][3])],
        }
    ident["physical_intensity_t_per_mwh_e"] = phys

    # 5) M0 carbon adjustment with as-of auction EUA
    def m0_block(part):
        y = part["da_price_eur_mwh"]
        return {
            "n": int(len(part)),
            "da_mean": float(y.mean()),
            "m0": regression_metrics(y, part["M0_stack"]),
            "m0_quarterly_adj": regression_metrics(y, part["m0_eua_adjusted"]),
            "m0_auction_adj": regression_metrics(y, part["m0_eua_auction_adjusted"]),
            "mean_shift_auction_eur_mwh": float((part["m0_eua_auction_adjusted"] - part["M0_stack"]).mean()),
        }

    h2 = hourly[hourly["is_h2_2026"]]
    m0 = {"train_2025": m0_block(tr_h), "test_2026": m0_block(te_h), "h2_2026_jun_oct": m0_block(h2)}
    b0 = m0["h2_2026_jun_oct"]["m0"]["bias"]
    for k in ("m0_quarterly_adj", "m0_auction_adj"):
        b = m0["h2_2026_jun_oct"][k]["bias"]
        m0["h2_2026_jun_oct"][f"{k}_bias_closed_share"] = float((b - b0) / abs(b0))

    rows = []
    for month, p in hourly[hourly["split"].isin(["train", "test"])].groupby(hourly["month"].astype(str)):
        y = p["da_price_eur_mwh"]
        rows.append({
            "month": month,
            "eua_step2": float(p["eua_step2_eur_t"].mean()),
            "eua_quarterly": float(p["eua_quarterly_eur_t"].mean()),
            "eua_auction_asof_mean": float(p["eua_auction_asof_eur_t"].mean()),
            "eua_monthly_official": float(p["eua_monthly_official_eur_t"].mean()),
            "m0_bias": float((p["M0_stack"] - y).mean()),
            "m0_quarterly_adj_bias": float((p["m0_eua_adjusted"] - y).mean()),
            "m0_auction_adj_bias": float((p["m0_eua_auction_adjusted"] - y).mean()),
            "m0_mae": float((p["M0_stack"] - y).abs().mean()),
            "m0_auction_adj_mae": float((p["m0_eua_auction_adjusted"] - y).abs().mean()),
        })
    by_month = pd.DataFrame(rows)
    by_month.to_csv(OUT / "by_month.csv", index=False)

    metrics_rows = []
    for k, v in oos.items():
        metrics_rows.append({"model": k, **{f"test_{m}": v["test"][m] for m in v["test"]},
                             **{f"train_{m}": v["train"][m] for m in v["train"]}})
    pd.DataFrame(metrics_rows).to_csv(OUT / "metrics.csv", index=False)

    summary = {"data": data, "shapley_owen_r2_daily": shap, "oos_ols": oos, "diebold_mariano": dm,
               "eua_coefficient_identification": ident, "m0_carbon_adjustment": m0}
    (OUT / "summary.json").write_text(json.dumps(js(summary), indent=2))

    # Figure
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2))
    ax = axes[0]
    ax.step(auctions["auction_date"], auctions["price_eur_t"], where="post", color="#222222", lw=1.0,
            label="German auction clearing price (DEHSt, per auction)")
    dd = daily.copy()
    dd["day"] = pd.to_datetime(dd["date"])
    ax.plot(dd["day"], dd["eua_quarterly_eur_t"], color="#F2A93B", lw=1.4, label="v0.1 quarterly / annual VWAP")
    ax.plot(dd["day"], dd["eua_step2_eur_t"], color="#4C78A8", lw=1.0, ls="--", label="step-2 proxy in M0")
    ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-01"))
    ax.set_ylabel("EUR/t")
    ax.set_title("EUA inputs: 2025 was not flat once per-auction prices are used")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    x = np.arange(len(by_month))
    w = 0.28
    ax.bar(x - w, by_month["m0_bias"], w, color="#4C78A8", label="M0")
    ax.bar(x, by_month["m0_quarterly_adj_bias"], w, color="#F2A93B", label="M0 + quarterly EUA (v0.1)")
    ax.bar(x + w, by_month["m0_auction_adj_bias"], w, color="#59A14F", label="M0 + as-of auction EUA (v0.2)")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(by_month["month"], rotation=90, fontsize=7)
    ax.set_ylabel("Mean bias, EUR/MWh (model - realised)")
    ax.set_title("Monthly M0 bias with first-order carbon updates")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_auction_eua.png", dpi=140)

    print(json.dumps(js({"data": data,
                         "shap_train_2025": {k: v["train_2025"] for k, v in shap.items()},
                         "shap_2026": {k: v["test_2026_insample"]["shapley"] for k, v in shap.items()},
                         "oos": {k: v["test"] for k, v in oos.items()},
                         "coef": {k: v["coefficients"] for k, v in oos.items() if k.startswith("daily")},
                         "dm": dm, "ident": ident, "m0": m0}), indent=1))
    print(by_month.round(2).to_string())


if __name__ == "__main__":
    main()
