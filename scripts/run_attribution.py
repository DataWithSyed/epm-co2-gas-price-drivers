#!/usr/bin/env python3
"""Fit attribution models, write results and figures. No network access required."""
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

from drivers.metrics import regression_metrics
from drivers.models import DAILY_DRIVERS, hgb_fit_predict, ols_fit_predict, shapley_owen_r2
from drivers.panel import build_panel, daily_panel
from drivers.paths import FIGURES, RESULTS


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return str(obj)
    return obj


def _drop_preds(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in {"pred_test", "y_test", "test_index"}}


def month_table(hourly: pd.DataFrame) -> pd.DataFrame:
    g = hourly.groupby(hourly["month"].astype(str))
    rows = []
    for month, part in g:
        row = {
            "month": month,
            "n": int(len(part)),
            "da_mean": float(part["da_price_eur_mwh"].mean()),
            "m0_mean": float(part["M0_stack"].mean()),
            "m0_adj_mean": float(part["m0_eua_adjusted"].mean()),
            "m0_bias": float((part["M0_stack"] - part["da_price_eur_mwh"]).mean()),
            "m0_adj_bias": float((part["m0_eua_adjusted"] - part["da_price_eur_mwh"]).mean()),
            "m0_mae": float((part["da_price_eur_mwh"] - part["M0_stack"]).abs().mean()),
            "m0_adj_mae": float((part["da_price_eur_mwh"] - part["m0_eua_adjusted"]).abs().mean()),
            "gas_eur_mwh_th": float(part["gas_eur_mwh_th"].mean()),
            "eua_step2": float(part["eua_step2_eur_t"].mean()),
            "eua_quarterly": float(part["eua_quarterly_eur_t"].mean()),
            "residual_load_mean": float(part["residual_load_mw"].mean()),
            "evening_share": float(part["evening"].mean()),
            "utilisation_mean": float(part["utilisation"].mean()),
        }
        # how much of the (negative) M0 bias the carbon adjustment closes
        if row["m0_bias"] < 0:
            closed = row["m0_adj_bias"] - row["m0_bias"]  # less negative = positive close
            row["bias_closed_eur"] = float(closed)
            row["bias_closed_share"] = float(closed / abs(row["m0_bias"])) if row["m0_bias"] else float("nan")
        else:
            row["bias_closed_eur"] = float(row["m0_bias"] - row["m0_adj_bias"])
            row["bias_closed_share"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_daily(daily: pd.DataFrame, ols_daily_pred: pd.Series, hgb_daily_pred: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    d = daily.copy()
    d["day"] = pd.to_datetime(d["date"])
    ax.plot(d["day"], d["da_price_eur_mwh"], color="#222222", lw=1.0, label="Realised DA")
    ax.plot(d["day"], d["M0_stack"], color="#4C78A8", lw=1.0, alpha=0.9, label="M0 stack (step 2)")
    ax.plot(d["day"], d["m0_eua_adjusted"], color="#F2A93B", lw=1.0, alpha=0.9, label="M0 + quarterly EUA adjust")
    # overlay OOS preds on test days only
    test = d[d["split"] == "test"].copy()
    if len(ols_daily_pred):
        ax.plot(test["day"], ols_daily_pred.reindex(test.index), color="#59A14F", lw=0.9, label="OLS drivers (OOS)")
    if len(hgb_daily_pred):
        ax.plot(test["day"], hgb_daily_pred.reindex(test.index), color="#E15759", lw=0.8, ls="--", label="HGB (OOS)")
    ax.axvline(pd.Timestamp("2026-01-01"), color="#999999", ls=":", lw=0.8)
    ax.axvline(pd.Timestamp("2026-06-01"), color="#999999", ls="--", lw=0.8)
    ax.set_ylabel("€/MWh")
    ax.set_title("Daily-mean DE-LU day-ahead price vs stack and statistical drivers")
    ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_daily_price_drivers.png", dpi=120)
    plt.close(fig)


def plot_shapley(shap_2025: dict, shap_2026: dict) -> None:
    labels = {
        "gas_eur_mwh_th": "Gas (Pink Sheet)",
        "coal_eur_mwh_th": "Coal (Pink Sheet)",
        "eua_quarterly_eur_t": "EUA (DEHSt quarterly)",
        "residual_load_mw": "Residual load",
    }
    feats = shap_2025["features"]
    x = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    w = 0.38
    ax.bar(x - w / 2, [shap_2025["shapley"][f] for f in feats], w, color="#4C78A8",
           label=f"2025 train (R²={shap_2025['r2']:.2f})")
    ax.bar(x + w / 2, [shap_2026["shapley"][f] for f in feats], w, color="#F2A93B",
           label=f"2026 test, in-sample (R²={shap_2026['r2']:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[f] for f in feats], rotation=15, ha="right")
    ax.set_ylabel("Shapley-Owen share of OLS R²")
    ax.set_title("Daily-mean variance attribution (OLS). 2025 EUA is flat, so its share is zero.")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_shapley_attribution.png", dpi=120)
    plt.close(fig)


def plot_monthly_bias(by_month: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    x = np.arange(len(by_month))
    ax.bar(x - 0.2, by_month["m0_bias"], 0.4, color="#4C78A8", label="M0 bias (model − realised)")
    ax.bar(x + 0.2, by_month["m0_adj_bias"], 0.4, color="#F2A93B", label="After quarterly EUA adjust")
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(by_month["month"], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("€/MWh")
    ax.set_title("Monthly stack bias, and how much official quarterly EUA closes")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_monthly_stack_bias.png", dpi=120)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    hourly = build_panel()
    daily = daily_panel(hourly)
    train_h = hourly[hourly["split"] == "train"].copy()
    test_h = hourly[hourly["split"] == "test"].copy()
    train_d = daily[daily["split"] == "train"].copy()
    test_d = daily[daily["split"] == "test"].copy()
    h2 = hourly[hourly["is_h2_2026"]].copy()
    h1_2026 = hourly[(hourly["split"] == "test") & (~hourly["is_h2_2026"])].copy()

    # --- attribution on the 2025 train window (descriptive, in-sample) ---
    shap_daily = shapley_owen_r2(train_d, DAILY_DRIVERS)
    shap_hourly = shapley_owen_r2(train_h, DAILY_DRIVERS)

    shap_daily_2026 = shapley_owen_r2(test_d, DAILY_DRIVERS)  # descriptive: EUA actually varies in 2026
    shap_daily_full = shapley_owen_r2(daily[daily["split"].isin(["train", "test"])], DAILY_DRIVERS)

    def _marginal_shares(part: pd.DataFrame) -> dict[str, float]:
        s = part["marginal"].astype(str).str.replace(r"_mustrun$", "", regex=True)
        return {k: float(v) for k, v in s.value_counts(normalize=True).items()}

    marginal_shares = {
        "train_2025": _marginal_shares(train_h),
        "h1_2026": _marginal_shares(h1_2026),
        "h2_2026": _marginal_shares(h2),
    }

    # --- out-of-sample predictive models ---
    specs_daily = {
        "mean_baseline": None,
        "ols_residual_load": ["residual_load_mw"],
        "ols_fuels_eua": ["gas_eur_mwh_th", "coal_eur_mwh_th", "eua_quarterly_eur_t"],
        "ols_drivers": DAILY_DRIVERS,
        "ols_m0": ["M0_stack"],
        "ols_m0_eua_adjusted": ["m0_eua_adjusted"],
        "ols_m0_plus_gap_evening": ["M0_stack", "eua_gap_quarterly", "evening", "residual_load_mw"],
    }
    daily_models = {}
    for name, feats in specs_daily.items():
        if name == "mean_baseline":
            mu = float(train_d["da_price_eur_mwh"].mean())
            daily_models[name] = {
                "train": regression_metrics(train_d["da_price_eur_mwh"], np.full(len(train_d), mu)),
                "test": regression_metrics(test_d["da_price_eur_mwh"], np.full(len(test_d), mu)),
                "mean": mu,
            }
        else:
            daily_models[name] = _drop_preds(ols_fit_predict(train_d, test_d, feats))

    hgb_daily = hgb_fit_predict(train_d, test_d, DAILY_DRIVERS + ["M0_stack"])
    daily_models["hgb_drivers_m0"] = _drop_preds(hgb_daily)

    # hourly
    hourly_models = {
        "ols_m0": _drop_preds(ols_fit_predict(train_h, test_h, ["M0_stack"])),
        "ols_m0_eua_adjusted": _drop_preds(ols_fit_predict(train_h, test_h, ["m0_eua_adjusted"])),
        "ols_drivers": _drop_preds(ols_fit_predict(train_h, test_h, DAILY_DRIVERS)),
        "ols_m0_plus_gap_evening": _drop_preds(
            ols_fit_predict(train_h, test_h, ["M0_stack", "eua_gap_quarterly", "evening", "residual_load_mw"])
        ),
    }
    hgb_hourly = hgb_fit_predict(
        train_h,
        test_h,
        DAILY_DRIVERS + ["M0_stack", "hour", "evening", "utilisation"],
    )
    hourly_models["hgb_drivers_m0"] = _drop_preds(hgb_hourly)

    # raw M0 and adjusted M0 as price forecasts (no statistical fit)
    hourly_models["m0_uncalibrated"] = {
        "train": regression_metrics(train_h["da_price_eur_mwh"], train_h["M0_stack"]),
        "test": regression_metrics(test_h["da_price_eur_mwh"], test_h["M0_stack"]),
    }
    hourly_models["m0_eua_adjusted_uncalibrated"] = {
        "train": regression_metrics(train_h["da_price_eur_mwh"], train_h["m0_eua_adjusted"]),
        "test": regression_metrics(test_h["da_price_eur_mwh"], test_h["m0_eua_adjusted"]),
    }

    by_month = month_table(hourly)
    by_month.to_csv(RESULTS / "by_month.csv", index=False)

    # H2 diagnosis (Jun–Oct 2026). The H2-only coefficient fit is labelled in-sample.
    h2_fit = ols_fit_predict(h2, h2, ["residual_load_mw", "gas_eur_mwh_th", "eua_quarterly_eur_t"])
    h1_fit = ols_fit_predict(h1_2026, h1_2026, ["residual_load_mw", "gas_eur_mwh_th", "eua_quarterly_eur_t"])
    train_load = ols_fit_predict(train_h, train_h, ["residual_load_mw"])

    h2_summary = {
        "window": "2026-06-01 to 2026-10-31 (in-sample diagnosis, not a test score)",
        "n_hours": int(len(h2)),
        "da_mean": float(h2["da_price_eur_mwh"].mean()),
        "m0_mean": float(h2["M0_stack"].mean()),
        "m0_adj_mean": float(h2["m0_eua_adjusted"].mean()),
        "m0_bias": float((h2["M0_stack"] - h2["da_price_eur_mwh"]).mean()),
        "m0_adj_bias": float((h2["m0_eua_adjusted"] - h2["da_price_eur_mwh"]).mean()),
        "m0_mae": float((h2["da_price_eur_mwh"] - h2["M0_stack"]).abs().mean()),
        "m0_adj_mae": float((h2["da_price_eur_mwh"] - h2["m0_eua_adjusted"]).abs().mean()),
        "bias_closed_eur": float(
            (h2["m0_eua_adjusted"] - h2["da_price_eur_mwh"]).mean()
            - (h2["M0_stack"] - h2["da_price_eur_mwh"]).mean()
        ),
        "eua_step2_mean": float(h2["eua_step2_eur_t"].mean()),
        "eua_quarterly_mean": float(h2["eua_quarterly_eur_t"].mean()),
        "gas_eur_mwh_th_mean": float(h2["gas_eur_mwh_th"].mean()),
        "residual_load_mean": float(h2["residual_load_mw"].mean()),
        "utilisation_mean": float(h2["utilisation"].mean()),
        "h1_2026": {
            "n_hours": int(len(h1_2026)),
            "da_mean": float(h1_2026["da_price_eur_mwh"].mean()),
            "m0_bias": float((h1_2026["M0_stack"] - h1_2026["da_price_eur_mwh"]).mean()),
            "residual_load_mean": float(h1_2026["residual_load_mw"].mean()),
            "utilisation_mean": float(h1_2026["utilisation"].mean()),
            "gas_eur_mwh_th_mean": float(h1_2026["gas_eur_mwh_th"].mean()),
            "eua_quarterly_mean": float(h1_2026["eua_quarterly_eur_t"].mean()),
        },
        "residual_load_slope_eur_per_gw": {
            "train_2025": float(train_load["coefficients"]["residual_load_mw"] * 1000),
            "h1_2026_insample": float(
                ols_fit_predict(h1_2026, h1_2026, ["residual_load_mw"])["coefficients"]["residual_load_mw"] * 1000
            ),
            "h2_2026_insample": float(
                ols_fit_predict(h2, h2, ["residual_load_mw"])["coefficients"]["residual_load_mw"] * 1000
            ),
        },
        "h1_insample_ols_coefficients": _drop_preds(h1_fit)["coefficients"],
        "h2_insample_ols_coefficients": _drop_preds(h2_fit)["coefficients"],
        "marginal_tech_shares": marginal_shares,
        "note_h1_multivariate_eua": "H1 2026 EUA barely moves (75.95 vs 76.12); the multivariate EUA coefficient is not identified and is not a result.",
    }
    # share of H2 bias closed by EUA adjust
    if h2_summary["m0_bias"] < 0:
        h2_summary["bias_closed_share"] = float(
            h2_summary["bias_closed_eur"] / abs(h2_summary["m0_bias"])
        )

    # predictions for the daily plot
    ols_d = ols_fit_predict(train_d, test_d, DAILY_DRIVERS)
    ols_pred = pd.Series(ols_d["pred_test"], index=ols_d["test_index"])
    hgb_pred = pd.Series(hgb_daily["pred_test"], index=hgb_daily["test_index"])
    plot_daily(daily, ols_pred, hgb_pred)
    plot_shapley(shap_daily, shap_daily_2026)
    plot_monthly_bias(by_month)

    summary = {
        "windows": {
            "train": "2025-01-01 to 2025-12-31 Europe/Berlin",
            "test": "2026-01-01 to 2026-10-31 Europe/Berlin",
            "h2_diagnosis": "2026-06-01 to 2026-10-31",
            "n_hourly_total": int(len(hourly)),
            "n_hourly_train": int(len(train_h)),
            "n_hourly_test": int(len(test_h)),
            "n_daily_train": int(len(train_d)),
            "n_daily_test": int(len(test_d)),
        },
        "sources": {
            "panel": "epm-merit-order-model processed panel + M0 (Energy-Charts / SMARD CC BY 4.0)",
            "fuels": "World Bank Pink Sheet monthly (CC BY 4.0), already in the step-2 pipeline",
            "eua_step2": "DEHSt H1-2026 auction VWAP 76.02 €/t carried through 2026 (step 2)",
            "eua_quarterly": "Official DEHSt quarterly auction VWAPs (Q1 75.95, Q2 76.12, Q3 82.52; Oct carried)",
            "daily_fuel_or_eua_futures": "Not used: no licence-clean public daily TTF / API2 / EUA futures source was included. Energy-Charts has no commodity endpoints.",
        },
        "shapley_owen_r2": {
            "train_2025_daily": shap_daily,
            "train_2025_hourly": shap_hourly,
            "test_2026_daily_insample": shap_daily_2026,
            "full_sample_daily_insample": shap_daily_full,
        },
        "daily_models": daily_models,
        "hourly_models": hourly_models,
        "h2_2026_underpricing": h2_summary,
        "paper_trading_or_orders": False,
        "notes": [
            "Shapley-Owen values are in-sample on 2025 and sum to the OLS R² of the four drivers.",
            "Hourly fuels and EUA are stepwise monthly/quarterly, so hourly R² is dominated by residual load.",
            "The M0 EUA adjustment is a first-order SRMC correction (ASSUMED mid-band efficiencies), not a re-cleared stack.",
            "H2 residual-load slopes are diagnostic in-sample fits, not out-of-sample claims.",
        ],
    }
    (RESULTS / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2))

    # flat metrics table
    rows = []
    for freq, bag in (("daily", daily_models), ("hourly", hourly_models)):
        for name, res in bag.items():
            for split in ("train", "test"):
                if split not in res:
                    continue
                row = {"freq": freq, "model": name, "split": split}
                row.update(res[split])
                rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "metrics.csv", index=False)
    print("Wrote", RESULTS / "summary.json")
    print("Daily Shapley R²", round(shap_daily["r2"], 3), shap_daily["shapley"])
    print("Hourly test M0 MAE", hourly_models["m0_uncalibrated"]["test"]["mae"])
    print("H2 M0 bias", h2_summary["m0_bias"], "adj", h2_summary["m0_adj_bias"])


if __name__ == "__main__":
    main()
