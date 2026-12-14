"""Figures for the README and results notebook."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C

ACTUAL, MODEL = "#2b2b2b", "#2a6fdb"


def _save(fig, name, suffix):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}{suffix}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def forecast_plot(df, fc, suffix=""):
    """XGBoost 1h forecasts vs actuals, one week of the test period."""
    week = slice("2025-03-01", "2025-03-07 23:00")
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for ax, (col, label, prefix) in zip(axes, [("Solar", "Solar", "Solar"),
                                               ("Wind_onshore", "Wind onshore", "Wind"),
                                               ("load_MW", "Load", "load")]):
        actual = df[f"{prefix}_t1"].loc[week] / 1000
        pred = fc[(col, "1h")].loc[week] / 1000
        ax.plot(actual.index, actual, color=ACTUAL, lw=1.6, label="Actual")
        ax.plot(pred.index, pred, color=MODEL, lw=1.3, ls="--", label="XGBoost, 1 h ahead")
        ax.set_ylabel(f"{label} (GW)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper right", ncol=2)
    axes[0].set_title("Generation and load forecasts, test week 1-7 March 2025", loc="left")
    _save(fig, "forecasts_1h_week", suffix)


def curtailment_plot(df, probs, suffix=""):
    """Predicted 1h curtailment probability vs the proxy flag (main README figure)."""
    p = probs[("1h", "XGBoost")]
    flag = df["curt_flag_t1"].reindex(p.index)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(flag.index, 0, flag, step="post", color="#f2b8a0", lw=0,
                    label="Curtailment hour (negative intraday price)")
    ax.plot(p.index, p, color=MODEL, lw=1.0, label="Predicted probability, 1 h ahead (XGBoost)")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Probability / flag")
    ax.set_title("Curtailment-risk forecast, test period 1 Jan - 16 Mar 2025", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "curtailment_risk_1h", suffix)


def scenario_plot(curves: pd.DataFrame, suffix=""):
    part = curves.loc["2025-03-10":]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for name in curves.columns:
        ax.plot(part.index, part[name], lw=2.0 if name == "Base" else 1.0, label=name,
                color=ACTUAL if name == "Base" else None)
    ax.set_ylabel("Predicted probability")
    ax.set_title("Curtailment probability by scenario, 10-16 March 2025", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    _save(fig, "scenarios", suffix)


def make_all(df, fc, probs, curves, suffix=""):
    forecast_plot(df, fc, suffix)
    curtailment_plot(df, probs, suffix)
    scenario_plot(curves, suffix)
