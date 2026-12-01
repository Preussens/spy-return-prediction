#!/usr/bin/env python3
"""
Draws the README figures from saved outputs in results/ only (nothing is retrained):

  fig1_walkforward_skill.png   rank IC and balanced accuracy with 95% CIs (WF1, clean)
  fig2_equity_drawdown.png     equity curves and drawdowns vs buy-and-hold (BT1)
  fig3_fold_rank_ic.png        rank IC per model and test year (WF1, clean)
  fig4_feature_ablation.png    rank IC by feature group, with CIs (FA1)

Inputs (produce them first):
  scripts/walk_forward.py --tag WF1_relative   -> results/WF1_relative_seed42_{summary_clean,predictions}.csv
  scripts/backtest.py                           -> results/WF1_relative_seed42_backtest_clean_daily.csv
  scripts/feature_ablation.py --tag FA1         -> results/FA1_ablation_clean.csv

Style: the dataviz reference palette (light mode), categorical slots used in their
fixed order; hairline grid; text in ink colours, never in series colours.

Usage: uv run python scripts/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures"

# Reference palette (light mode)
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
INK, INK2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list("rank_ic", ["#ec4647", "#efefef", "#257de0"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})

CLEAN = "clean walk-forward test period 2010-01-04 → 2016-08-10 (1,662 trading days), seed 42"


def titles(fig, title: str, subtitle: str) -> None:
    fig.text(0.01, 1.0, title, ha="left", va="bottom", fontsize=12.5, fontweight="semibold", color=INK)
    fig.text(0.01, 0.985, subtitle, ha="left", va="top", fontsize=9, color=INK2)


def dot_ci(ax, labels, values, lo, hi, reference: float, reference_label: str) -> None:
    """Horizontal dot-and-whisker plot, first label at the top."""
    y = np.arange(len(labels))[::-1]
    ax.axvline(reference, color=INK2, lw=0.9, zorder=1)
    ax.hlines(y, lo, hi, color=SLOT[0], lw=1.8, zorder=2)
    ax.plot(values, y, "o", ms=5.5, color=SLOT[0], mec=SURFACE, mew=1.2, zorder=3)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.text(reference, y.max() + 0.75, reference_label, ha="center", va="bottom", fontsize=8, color=INK2,
            bbox={"boxstyle": "square,pad=0.25", "facecolor": SURFACE, "edgecolor": "none"}, zorder=4)
    ax.set_ylim(-0.7, y.max() + 1.2)


def fig1() -> None:
    s = pd.read_csv(RESULTS / "WF1_relative_seed42_summary_clean.csv").set_index("model")
    ret = ["Naive persistence", "Historical median (expanding)", "Rolling mean (252d)", "Linear Regression",
           "Ridge", "LightGBM", "LSTM", "Ensemble (0.7 LSTM/0.3 LR)"]
    clf = ["Logistic (unweighted)", "Logistic (balanced)", "LightGBM clf (unweighted)",
           "LightGBM clf (balanced)", "LSTM clf (balanced)", "Ridge", "LightGBM", "LSTM"]
    short = {"Historical median (expanding)": "Historical median", "Rolling mean (252d)": "Rolling mean (1y)",
             "Ensemble (0.7 LSTM/0.3 LR)": "Ensemble LSTM+LR", "Ridge": "Ridge", "LightGBM": "LightGBM",
             "LSTM": "LSTM"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"wspace": 0.55})
    dot_ci(a, [short.get(m, m) for m in ret], s.loc[ret, "rank_ic"], s.loc[ret, "rank_ic_lo"],
           s.loc[ret, "rank_ic_hi"], 0.0, "no skill")
    a.set_xlabel("Rank IC (Spearman, predicted vs realised next-day return)")
    a.set_title("Return forecasts", loc="left", fontsize=10, color=INK)
    clf_labels = [m if m not in ("Ridge", "LightGBM", "LSTM") else f"{m} (sign of forecast)" for m in clf]
    dot_ci(b, clf_labels, s.loc[clf, "bal_acc"], s.loc[clf, "bal_acc_lo"], s.loc[clf, "bal_acc_hi"],
           0.5, "no skill (any constant call)")
    b.set_xlabel("Balanced accuracy (mean of up-day and down-day hit rates)")
    b.set_title("Up/down calls", loc="left", fontsize=10, color=INK)
    titles(fig, "Rank ICs sit near zero (only Ridge's interval clears it, barely); no classifier beats a constant call",
           f"Point estimate and 95% moving-block bootstrap interval (20-day blocks); {CLEAN}")
    fig.savefig(OUT / "fig1_walkforward_skill.png")
    plt.close(fig)


def spread_labels(ends: dict, min_gap: float) -> dict:
    """Nudge end-of-line label positions apart vertically (keeps order)."""
    items = sorted(ends.items(), key=lambda kv: kv[1])
    pos = [v for _, v in items]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    return {k: p for (k, _), p in zip(items, pos)}


def fig2() -> None:
    d = pd.read_csv(RESULTS / "WF1_relative_seed42_backtest_clean_daily.csv", parse_dates=["Date"])
    series = ["Buy-and-hold", "LSTM", "Ridge", "LightGBM"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                               gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    ends = {}
    for i, name in enumerate(series):
        net = d[f"net::{name}"].to_numpy()
        eq = np.cumprod(1 + net)
        dd = eq / np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:] - 1
        a.plot(d["Date"], eq, color=SLOT[i], lw=1.6, label=name, zorder=3 if i == 0 else 2)
        b.plot(d["Date"], 100 * dd, color=SLOT[i], lw=1.3)
        ends[name] = eq[-1]
    for name, y in spread_labels(ends, 0.07).items():
        a.text(d["Date"].iloc[-1] + pd.Timedelta(days=25), y, f"{name}  {ends[name]:.2f}×",
               va="center", fontsize=8.5, color=INK)
    a.axhline(1.0, color=AXIS, lw=0.8, zorder=1)
    a.set_ylabel("Growth of $1 (net of costs)")
    a.legend(loc="upper left", ncols=4, fontsize=8.5, handlelength=1.6)
    b.set_ylabel("Drawdown (%)")
    b.axhline(0, color=AXIS, lw=0.8)
    a.set_xlim(d["Date"].iloc[0], d["Date"].iloc[-1] + pd.Timedelta(days=330))
    titles(fig, "Every model strategy ends below buy-and-hold after costs",
           "Long when the model predicts a positive return, else cash; signal at close, filled next open; "
           f"5 bps one-way costs; {CLEAN}")
    fig.savefig(OUT / "fig2_equity_drawdown.png")
    plt.close(fig)


def fig3() -> None:
    p = pd.read_csv(RESULTS / "WF1_relative_seed42_predictions.csv", parse_dates=["Date"])
    p = p[~p["contaminated"]]
    models = ["Linear Regression", "Ridge", "LightGBM", "LSTM", "Ensemble (0.7 LSTM/0.3 LR)"]
    years = sorted(p["fold"].unique())
    grid = np.array([[spearmanr(g[f"ret::{m}"], g["actual_return"])[0] for _, g in p.groupby("fold")]
                     for m in models])
    vmax = float(np.ceil(np.nanmax(np.abs(grid)) * 20) / 20)
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    im = ax.imshow(grid, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(years)), [f"{y}" if y != 2016 else "2016*" for y in years])
    ax.set_yticks(range(len(models)), [m.replace("Ensemble (0.7 LSTM/0.3 LR)", "Ensemble LSTM+LR") for m in models])
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(years)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Rank IC in that test year", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(color=INK2, labelcolor=INK2)
    n = p.groupby("fold").size()
    ax.set_xlabel(f"Test year (≈{int(n.median())} trading days each; *2016 ends 2016-08-10). "
                  f"Rough no-skill band per year: ±{2 / np.sqrt(n.median()):.2f}")
    titles(fig, "Per-year rank ICs are small, and almost all lie inside the ±0.13 no-skill band",
           "Spearman correlation of each model's forecast with the realised next-day return, per walk-forward "
           "test year (seed 42); blue = positive, red = negative, grey = zero; 2016-08-11 onward excluded")
    fig.savefig(OUT / "fig3_fold_rank_ic.png")
    plt.close(fig)


def fig4() -> None:
    r = pd.read_csv(RESULTS / "FA1_ablation_clean.csv")
    r = r[r["seed"] == 42]
    models = ["Ridge", "LightGBM", "LSTM"]
    variants = list(dict.fromkeys(r["variant"]))
    labels = ["SPY features only" if v == "base" else v.replace("+", "+ ").replace("_", " ") for v in variants]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), sharey=True, sharex=True, gridspec_kw={"wspace": 0.12})
    for ax, m in zip(axes, models):
        sub = r[r["model"] == m].set_index("variant").loc[variants]
        dot_ci(ax, labels, sub["rank_ic"], sub["rank_ic_lo"], sub["rank_ic_hi"], 0.0, "no skill")
        ax.set_title(m, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Rank IC")
    titles(fig, "Cross-asset and calendar features do not add predictive power",
           "Rank IC with 95% block-bootstrap interval for each feature set; identical rows, folds and seed; "
           f"{CLEAN}")
    fig.savefig(OUT / "fig4_feature_ablation.png")
    plt.close(fig)


def fig5() -> None:
    r = pd.read_csv(RESULTS / "SH1_distribution_shift.csv")
    g = r.groupby(["set", "feature"])["pct_outside"].agg(["mean", "min", "max"]).reset_index()
    g = g.sort_values("mean", ascending=True).reset_index(drop=True)
    # Categorical slots 1-3 (validated all-pairs for dot plots), in fixed order.
    colors = {"scale-free (default)": SLOT[0], "legacy price-level": SLOT[1], "extended scale-free": SLOT[2]}
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    y = np.arange(len(g))
    for s, color in colors.items():
        m = g["set"] == s
        ax.hlines(y[m], 100 * g.loc[m, "min"], 100 * g.loc[m, "max"], color=color, lw=1.6, alpha=0.85)
        ax.plot(100 * g.loc[m, "mean"], y[m], "o", ms=5.5, color=color, mec=SURFACE, mew=1.2, label=s)
    ax.set_yticks(y, g["feature"], fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test rows outside the training range (%): dot = mean over 8 folds, line = min to max")
    ax.set_ylim(-0.8, len(g) - 0.2)
    ax.legend(loc="lower right", fontsize=8.5)
    titles(fig, "Raw price-level features leave the training range in most years; scale-free ones rarely do",
           "Per walk-forward fold (test years 2010–2017), share of test-year rows below the training minimum "
           "or above the training maximum.\nThe volatility features that do shift (ATR, Parkinson) reflect real "
           "volatility regimes, not the price level.")
    fig.savefig(OUT / "fig5_distribution_shift.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
        print(f"wrote {f.__name__}")


if __name__ == "__main__":
    main()
