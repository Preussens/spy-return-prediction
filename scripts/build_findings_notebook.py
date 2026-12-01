#!/usr/bin/env python3
"""
Builds notebooks/SPY_findings.ipynb: the readable, step-by-step account of the findings.
Every claim in it is followed by a cell that checks it, either recomputed on the real Kaggle
data or read from results/ (nothing is retrained). Re-run after re-running experiments:

    uv run python scripts/build_findings_notebook.py
    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/SPY_findings.ipynb

The first command writes the cells; the second executes them and stores the outputs.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md(r"""
# Can daily SPY returns be predicted beyond drift? — Findings

**Short answer: no, not with these models and data.** After fixing the original pipeline's bugs and
evaluating every model the hard way (walk-forward across 2010–2016, retrained every year, with
confidence intervals and an executable backtest):

- no model forecasts next-day returns better than the **historical average return**;
- no model calls up/down days better than chance once you account for the market rising on ~55 % of days;
- no trading strategy built on the models beats **buy-and-hold** after costs, or earns significant alpha;
- more features, other architectures, other optimisers and other forecast horizons do not change this.

**How to read this notebook.** Each claim is followed by a code cell that checks it — either recomputed
here on the real data, or read from the saved experiment outputs in `results/` (produced by the scripts
in `scripts/`; nothing is retrained here, so the notebook runs in seconds). If you disagree with a
conclusion, the cell under it is where to look.

| Section | Question |
|---|---|
| 1 | What exactly is being predicted, and how is success measured? |
| 2 | Why did the original project look successful? |
| 3–6 | The four bugs that produced it, each demonstrated |
| 7 | A promising result that did not survive proper testing |
| 8 | The main result: walk-forward evaluation |
| 9 | Does it make money? The backtest |
| 10 | Everything else we tried |
| 11 | How sure are we, and what would change our mind? |

Full details: `README.md` (methodology), `EXPERIMENTS.md` (every experiment, including negative and
superseded ones), `PROGRESS.md` (status). The original course notebook, `CS3244GRP27_pytorch.ipynb`,
is kept unchanged as the "before" picture.
""")

code(r"""
import warnings
warnings.filterwarnings("ignore", message="IProgress not found")   # cosmetic tqdm notice in Jupyter
warnings.filterwarnings("ignore", category=FutureWarning)

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from IPython.display import Image, display
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score

from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.features import (
    chronological_split, create_sequences, engineer_features, scale_features, with_lookback_context,
)
from spy_return_prediction.models import LSTMReturnPredictor, lstm_gate_saturation

pd.set_option("display.width", 160)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"

cfg = PipelineConfig()
load = load_spy_data(cfg.synthetic, cfg.seed)
assert not load.used_synthetic, "This notebook must run on the real Kaggle data: " + load.source_note
prices = clean_spy_data(load.df)
featured = engineer_features(prices)
print(load.source_note)
print(f"SPY daily data: {len(prices)} trading days, {prices['Date'].min():%Y-%m-%d} to {prices['Date'].max():%Y-%m-%d}")
print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
""")

md(r"""
## 1. The question and the rules

**What is predicted.** At the close of trading day *i*, using only information available at that
close, forecast the next day's return $r_{i+1} = C_{i+1}/C_i - 1$ (and, for classifiers, whether it is
positive).

**What counts as success.** A model has to beat forecasts that need no model at all:

- **Historical mean return** — the average daily return up to day *i*. Because stocks drift upward,
  this is a *positive* forecast every day. A model that only learns "stocks go up on average" ties with it.
- **Always up** — calling every day an up day. Because ~55 % of days are up, this alone gets ~55 % accuracy.

So the metrics are chosen so that these trivial forecasts score zero:

| Metric | Trivial forecast scores | Skill means |
|---|---|---|
| Out-of-sample R² vs the historical mean | 0 | > 0 |
| Rank IC (does the model order days correctly?) | ~0 | > 0 |
| Balanced accuracy (mean of up-day and down-day hit rates) | 0.5 | > 0.5 |
| Backtest alpha vs SPY | ~0 | > 0 |

Plain accuracy is reported too, but it is misleading on its own — section 2 shows why.
""")

md(r"""
## 2. Why the original project looked successful

The original pipeline reported **~56 % directional accuracy** for the LSTM and LightGBM and a backtest
Sharpe ratio equal to buy-and-hold's. Both models were predicting "up" on **100 %** of test days
(EXPERIMENTS.md, E0). Their accuracy was simply the share of up days in the test window, and their
"strategy" was buy-and-hold.

The cell below shows that an "always up" rule — which knows nothing — reproduces that accuracy, and
even passes the binomial test against 50 % that the original notebook used as evidence of an edge.
The right null hypothesis is the up-day base rate, not 50 %; balanced accuracy builds that in.
""")

code(r"""
train, val, test = chronological_split(featured, cfg)     # the original 70/20/10 split
up = test["label_up"].astype(bool).to_numpy()
always_up = np.ones_like(up)

print(f"Original test window: {test['Date'].iloc[0]:%Y-%m-%d} to {test['Date'].iloc[-1]:%Y-%m-%d} ({len(test)} days)")
print(f"Share of up days:                          {up.mean():.1%}")
print(f"'Always up' accuracy:                      {np.mean(always_up == up):.1%}")
print(f"Binomial test of that accuracy vs 50%:     p = {binomtest(int(up.sum()), len(up), 0.5, alternative='greater').pvalue:.4f}"
      "   <- 'significant', despite zero skill")
print(f"'Always up' balanced accuracy:             {balanced_accuracy_score(up, always_up):.3f}   <- correctly 0.5")

pd.DataFrame(
    {"Directional accuracy": ["56.19%", "56.19%", "41.90%"],
     "Days predicted 'up'": ["100%", "100%", "9.8%"],
     "Net Sharpe": [2.007, 2.007, 0.036]},
    index=["LSTM (original pipeline)", "LightGBM (original pipeline)", "Linear Regression (original pipeline)"],
).rename_axis("Transcribed from EXPERIMENTS.md E0 (same window; buy-and-hold Sharpe 2.012)")
""")

md(r"""
## 3. Bug 1 — features tied to the price level

The original features included raw moving averages (`sma_5` … `sma_50`): price *levels*. SPY trends
upward, so once it made new all-time highs, every test-year value lay above anything seen in training.
Tree models then send every test day to the same outermost leaf (constant predictions), and neural
networks extrapolate.

The fix replaces each level with a ratio such as $C_i / \text{SMA}_{50} - 1$ ("how far is the price
from its trend"). The table shows, per walk-forward test year, the share of test rows outside the
training range for the raw and the ratio version, next to the training-period high of SPY:
""")

code(r"""
sh = pd.read_csv(RES / "SH1_distribution_shift.csv")
tbl = (sh[sh["feature"].isin(["sma_50", "dist_sma_50"])]
       .pivot(index="fold", columns="feature", values="pct_outside").mul(100).round(1)
       .rename(columns={"sma_50": "% outside: raw SMA-50", "dist_sma_50": "% outside: Close/SMA-50 - 1"}))
yr = prices["Date"].dt.year
# each fold trains on everything before its validation year (test year - 1)
tbl["SPY high in training data"] = [prices.loc[yr < y - 1, "Close"].max() for y in tbl.index]
tbl["SPY range in test year"] = [f"{prices.loc[yr == y, 'Close'].min():.0f}-{prices.loc[yr == y, 'Close'].max():.0f}"
                                 for y in tbl.index]
tbl.rename_axis("test year")
""")

code(r"""
display(Image(FIG / "fig5_distribution_shift.png"))
""")

md(r"""
**Reading it:** in 2010–2012 SPY was still below its 2007 peak, so the raw SMA stayed inside the training
range. From 2013, SPY made new highs and most or all of each test year fell outside it. The ratio feature
stays almost entirely inside the range — its worst year is 2010, just after the 2008–09 crash, and even
then only a few percent of days fall outside.
""")

md(r"""
## 4. Bug 2 — a loss function on the wrong scale

The LSTM used a Huber loss with `delta = 1.0`. Huber loss is quadratic (like MSE) for errors smaller than
δ and linear (like absolute error) beyond it. MSE is minimised by the **mean**, absolute error by the
**median** — so δ decides which one the model chases when the data carry little signal.

δ was set in *scaled* units: targets had been MinMax-scaled to ±100. Converted back to returns:
""")

code(r"""
mm = dataclasses.replace(cfg, scaler="minmax")
_, _, _, _, target_scaler = scale_features(train, val, test, mm)
units_per_return = target_scaler.scale_[0]          # scaled units per 1.0 of return
delta_in_return = 1.0 / units_per_return
train_returns = train["target_col"]
print(f"Huber delta = 1.0 scaled unit  =  {delta_in_return:.4%} as a daily return")
print(f"Typical daily move (std):           {train_returns.std():.4%}")
print(f"Training days with |return| > delta: {(train_returns.abs() > delta_in_return).mean():.1%}")
print(f"Median daily return (what an MAE-like loss pulls towards): {train_returns.median():+.4%}  (positive -> 'up')")
""")

md(r"""
Almost every error falls in Huber's linear region, so the loss behaved like absolute error and pulled
predictions toward the **positive median** — one reason the model said "up" every day. The fix expresses
δ in return units (1.345 × the training standard deviation, Huber's standard choice).
""")

md(r"""
## 5. Bug 3 — saturated LSTM gates

An LSTM's gates pass their input through sigmoid/tanh functions, which go flat for large inputs. With
features scaled to ±100, a large share of gate inputs land in that flat region at once: the gates stop
responding and gradients vanish. Measured directly on the original test window, for an untrained LSTM
(`lstm_gate_saturation` = share of first-layer gate pre-activations with |z| > 5):
""")

code(r"""
rows = {}
for scaler in ("minmax", "standard"):
    c = dataclasses.replace(cfg, scaler=scaler)
    _, val_s, test_s, _, _ = scale_features(train, val, test, c)
    X_test, *_ = create_sequences(with_lookback_context(val_s, test_s, c), c)
    torch.manual_seed(42)
    model = LSTMReturnPredictor(len(c.feature_columns), c.lstm)
    rows[scaler] = {"largest |input|": float(np.abs(X_test).max()),
                    "saturated gate pre-activations (untrained)": lstm_gate_saturation(model, X_test)}
pd.DataFrame(rows).T.rename(index={"minmax": "MinMax to ±100 (original)", "standard": "Standardised (fix)"})
""")

md(r"""
After training, saturation under MinMax scaling rose to 77–84 % across seeds (EXPERIMENTS.md, E5–E6); with standardised
inputs it is 0 % before and after. Fixing the loss alone (bug 2) barely changed the LSTM; fixing the
scaling is what let it train at all.
""")

md(r"""
## 6. Bug 4 — the LSTM saw yesterday's data, and prices were rebuilt from the wrong day

Two alignment errors in the sequence code: the LSTM's 10-day input window ended on day *i − 1* (one day
staler than what the other models used for the same forecast), and predicted prices were rebuilt from
day *i − 1*'s close instead of day *i*'s. Both are fixed; the cells check the fixed behaviour and how
large the old price error was.
""")

code(r"""
X, y, dates, base_close = create_sequences(with_lookback_context(val, test, cfg), cfg)
k = 0
window_dates = with_lookback_context(val, test, cfg)["Date"].iloc[k:k + cfg.sequence.look_back]
print(f"First test forecast is made at the close of {dates[k]:%Y-%m-%d};")
print(f"its input window covers {window_dates.iloc[0]:%Y-%m-%d} .. {window_dates.iloc[-1]:%Y-%m-%d}  (ends on the forecast day)")

c, r = test["Close"].to_numpy(), test["target_col"].to_numpy()
i = np.arange(1, len(c) - 1)
old_err = np.abs(c[i - 1] * (1 + r[i]) - c[i + 1]).mean()   # old: base = close of day i-1
new_err = np.abs(c[i] * (1 + r[i]) - c[i + 1]).mean()       # fixed: base = close of day i
print(f"\nRebuilding the TRUE next-day close from the TRUE return:")
print(f"  old convention, mean error: ${old_err:.3f}")
print(f"  fixed convention, mean error: ${new_err:.6f}")
print(f"  (average daily price move: ${np.abs(np.diff(c)).mean():.3f})")
""")

md(r"""
The old convention was wrong by about one full day's average move even with *perfect* return forecasts,
so every dollar-error metric in the original results was off by that much.
""")

md(r"""
## 7. A promising result that did not survive

After fixing bugs 1–4, the LSTM looked good on the original test window: rank IC ≈ 0.12 and an
out-of-sample R² of ≈ +1.9 %. Two checks removed it.

**Check 1 — level vs timing.** That window's average return was above the long-run average, so *any*
forecast with a higher constant level scores a positive R² without predicting individual days.
`scripts/oos_r2_decomposition.py` splits R² into a "level" part and a "timing" part:
""")

code(r"""
print((RES / "E7_oos-r2_level-vs-timing_seed42.txt").read_text(encoding="utf-8-sig"))
""")

md(r"""
The historical median scores a positive R² with negative timing — pure level. The LSTM's and Ridge's gains
were mostly timing, so check 2 was needed.

**Check 2 — more than one window.** The same models, retrained every year and tested on each of 2010–2016
(walk-forward), instead of one 316-day window that had also been looked at many times during debugging:
""")

code(r"""
wf = {s: pd.read_csv(RES / f"WF1_relative_seed{s}_summary_clean.csv").set_index("model") for s in (42, 1, 2)}

def ci(r, a):
    return f"{r[a]:.3f} [{r[a + '_lo']:.3f}, {r[a + '_hi']:.3f}]"

pd.DataFrame({
    "single window 2016-17 (E7)": {"LSTM": 0.121, "Ridge": 0.118},
    "walk-forward 2010-16, seed 42": {m: ci(wf[42].loc[m], "rank_ic") for m in ("LSTM", "Ridge")},
    "seed 1": {m: f"{wf[1].loc[m, 'rank_ic']:.3f}" for m in ("LSTM", "Ridge")},
    "seed 2": {m: f"{wf[2].loc[m, 'rank_ic']:.3f}" for m in ("LSTM", "Ridge")},
}).rename_axis("rank IC [95% CI]")
""")

code(r"""
display(Image(FIG / "fig3_fold_rank_ic.png"))
""")

md(r"""
The LSTM's rank IC falls from 0.12 to about 0.01, with an interval that includes zero. Year by year,
the models' rank ICs are small and of both signs, almost all inside the band that chance alone produces.
**A single test window — especially one used during development — is not evidence.** This is why the
original 2016-08 → 2017-11 window is now flagged as contaminated and excluded from the headline results.
""")

md(r"""
## 8. The main result: walk-forward evaluation

Seven test years (2010-01-04 → 2016-08-10, 1,662 trading days), every model retrained from scratch each
year on all earlier data, hyperparameters and thresholds chosen on the year before the test year only.
Intervals are 95 % moving-block bootstrap intervals (20-day blocks, which keep the day-to-day dependence
of returns that an ordinary bootstrap would ignore).
""")

code(r"""
s = wf[42]
reg = ["Historical mean (expanding)", "Linear Regression", "Ridge", "LightGBM", "LSTM"]
clf = ["Always up", "Logistic (balanced)", "LightGBM clf (balanced)", "LSTM clf (balanced)"]
table = pd.DataFrame({
    "OOS R² % [95% CI]": {m: (f"{100*s.loc[m,'oos_r2']:.2f} [{100*s.loc[m,'oos_r2_lo']:.2f}, {100*s.loc[m,'oos_r2_hi']:.2f}]"
                             if pd.notna(s.loc[m, "oos_r2_lo"]) else "0 (benchmark)") for m in reg},
    "rank IC [95% CI]": {m: ci(s.loc[m], "rank_ic") for m in reg},
    "balanced accuracy [95% CI]": {m: ci(s.loc[m], "bal_acc") for m in reg + clf},
    "AUC": {m: f"{s.loc[m, 'auc']:.3f}" if pd.notna(s.loc[m, "auc"]) else "" for m in reg + clf},
    "% days called 'up'": {m: f"{100*s.loc[m, 'pct_up']:.0f}%" for m in reg + clf},
}).loc[reg + clf].fillna("")
display(table)

models = [m for m in s.index if m not in ("Always up", "Class prior")]
beat_r2 = [m for m in models if s.loc[m, "oos_r2_lo"] > 0]
beat_ba = [m for m in models if s.loc[m, "bal_acc_lo"] > 0.5]
print("Models whose OOS R² interval lies entirely above 0:        ", beat_r2 or "none")
print("Models whose balanced-accuracy interval lies above 0.5:    ", beat_ba or "none")
print("Models whose rank-IC interval lies entirely above 0:       ",
      [m for m in models if s.loc[m, "rank_ic_lo"] > 0] or "none")
""")

code(r"""
display(Image(FIG / "fig1_walkforward_skill.png"))
""")

md(r"""
**Reading it.** No model beats the historical mean (every R² interval contains 0) and no classifier beats a
constant call (every balanced-accuracy interval contains 0.5). The only interval clear of zero is Ridge's
rank IC — small, with an R² of ≈ 0 and a balanced accuracy below 0.5. The historical *mean* also has a
rank-IC interval clear of zero (negative), although it carries no information about individual days: with
this many comparisons, an interval excluding zero is not enough on its own. Ridge's pattern is recorded as a
hypothesis to test on new data, not as a finding.
""")

md(r"""
## 9. Does it make money? The backtest

The walk-forward predictions, traded as realistically as daily data allow: the signal is known at the
close, the trade is filled at the **next open**, positions are long or cash, and every change in position
costs 5 basis points. **Beta** measures how much of a strategy is just exposure to the market; **alpha** is
what is left over — the part that would show skill.
""")

code(r"""
bt = pd.read_csv(RES / "WF1_relative_seed42_backtest_clean.csv")
main = bt[(bt["execution"] == "next_open") & (bt["mode"] == "long_flat")].set_index("strategy")
cols = {"cagr": "CAGR", "sharpe": "Sharpe", "max_drawdown": "max drawdown", "pct_invested": "days invested",
        "turnover_annual": "turnover/yr", "costs_annual": "costs/yr", "beta": "beta",
        "alpha_annual": "alpha/yr", "alpha_t": "alpha t-stat"}
view = main.loc[["Buy-and-hold", "Momentum (12m)", "Ridge", "LightGBM", "LSTM",
                 "Logistic (balanced)", "LightGBM clf (balanced)", "LSTM clf (balanced)"], list(cols)].rename(columns=cols)
view = view.round(3).astype(object)
for col in ("CAGR", "max drawdown", "days invested", "costs/yr", "alpha/yr"):
    view[col] = main.loc[view.index, [k for k, v in cols.items() if v == col][0]].map("{:.1%}".format)
# Buy-and-hold is the benchmark the alpha regression is run against, so its own "alpha" is meaningless.
view.loc["Buy-and-hold", ["beta", "alpha/yr", "alpha t-stat"]] = ["1 (benchmark)", "—", "—"]
display(view)

bh = main.loc["Buy-and-hold", "sharpe"]
best = bt[~bt["strategy"].isin(["Buy-and-hold", "Cash"])].sort_values("sharpe").iloc[-1]
print(f"Buy-and-hold Sharpe: {bh:.3f}")
print(f"Best Sharpe of any other strategy under any execution/position variant (seed 42): {best['sharpe']:.3f} "
      f"({best['strategy']}, {best['execution']}, {best['mode']})")
lstm_seeds = {sd: pd.read_csv(RES / f"WF1_relative_seed{sd}_backtest_clean.csv")
              .query("execution == 'next_open' and mode == 'long_flat' and strategy == 'LSTM'").iloc[0]
              for sd in (42, 1, 2)}
for sd, r in lstm_seeds.items():
    print(f"LSTM strategy, seed {sd:>2}: Sharpe {r['sharpe']:.3f}, alpha t-stat {r['alpha_t']:.2f}")
""")

code(r"""
display(Image(FIG / "fig2_equity_drawdown.png"))
""")

md(r"""
**Reading it.** Every model strategy ends below buy-and-hold. Their smaller drawdowns come from sitting in
cash part of the time (beta below 1), not from timing: alpha is near zero or negative, and never
statistically significant. One of three LSTM seeds beats buy-and-hold's Sharpe, the other two do not — that
is training randomness, and reporting only the best seed would be cherry-picking.
""")

md(r"""
## 10. Everything else we tried

If the signal were there but the setup was wrong, one of these should have found it. Each was run through
the same walk-forward evaluation:

| Experiments | What changed |
|---|---|
| FA1 | cross-asset features from the same dataset: bonds, credit, gold, other equity indices, sectors, stock–bond correlation, calendar effects |
| FS1 | 12 extra scale-free indicators (ATR, MACD, volatility measures, relative volume, overnight/intraday returns) |
| AR1–AR4 | GRU, a small LSTM, an MLP; AdamW with weight decay and gradient clipping |
| TG1–TG5 | 5- and 20-day horizons, drift-adjusted and log-return targets |
""")

code(r"""
display(Image(FIG / "fig4_feature_ablation.png"))
""")

code(r"""
SEQ = {"AR1_gru": "GRU", "AR2_lstm16": "LSTM-16", "AR3_mlp": "MLP", "AR4_adamw_clip": "LSTM", "FS1_extended": "LSTM"}
rows = []
for tag, m in SEQ.items():
    for sd in (42, 1, 2):
        r = pd.read_csv(RES / f"{tag}_seed{sd}_summary_clean.csv").set_index("model").loc[m]
        rows.append({"run": tag, "seed": sd, "model": m, "rank IC [95% CI]": ci(r, "rank_ic"),
                     "OOS R² %": round(100 * r["oos_r2"], 2), "balanced accuracy": round(r["bal_acc"], 3)})
for tag in ("TG1_h5", "TG2_h20", "TG3_drift_h1", "TG4_drift_h5", "TG5_log_h1"):
    s_tg = pd.read_csv(RES / f"{tag}_seed42_summary_clean.csv").set_index("model")
    for m in ("Ridge", "LSTM"):
        r = s_tg.loc[m]
        rows.append({"run": tag, "seed": 42, "model": m, "rank IC [95% CI]": ci(r, "rank_ic"),
                     "OOS R² %": round(100 * r["oos_r2"], 2), "balanced accuracy": round(r["bal_acc"], 3)})
pd.DataFrame(rows).set_index(["run", "seed", "model"])
""")

md(r"""
**How many "significant" results should chance produce?** Across all these runs, the cell below counts every
interval that excludes the no-skill value — in the *skill* direction and in the *wrong* direction — and
compares the counts with what pure chance gives (2.5 % on each side for a 95 % interval). Identical
repeated results (deterministic models that appear in several runs) are counted once.
""")

code(r"""
BASELINES = {"Zero", "Historical mean (expanding)", "Historical median (expanding)", "Rolling mean (252d)",
             "Naive persistence", "Always up", "Class prior"}
frames = []
# WF1 (the main run) first, so a deterministic model's repeated result is labelled with its original run
for f in sorted(RES.glob("*_seed*_summary_clean.csv"), key=lambda p: (not p.name.startswith("WF1"), p.name)):
    tag = f.name.split("_seed")[0]
    if tag.startswith(("WF1", "AR", "FS1", "TG", "FA1")):
        frames.append(pd.read_csv(f).assign(run=tag))
allr = pd.concat(frames)
allr = allr[~allr["model"].isin(BASELINES)].drop_duplicates(subset=["model", "rank_ic", "bal_acc", "oos_r2"])

tests = []
for _, r in allr.iterrows():
    if pd.notna(r.get("rank_ic_lo")):
        tests.append((r["run"], r["model"], "rank IC", r["rank_ic"], r["rank_ic_lo"] > 0, r["rank_ic_hi"] < 0))
    tests.append((r["run"], r["model"], "balanced accuracy", r["bal_acc"], r["bal_acc_lo"] > 0.5, r["bal_acc_hi"] < 0.5))
t = pd.DataFrame(tests, columns=["run", "model", "metric", "value", "skill side", "wrong side"])
n = len(t)
print(f"{n} distinct intervals across {allr['run'].nunique()} runs")
print(f"exclude no-skill in the SKILL direction: {int(t['skill side'].sum()):3d}   (chance alone: ~{0.025 * n:.0f})")
print(f"exclude no-skill in the WRONG direction: {int(t['wrong side'].sum()):3d}   (chance alone: ~{0.025 * n:.0f})")
print("\nWhich ones:")
display(t[t["skill side"] | t["wrong side"]]
        .assign(direction=lambda d: np.where(d["skill side"], "skill", "wrong"))
        .drop(columns=["skill side", "wrong side"]).round(3).sort_values(["direction", "model"])
        .reset_index(drop=True))
""")

md(r"""
**Reading it.** The raw count on the skill side is a little above the chance level, but the list shows why:
most of those entries are **the same Ridge rank-IC pattern** (≈ 0.04) repeated across runs whose features
barely differ, plus one MLP seed and the ensemble built from it. Counted as distinct patterns, the skill
side and the wrong side are about even — what a world without predictable next-day returns looks like.
(The intervals are correlated, so the chance level is a rough guide, not a formal test.)

The one pattern that recurs is Ridge's small rank IC. It is consistent across feature sets, but it is
economically negligible: Ridge's out-of-sample R² is ≈ 0, its balanced accuracy is below 0.5, and trading it
loses to buy-and-hold (section 9). It is a hypothesis worth testing on new data, not a finding.
""")

md(r"""
## 11. How sure are we, and what would change our mind?

**Why we believe the negative result**
- The evaluation is built so that trivial forecasts score zero, and the models do not beat them.
- It holds across seven test years, three seeds, four model families, several feature sets, targets and
  horizons, and every backtest variant tried.
- The one thing that looked like a result (section 7) was traced to a single, over-used test window.
- The bugs that made the original look successful are each demonstrated above and covered by tests.

**Limitations**
- No untouched holdout: the data end in November 2017, and 2016–17 was used during debugging.
- Many comparisons, with no formal correction (section 10 shows the counts instead).
- Daily price/volume data and ETF proxies only — no actual interest-rate, VIX or macroeconomic series.
- Backtest costs are a flat 5 bps per trade; the cash rate is set to 0.

**What would change our mind:** a pre-specified hypothesis — for example "Ridge's rank IC is positive" or
"the LightGBM classifier beats chance at a 5-day horizon" — confirmed on data after November 2017 that was
never used in this project, with an interval clear of zero *and* an out-of-sample R² or backtest alpha that
is economically meaningful after costs.

**Bottom line:** next-day SPY returns are, for practical purposes, unpredictable with these inputs. That is
consistent with a liquid, heavily traded market, and it is a legitimate research result.

## Reproducing everything

```bash
uv sync --all-extras
uv run pytest -q                                                       # 100 tests
uv run python scripts/walk_forward.py --tag WF1_relative --seeds 42 1 2   # section 8
uv run python scripts/backtest.py                                      # section 9
uv run python scripts/feature_ablation.py --tag FA1                    # section 10
uv run python scripts/distribution_shift.py                            # section 3
uv run python scripts/make_figures.py                                  # figures
```
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = ROOT / "notebooks" / "SPY_findings.ipynb"
nbf.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
