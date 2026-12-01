# SPY Next-Day Return Prediction

Can daily SPY (S&P 500 ETF) returns be predicted beyond the market's long-run upward drift?
This project tests that with linear models, LightGBM and a PyTorch LSTM, evaluated by
expanding-window walk-forward validation (2010–2017, every model retrained each year) and
an executable backtest with costs.

**Answer: no — not on this data.** No model beats the point-in-time historical mean return
as a forecast, none has directional skill (balanced accuracy and AUC ≈ 0.5), no trading
strategy built on them beats buy-and-hold or earns significant alpha, and adding
cross-asset and calendar features does not change that. A promising LSTM result on a single
test window (rank IC 0.12) disappeared under walk-forward evaluation.

**For a guided, step-by-step read, open [`notebooks/SPY_findings.ipynb`](notebooks/SPY_findings.ipynb)**:
every claim in it is followed by a cell that checks it on the real data or the saved results.

The project is as much about *how* to establish that as about the answer: it documents the
failure modes that made the original pipeline look better than it was, how each was found,
and the controls that now prevent them. Every number below is reproducible from the
commands in [Reproducing the results](#reproducing-the-results); the full experiment log,
including negative and superseded results, is in [EXPERIMENTS.md](EXPERIMENTS.md).

---

## Headline results

Walk-forward, clean test period **2010-01-04 → 2016-08-10** (1,662 trading days, 55.1 % up
days), seed 42. Brackets are 95 % moving-block bootstrap confidence intervals (20-day blocks).
OOS R² is measured against the historical mean return available on each forecast date.

| Model | OOS R² | Rank IC | Balanced accuracy | AUC |
|---|---|---|---|---|
| Historical mean (benchmark) | 0 | −0.048 | 0.500 | 0.476 |
| Linear Regression | −1.49 % [−3.90, 0.42] | 0.012 [−0.04, 0.06] | 0.502 | 0.500 |
| Ridge | 0.23 % [−0.35, 0.74] | 0.042 [0.006, 0.081] | 0.492 | 0.498 |
| LightGBM | 0.07 % [−0.37, 0.45] | 0.029 [−0.02, 0.08] | 0.494 | 0.497 |
| LSTM | 0.06 % [−0.37, 0.50] | 0.014 [−0.02, 0.05] | 0.487 | 0.492 |
| Logistic regression (balanced) | — | — | 0.518 [0.492, 0.543] | 0.501 |
| LightGBM classifier (balanced) | — | — | 0.485 | 0.478 |
| LSTM classifier (balanced) | — | — | 0.480 | 0.467 |

![Rank IC and balanced accuracy with 95% intervals for every model; all intervals overlap the no-skill line except a barely positive Ridge rank IC](docs/figures/fig1_walkforward_skill.png)

![Per-year rank IC heatmap for five models, 2010 to 2016: small values of both signs, almost all inside the ±0.13 no-skill band](docs/figures/fig3_fold_rank_ic.png)

Backtest of the same walk-forward predictions — signal at the close, filled at the next
open, long/flat, 5 bps one-way costs:

| Strategy | CAGR | Sharpe | Max drawdown | Days invested | Alpha / yr (t) |
|---|---|---|---|---|---|
| Buy-and-hold | 12.4 % | **0.83** | −20.2 % | 100 % | — |
| LSTM | 9.3 % | 0.73 | −17.6 % | 79 % | 0.2 % (0.08) |
| Ridge | 6.9 % | 0.60 | −15.1 % | 51 % | −0.8 % (−0.29) |
| LightGBM | 7.4 % | 0.57 | −19.4 % | 89 % | −3.0 % (−1.42) |
| 12-month momentum | 8.5 % | 0.63 | −20.2 % | 94 % | −2.4 % (−1.49) |

![Equity curves and drawdowns 2010 to 2016: buy-and-hold ends at 2.16x, LSTM 1.80x, LightGBM 1.60x, Ridge 1.56x](docs/figures/fig2_equity_drawdown.png)

How to read these:
- **Nothing beats the benchmark.** Every OOS R² interval contains zero; every balanced-accuracy
  interval contains 0.5. The model strategies' lower drawdowns come from being out of the
  market part of the time (beta 0.57–0.87), not from timing — their alpha is ≈ 0.
- **Ridge's small rank IC** is the only interval excluding zero among the models, but its OOS R²
  is ≈ 0, its balanced accuracy is 0.49, ~20 model/feature combinations were compared, and the
  historical mean — a forecast with no economic content — also has a rank-IC interval excluding
  zero. It is recorded as an unconfirmed hypothesis, not a finding. In the backtest its
  turnover (59× capital per year) costs ~3 %/yr.
- **Results are stable across seeds** (EXPERIMENTS.md WF1, BT1). One of three LSTM seeds
  reached a Sharpe of 0.96 (alpha t = 1.24); the other two were 0.73 and 0.78. Reporting only
  the best seed would be cherry-picking.

---

## Research formulation

**Timing.** Row *i* is trading day *i*. Every feature is computed from data up to and
including day *i*'s close. The target is the next day's simple return

$$r_{i+1} = \frac{C_{i+1}}{C_i} - 1,$$

and the direction label is $\mathbb{1}[r_{i+1} > 0]$. The LSTM's input window is rows
$i-9 \ldots i$ (10 days, ending on the forecast day). Tests enforce all of this, including a
*future-perturbation* test: changing prices after day *t* must leave every feature on or
before day *t* unchanged.

**Benchmarks.** A model must beat forecasts that need no model:
- the **expanding historical mean** of past daily returns (the main benchmark — known on
  each forecast date), the expanding median, a 252-day rolling mean, zero, and naive persistence;
- **always up** and the training-set class prior for direction;
- buy-and-hold, cash, 12-month momentum and 1-day mean reversion for trading.

**Metrics.**
- *Out-of-sample R²* (Campbell–Thompson): $1 - \sum (r - \hat r)^2 / \sum (r - \bar r_{\text{hist}})^2$,
  where $\bar r_{\text{hist}}$ is the historical-mean forecast. sklearn's `r2_score` instead uses
  the test period's own mean — information nobody had in advance.
- *Rank IC*: Spearman correlation of predicted and realised returns (does the model order days correctly?).
- *Balanced accuracy*: mean of the hit rates on up days and on down days. Plain accuracy rewards
  "always up" (55 % here); balanced accuracy gives any constant predictor exactly 0.5.
- *AUC*, log-loss and Brier score for probabilities; Diebold–Mariano (HAC) and McNemar tests for
  paired comparisons; moving-block bootstrap intervals, which keep the serial dependence in
  daily returns that an i.i.d. bootstrap would ignore.

---

## What was wrong with the original pipeline, and why it matters

The original pipeline reported 56 % directional accuracy and a Sharpe ratio of 2.0. Both were
artifacts. Each problem below was confirmed by measurement before being fixed, and each fix
has a regression test.

1. **"56 % accuracy" was the share of up days.** The LSTM and LightGBM predicted "up" on 100 % of
   test days, so their accuracy equalled the base rate and their backtest *was* buy-and-hold.
   *Lesson:* report balanced accuracy, AUC and the share of days predicted up, and always show
   the "always up" baseline.

2. **Price-level features caused distribution shift.** Raw moving averages (`sma_5` … `sma_50`)
   and a dollar true range track the price level, which trends upward. After MinMax scaling to
   ±100 on 2005–2014 data, the test-period values reached **163–272**. Tree models then put every
   test day in their highest split (constant predictions); neural networks extrapolate.
   *Fix:* scale-free features, e.g. $C_i / \text{SMA}_k - 1$ and true range / close.
   Walk-forward confirmed the fix matters: with the old features Linear Regression became
   significantly *worse* than the historical mean (OOS R² −4.1 %, CI [−8.2, −1.1]).

3. **The Huber loss was on the wrong scale.** Huber loss is quadratic for residuals smaller than
   δ and linear beyond it, so its best constant prediction lies between the mean (MSE) and the
   median (MAE). The δ of 1.0 was set in MinMax-scaled units — **0.12 % in return terms**, smaller
   than 85 % of daily moves — so the loss behaved like MAE and pulled predictions toward the
   (positive) median. *Fix:* δ in return units, 1.345 × the training return standard deviation.

4. **The LSTM's gates were saturated.** With inputs of magnitude ~100, **65 % of first-layer gate
   pre-activations exceeded |z| = 5 at initialisation and 82 % after training** — where
   sigmoid′ < 0.007, so gates barely respond and gradients vanish. Fixing the loss alone changed
   nothing; standardising inputs brought saturation to **0 %**. (`models.lstm_gate_saturation`
   measures this directly rather than assuming it.)

5. **The LSTM saw one-day-stale inputs.** Its window ended on day *i*−1 while the other models
   used day *i* for the same target, and price reconstruction used the wrong base close (off by
   one average daily move, about USD 0.79). An existing test had encoded the stale window as a "leakage"
   check; it was rewritten to test the correct invariant.

6. **A significance test reported identical models as maximally different.** With zero
   disagreements, McNemar's continuity-corrected statistic divides by zero → p = 0. It now
   returns p = 1.

7. **A good single-window result was not real.** After fixes 1–6, the LSTM reached rank IC 0.12
   and OOS R² +1.9 % on the original 2016–17 test window. Two checks removed it: part of the
   OOS R² came from that window's above-average return (any forecast at the right *level*
   scores positively — `scripts/oos_r2_decomposition.py` separates level from timing), and
   walk-forward across 2010–2016 reduced the rank IC to 0.014. That window had also been looked
   at repeatedly during debugging, so it is now flagged as **contaminated** and excluded from
   the headline results.

---

## Methodology

**Data.** [Price-Volume Data for All US Stocks & ETFs](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
(Kaggle), SPY 2005-02-25 → 2017-11-10. Clean: no duplicate dates, invalid OHLC rows or zero
volumes; the two gaps longer than four days are real market closures (2 January 2007 —
national day of mourning for President Ford, just after New Year's Day — and Hurricane Sandy,
October 2012). Prices appear dividend-adjusted. Cross-asset series come from the same dataset.

**Features.** Every feature for day *i* uses OHLCV data up to and including day *i*'s close
(*C* = close, *O* = open, *H*/*L* = high/low, *V* = volume, *r* = daily return). All are ratios or
returns, so they do not drift with the price level (verified: multiplying all prices by 3 leaves
them unchanged, and changing prices after day *t* leaves every feature on or before *t* unchanged).

| Feature (default set of 12) | Definition | Intuition |
|---|---|---|
| `return_1d`, `return_5d`, `return_10d` | $C_i/C_{i-k} - 1$ | short-term momentum / reversal |
| `dist_sma_k` (k = 5, 10, 20, 50) | $C_i / \text{mean}(C_{i-k+1..i}) - 1$ | how stretched the price is relative to its trend |
| `RSI` | Wilder's 14-day relative strength index | overbought / oversold |
| `vol_ratio` | 5-day std of *r* / 20-day std of *r* | volatility rising or falling |
| `bollinger_position` | $(C_i - \text{SMA}_{20}) / (2\,\sigma_{20})$ | position inside the 20-day band |
| `true_range_pct` | $(\max(H_i, C_i) - \min(L_i, C_i)) / C_i$ | intraday range relative to price |
| `volume_change` | $V_i/V_{i-1} - 1$ | volume surprise |

| Extended set (+12, `--feature-set extended`) | Definition |
|---|---|
| `atr_14_pct` | Wilder 14-day average true range (with previous close) / *C* |
| `macd_pct`, `macd_hist_pct` | (EMA12 − EMA26) / *C*; minus its 9-day EMA |
| `dist_ema_20` | $C_i / \text{EMA}_{20} - 1$ |
| `ret_zscore_20` | today's return standardised by its 20-day mean and std |
| `ewm_vol_20`, `rolling_vol_21`, `downside_vol_20` | exponentially weighted, 21-day and downside-only return volatility |
| `parkinson_vol_20` | range-based volatility, $\sqrt{\text{mean}(\ln(H/L)^2) / (4\ln 2)}$ over 20 days |
| `rel_volume_20` | $V_i / \text{mean}(V_{i-19..i}) - 1$ |
| `overnight_ret`, `intraday_ret` | $O_i/C_{i-1} - 1$ and $C_i/O_i - 1$ |

Optional cross-asset groups (`cross_asset.py`): rates (TLT, TLT − SHY), credit (LQD − IEF), gold,
relative equity (IWM, QQQ, EFA, EEM vs SPY), sector rotation, stock–bond correlation, and calendar
effects of the next trading day.

**Distribution shift** (`scripts/distribution_shift.py`). Per walk-forward fold, the share of
test-year rows outside the training range: legacy price-level SMAs **59 % on average** — 0 % in
2010–2012, while SPY was still below its 2007 peak, then **89–100 % from 2013**, once it made new
all-time highs that no training year contained — versus **0.2 %** for the default scale-free set. The only scale-free features that shift noticeably are
volatility measures (ATR, Parkinson: 7.5 % on average), which reflect genuine volatility regimes.

![Share of test rows outside the training range per feature: raw SMAs about 59 percent, scale-free features near zero, volatility features up to about 44 percent in some years](docs/figures/fig5_distribution_shift.png)

**Models** (`experiment.fit_and_predict`, one call per fold):
- Regression on returns: Linear Regression, Ridge (α chosen on validation), LightGBM, LSTM
  (64→32 units, dropout 0.2, Huber loss, early stopping on validation).
- Direction classifiers: logistic regression and LightGBM (each unweighted and class-balanced),
  the same LSTM with class-balanced binary cross-entropy. Decision thresholds are chosen on
  validation data to maximise balanced accuracy.

**Validation** (`walkforward.py`). One test fold per calendar year 2010–2017. Each fold trains on
all earlier data, validates on the 252 days before the test year, and retrains every model from
scratch. Scalers are fit on training rows only; hyperparameters, early stopping and thresholds
use validation rows only. Gaps between blocks are purged by horizon − 1 rows (zero for a 1-day
target, because the last training target is known exactly when the first validation forecast
is made; tested for 5- and 20-day horizons too).

**Backtest** (`backtest.py`), each step a separate function: signal at day *i*'s close →
position (long/flat, long/short, or volatility-targeted) → execution at the **next open**, held
open-to-open (same-close execution is available but labelled optimistic) → accounting with
one-way costs per unit traded, short-borrow cost and a cash rate → CAGR, Sharpe, Sortino,
drawdown, turnover, exposure, and alpha/beta against SPY with Newey–West standard errors.
Strategies that are effectively buy-and-hold, beta-driven or cost-dominated are flagged
automatically.

---

## Further results

**Cross-asset and calendar features** (EXPERIMENTS.md FA1). Adding each group to the SPY-only
features, with identical rows, folds and seed: of 24 group-added model variants, one (LSTM +
gold) has a rank-IC interval excluding zero — about what chance predicts at 95 %. Adding all
31 features lowers Ridge's rank IC. The LSTM with calendar dummies is significantly worse than
the historical mean (overfitting).

![Rank IC with 95% intervals for Ridge, LightGBM and LSTM under nine feature sets; adding cross-asset or calendar groups does not move any model clearly above zero](docs/figures/fig4_feature_ablation.png)

**Model complexity** (EXPERIMENTS.md AR1–AR4, 3 seeds each). A GRU, a 16-unit single-layer LSTM
and an MLP on the flattened window do no better than the baseline LSTM, which does no better than
Ridge. The MLP is the least stable: rank IC 0.068 [0.020, 0.116] in one seed, but significantly
*worse* than the historical mean in another (OOS R² −3.8 %). AdamW with weight decay and gradient
clipping changed almost nothing, because the best validation epoch was epoch 1 in most folds —
validation loss only rises with further training, which is what fitting noise looks like.

**Other features and targets** (FS1, TG1–TG5). Twelve further scale-free indicators (ATR, MACD,
range-based and downside volatility, relative volume, overnight/intraday returns) add nothing.
Forecasting 5-day returns gives Ridge an OOS R² point estimate of +1.2 % with an interval of
[−0.8, 3.2] %; at 20 days every model is significantly worse than the historical mean (only ~80
independent observations). Subtracting a point-in-time drift estimate from the target, or using log
returns, changes nothing material. Across these ~80 additional comparisons, the few intervals that
exclude the null — in both directions — are about as many as chance predicts.

**Sensitivity of the backtest.** No model strategy beats buy-and-hold's Sharpe under
same-close or next-open execution, long/flat, long/short or volatility targeting. Long/short is
worse than long/flat for every model (shorting a rising market). Cutting costs to 1 bp lifts
Ridge and logistic regression to Sharpe 0.79–0.80 — still below buy-and-hold.

## Limitations

- **No untouched holdout.** The data end in November 2017. 2016-08 → 2017-11 was used during
  debugging and is excluded from headline numbers. The 2010–2016 period was not used for any
  decision in the corrected pipeline, but the original course project's choices predate it.
  A confirmatory test needs post-2017 data and pre-specified hypotheses.
- **Multiple comparisons.** Intervals are per model, without correction across the ~20+
  comparisons.
- **Data scope.** No actual Treasury yields, VIX or macroeconomic data (ETF proxies only); ETFs
  launched after 2007 (HYG, UUP, VXX) are excluded to keep folds comparable. Daily data only.
- **Backtest simplifications.** Flat bps costs (no market-impact model), cash rate 0, trading
  thresholds equal to the classification thresholds.
- **Seeds** vary model randomness only, not the data.
- **Origin.** The project began as a group course project (CS3244, Group 27) in a notebook with
  its own inline implementation. That notebook is not included in this repository (the findings
  notebook explains each of its issues); it used the
  original features, scaling and alignment described in
  [What was wrong](#what-was-wrong-with-the-original-pipeline-and-why-it-matters), so its numbers
  differ from — and are superseded by — the `src/` pipeline described here.

---

## Repository structure

```
src/spy_return_prediction/
    config.py        every hyperparameter as typed dataclasses; walk-forward settings
    data.py          Kaggle loading (SPY with a labelled synthetic fallback for tests/CI; other ETFs, no fallback)
    features.py      scale-free features, chronological split, train-only scaling, LSTM sequences
    cross_asset.py   cross-asset and calendar feature groups
    models.py        LSTM/GRU/MLP models, losses, training (Adam/AdamW, clipping, early stopping),
                     gate-saturation diagnostic, LightGBM/ridge/logistic wrappers
    experiment.py    fit every model and baseline on one split -> aligned predictions
    walkforward.py   yearly expanding-window folds, purging, pooled/per-fold summaries
    evaluate.py      forecast, direction and probability metrics; significance tests; block bootstrap
    backtest.py      signals, execution, accounting, performance and attribution
scripts/
    walk_forward.py          primary evaluation
    backtest.py              backtest saved walk-forward predictions (no retraining)
    feature_ablation.py      feature-group ablation
    run_pipeline.py          single 70/20/10 split report (exploratory)
    seed_sweep.py            multi-seed summary for one configuration
    oos_r2_decomposition.py  split OOS R^2 into level and timing
    compare_runs.py          side-by-side table of saved walk-forward runs
    distribution_shift.py    per-fold feature shift diagnostics
    make_figures.py          README figures, drawn from results/ only
    build_findings_notebook.py  regenerates notebooks/SPY_findings.ipynb
    smoke_test.py            fast end-to-end check (CI)
notebooks/SPY_findings.ipynb  guided walkthrough of the findings, with checks
docs/figures/    README figures
tests/           100 tests
results/         raw outputs of every recorded experiment
EXPERIMENTS.md   every experiment: hypothesis, command, results, conclusions, limitations
PROGRESS.md      requirement status, known issues, next tasks
```

## Reproducing the results

The environment is managed with [uv](https://docs.astral.sh/uv/) (Python 3.12). On Windows and
Linux, `pyproject.toml` pulls CUDA builds of PyTorch from the PyTorch package index.
`pip install` ignores that setting and installs a CPU-only build on Windows, which still works
but trains the LSTM on the CPU.

```bash
uv sync --all-extras                      # create .venv from uv.lock
uv run pytest -q                          # 100 tests
uv run python scripts/smoke_test.py       # quick end-to-end check

uv run python scripts/walk_forward.py --tag WF1_relative --seeds 42 1 2   # headline table (~1 min/seed on an RTX 4090)
uv run python scripts/backtest.py                                         # backtest table (seconds)
uv run python scripts/feature_ablation.py --tag FA1                       # cross-asset ablation (~6 min)
uv run python scripts/distribution_shift.py                               # feature shift report (seconds)
uv run python scripts/walk_forward.py --tag AR1_gru --architecture gru --seeds 42 1 2     # e.g. an architecture variant
uv run python scripts/walk_forward.py --tag TG1_h5 --horizon 5                            # e.g. a 5-day target
uv run python scripts/compare_runs.py WF1_relative AR1_gru TG1_h5                         # compare saved runs
uv run python scripts/make_figures.py                                     # README figures from results/
```

The first run downloads the Kaggle dataset through `kagglehub`; depending on your setup this may
need [Kaggle API credentials](https://www.kaggle.com/docs/api). The unit tests use synthetic
fixtures, and without the data the smoke test falls back to a clearly labelled synthetic price
series. The research scripts
refuse to run on synthetic data, so a missing download can never be mistaken for a real result.

## Implementation details that are tested, not assumed

- **No look-ahead:** future-perturbation tests for SPY features, cross-asset features, benchmark
  signals and backtest accounting; LSTM windows end on the forecast row; walk-forward purge gaps
  are checked for 1-, 5- and 20-day horizons.
- **Train-only scaling:** `test_scale_features_fits_only_on_train_not_val_or_test` checks the
  scaler's learned statistics against the training split directly.
- **Backtest accounting:** an always-long strategy equals buy-and-hold minus one entry cost;
  each execution mode uses the documented price interval.
- **Significance tests have power in both directions:** McNemar and Diebold–Mariano each have a
  "detects an engineered difference" and a "finds no difference between equal models" test.
- **LSTM port:** the PyTorch model's parameter count (32,545) is pinned
  (`test_lstm_parameter_count_matches_expected_architecture`); the 384-parameter difference from
  the original Keras model (32,161) is PyTorch's two bias vectors per gate.
  `test_early_stopping_restores_best_epoch_weights_not_final_epoch` checks that early stopping
  restores the best epoch, not the last.
- **Seeding order:** seeding *after* constructing a PyTorch model does not fix its initial weights;
  `train_lstm`'s docstring and tests document the correct order.
- **Library versions:** LightGBM's `fit()` uses the long-standing `eval_set=` argument (newer
  `eval_X=` breaks on LightGBM 4.5); a spurious upstream feature-names warning
  ([microsoft/LightGBM#6934](https://github.com/microsoft/LightGBM/issues/6934)) is suppressed
  narrowly, and the suite passes with `pytest -W error::UserWarning`.
