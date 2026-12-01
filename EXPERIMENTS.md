# EXPERIMENTS.md

All experiments: real Kaggle SPY data (2005-02-25 → 2017-11-10), chronological split
70/20/10 → train 2205 / val 630 / test 316 rows, **test 2016-08-11 → 2017-11-09**
(56.0–56.2% up days). Default `PipelineConfig` hyperparameters (LSTM 64/32, dropout 0.2,
Adam 1e-3, ≤50 epochs, patience 10, Huber δ=1.0 on ±100-scaled target; LightGBM ≤500
trees, lr 0.03, 15 leaves, early stopping 30). Backtest: long if "up" else flat,
signal and execution at the same day's close, 5 bps per position change.
Runtime ≈ 14 s per full run on the RTX 4090.

**Defaults changed at E7** (milestone M2): `scaler="standard"` (was MinMax ±100) and LSTM
Huber δ = 1.345 × train return std in return units (was 1.0 in MinMax-scaled units ≈ 0.12%).
E0–E4 used the old defaults; E5 reproduces them under the refactored code.

**Status of all results: exploratory.** The test window has been inspected repeatedly,
results come from one window, and many models/configs are compared on it. Nothing
here is a confirmatory finding.

---

## E0 — Original pipeline (raw price-level features, original alignment)
- **Hypothesis:** baseline reproduction of the notebook-equivalent `src` pipeline.
- **Code state:** before any fixes this session (LSTM window ending at day i−1, base
  close Close[i−1], McNemar zero-disagreement bug present). Not re-runnable as-is:
  that alignment code has been corrected. Numbers transcribed from the session log.

| Model | DirAcc | Net Sharpe | % days invested |
|---|---|---|---|
| Buy-and-hold | — | 2.012 (gross) | 100% |
| LSTM | 56.19% | 2.007 | 100% |
| LightGBM (stopped at 2 trees) | 56.19% | 2.007 | 100% |
| Linear Regression | 41.90% | 0.036 | 9.8% |

- **Conclusion:** LSTM and LightGBM reduce to "always up"; their 56% accuracy is the up-day
  base rate and their Sharpe is buy-and-hold's.

## E1 — Scale-free features + classifiers (original alignment)
- **Change vs E0:** `dist_sma_*`, `true_range_pct`; added balanced LightGBM/LSTM classifiers.
- **Code state:** intermediate (alignment not yet fixed; McNemar fix applied). Transcribed.
- LightGBM classifier: BalAcc 0.518, AUC 0.508, 36.8% up; LSTM classifier: BalAcc 0.494, AUC 0.504.
  Regressors still 100% "up". Superseded by E2/E3.

## E2 — Legacy features, corrected alignment (seed 42)
- **Command:** `uv run python scripts/run_pipeline.py --feature-set legacy`
- **Raw output:** `results/2026-12-01_alignment-fixed_legacy.txt`

## E3 — Scale-free features, corrected alignment (seed 42)
- **Command:** `uv run python scripts/run_pipeline.py`
- **Raw output:** `results/2026-12-01_alignment-fixed_relative.txt`

| Model (seed 42) | E2 legacy BalAcc / AUC / %Up | E3 relative BalAcc / AUC / %Up |
|---|---|---|
| Always up | 0.500 / — / 100% | 0.500 / — / 100% |
| Linear Regression | 0.472 / 0.453 / 9.8% | 0.482 / 0.471 / 51.9% |
| LightGBM regressor | 0.500 / 0.487 / 100% | 0.500 / 0.501 / 100% |
| LSTM regressor | 0.500 / 0.524 / 100% | 0.500 / 0.550 / 100% |
| LightGBM classifier | **0.564 / 0.582** / 31.6% | 0.516 / 0.504 / 37.0% |
| LSTM classifier | 0.464 / 0.503 / 39.9% | 0.521 / 0.528 / 3.8% |

Return R²: LR −0.202 (legacy) vs −0.068 (relative); LightGBM −0.003 vs +0.001; LSTM −0.005 vs −0.000.
No model's McNemar test against always-up is significant in the positive direction.

## E4 — Seed sweep (seeds 1–5, + 42 from E2/E3), same window
- **Command:** loop of `run_pipeline.py --feature-set {legacy,relative} --seed {1..5}`
- **Raw output:** `results/2026-12-01_seed-sweep_classifiers.txt`
- The seed changes only model randomness (init, bagging); the data window is fixed, so this
  measures optimisation variance, **not** sampling variance.

| Mean over 6 seeds | Legacy | Relative |
|---|---|---|
| LightGBM classifier AUC | 0.550 (range 0.501–0.582) | 0.513 (0.491–0.539) |
| LightGBM classifier BalAcc | 0.534 | 0.518 |
| LSTM classifier AUC | 0.511 | 0.512 |
| LSTM classifier BalAcc | 0.503 | 0.517 |
| LSTM regressor return R² | −0.015 | +0.010 |
| LSTM regressor AUC (of predicted return) | 0.540 | 0.539 |

- **Observations:**
  1. Scale-free features did **not** improve LightGBM classifier discrimination on this window;
     the legacy set scored higher in 5 of 6 seeds. Possible explanations, none tested yet:
     (a) chance on one 316-day window (AUC s.e. ≈ 0.03 at this n), (b) price level proxying
     the 2016–17 low-volatility regime, (c) other features behaving differently once SMA
     splits stop absorbing variance. Requires walk-forward (M4) before any conclusion.
  2. The LSTM classifier is unstable: % predicted up ranges 3.8%–94.3% across seeds.
  3. Regression models still predict "up" on ~100% of days, but their predicted returns rank
     days with AUC ≈ 0.54 — some ordering information may exist even though the 0 threshold
     is never crossed. Not significant on its own; worth testing across folds.
- **Conclusion:** no evidence yet of predictive value beyond drift. Feature-set choice is unresolved.
- **Limitations:** single window, already-seen test set, many comparisons, no CIs.

---

## M2 — refactor check, loss and scaling ablation (E5–E9)

Code: `experiment.fit_and_predict` (all models + baselines on one split), metrics vs the
point-in-time expanding historical mean. Same window, seeds {42, 1, 2, 3, 4, 5}.
Command pattern: `uv run python scripts/seed_sweep.py --tag <ID> [flags]`; per-seed CSV and
printed summary in `results/<ID>.csv|.txt`. ~65 s per 6-seed sweep.

**Diagnosis verified before the runs** (real data): MinMax target scale = 820.8 units per
1.0 of return, so the old Huber δ = 1.0 scaled = **0.122 %** in return units, against a train
daily-return std of 1.346 %; **85.1 %** of train returns exceed it → the loss was ~MAE → median.

| ID | Scaler | LSTM loss | Flags |
|---|---|---|---|
| E5 | minmax | Huber δ = 0.0012183 (= old δ, reproduces E3) | `--scaler minmax --huber-delta 0.0012183` |
| E6 | minmax | Huber δ auto (1.345σ) | `--scaler minmax` |
| E7 | standard | Huber δ auto — **new default** | (none) |
| E8 | standard | MSE | `--loss mse` |
| E9 | standard | MAE | `--loss mae` |

**Refactor check:** E5 seed 42 LSTM AUC 0.5504 and 100 % "up" = E3's 0.550 / 100 %. ✔
(Seed-42 rows of `results/E5_minmax_huber-legacy.csv`.)

LSTM regressor, mean (min–max) over 6 seeds:

| ID | OOS R² vs hist. mean | Rank IC | BalAcc | % days "up" | Gate saturation (init → trained) | Best epoch |
|---|---|---|---|---|---|---|
| E5 | 0.49 % (−1.66–1.20) | 0.063 (0.052–0.081) | 0.500 | 100 % | 65 % → 82 % | 33 |
| E6 | 0.70 % (0.16–1.84) | 0.078 (0.038–0.127) | 0.500 | 100 % | 65 % → 80 % | 22 |
| E7 | **1.56 % (0.87–2.19)** | **0.101 (0.051–0.121)** | 0.506 | 90 % (80–100) | **0 % → 0 %** | 5.5 |
| E8 | 1.21 % (0.87–1.66) | 0.086 (0.047–0.110) | 0.499 | 91 % | 0 → 0 | 5.8 |
| E9 | 0.98 % (0.74–1.12) | 0.089 (0.056–0.144) | 0.500 | 99 % | 0 → 0 | 3.7 |

"Gate saturation" = share of first-layer LSTM gate pre-activations (input term) with |z| > 5,
where sigmoid′ < 0.007 (`models.lstm_gate_saturation`).

Other models (seed-independent unless noted), E7 configuration:

| Model | OOS R² | Rank IC | BalAcc | AUC | % up |
|---|---|---|---|---|---|
| Historical median (expanding) | 0.29 % | −0.140 | 0.500 | 0.409 | 100 % |
| Ridge (α = 10⁴ chosen on val) | 1.34 % | 0.118 | 0.501 | 0.553 | 81 % |
| LightGBM regressor (6 seeds) | 0.24 % | 0.022 | 0.500 | 0.506 | 98 % |
| LSTM clf balanced (6 seeds) | — | — | 0.515 | 0.521 | 48 % (22–69) |
| Logistic (val-chosen C=0.01) | — | — | 0.554 | 0.552 | 37 % |

Full single-run report (all 17 models, probability metrics): `results/E7_run_pipeline_seed42.txt`.

**OOS R² decomposition** (`scripts/oos_r2_decomposition.py`, seed 42,
`results/E7_oos-r2_level-vs-timing_seed42.txt`). The test window's mean daily return (0.062 %)
exceeded the historical mean (0.035 %), so a forecast can earn positive OOS R² from its
constant *level* alone:

| Model | Total | Level (constant at own mean) | Timing (vs that constant) | Rank IC |
|---|---|---|---|---|
| Historical median | 0.29 % | 0.33 % | −0.04 % | −0.140 |
| LSTM | 1.89 % | 0.32 % | 1.57 % | 0.121 |
| Ridge | 1.34 % | −0.32 % | 1.65 % | 0.118 |
| LightGBM | 0.36 % | 0.06 % | 0.29 % | 0.023 |

**Conclusions (exploratory):**
1. The mis-scaled Huber loss was real, but fixing it alone (E5→E6) barely changed the LSTM:
   with MinMax ±100 inputs, **65–82 % of gate pre-activations are saturated** — confirmed,
   not assumed — and the model stays at "always up".
2. Standardised inputs (E7) remove saturation entirely; the LSTM then trains in ~5 epochs
   instead of ~25, stops calling "up" every day, and has the best rank IC of the LSTM variants.
   Loss choice matters as theory predicts: MAE (E9) drifts back toward the median and 99 % "up".
3. **A regularised linear model (Ridge) matches the LSTM** (rank IC 0.118 vs 0.121; timing
   R² 1.65 % vs 1.57 %). There is no evidence that the LSTM's extra complexity adds anything.
4. The best rank ICs (~0.12) are ~2.1 × the no-signal standard error (1/√316 ≈ 0.056, which
   ignores autocorrelation). With >10 models compared on one already-seen window, this is
   **not** evidence of predictive signal; Diebold-Mariano p-values vs the historical mean are
   0.10 (Ridge) and 0.12 (LSTM). Walk-forward evaluation across many windows (M4) is the test.
5. Scaler changes also moved LightGBM and Ridge even though LightGBM's splits are invariant
   to monotone feature transforms: the **target** scaler changes the scale of LightGBM's leaf
   values relative to its fixed L1/L2 penalties, and ridge's penalty depends on feature scale.
6. Unweighted and balanced logistic regression made identical calls once each had a
   validation-chosen threshold; class weighting mainly distorts the probabilities
   (mean P 0.509 vs actual up-rate 0.560), it does not add discrimination.

**Limitations:** single fixed window; seeds vary optimisation only; many comparisons;
the test window has been used for diagnosis; no confidence intervals yet.

---

## M4 — Walk-forward evaluation (WF1, WF2)

**Design** (`walkforward.py`, `scripts/walk_forward.py`): expanding window, one test fold per
calendar year 2010–2017 (8 folds), validation = the 252 rows before each test year, purge gap
= horizon − 1 rows (0 for the 1-day target; tested for h = 1, 5, 20). Every model retrained from
scratch per fold via `experiment.fit_and_predict`. Pooled metrics with moving-block bootstrap
95 % CIs (block 20 days, 1000 reps). **Clean subset** = 2010-01-04 → 2016-08-10, 1662 test days
(55.1 % up), excluding the contaminated original test window. ~50 s per seed.

- WF1: `uv run python scripts/walk_forward.py --tag WF1_relative --seeds 42 1 2`
- WF2: `uv run python scripts/walk_forward.py --tag WF2_legacy --feature-set legacy --seeds 42 1 2`
- Outputs: `results/WF{1,2}_*.txt` (printed tables), `results/WF*_seed*_{predictions,folds,summary_clean,summary_all}.csv`.

Clean subset, seeds 42 / 1 / 2 (Ridge, LR and logistic are deterministic):

| Model | WF1 scale-free: OOS R² % | WF1 rank IC [95 % CI] | WF2 legacy: OOS R² % | WF2 rank IC [95 % CI] |
|---|---|---|---|---|
| Linear Regression | −1.49 [−3.90, 0.42] | 0.012 [−0.04, 0.06] | **−4.14 [−8.21, −1.05]** | 0.031 [−0.02, 0.08] |
| Ridge | 0.23 [−0.35, 0.74] | **0.042 [0.006, 0.081]**, 6/7 folds > 0 | −0.30 [−1.08, 0.30] | **0.051 [0.013, 0.096]**, 7/7 |
| LightGBM | 0.07 / 0.20 / −0.12 | 0.029 / 0.006 / 0.009 | −0.04 / −0.03 / −0.13 | −0.004 / −0.025 / −0.012 |
| LSTM | 0.06 / 0.11 / −0.02 | 0.014 / 0.016 / 0.008 (all CIs ∋ 0) | **−2.21 / −1.72 / −1.43** | −0.001 / 0.026 / 0.006 |

| Classifier (clean) | WF1 BalAcc / AUC (3 seeds) | WF2 BalAcc / AUC (3 seeds) |
|---|---|---|
| Logistic (balanced) | 0.518 [0.49, 0.54] / 0.501 | 0.499 / 0.512 |
| LightGBM clf (balanced) | 0.485–0.501 / 0.478–0.492 | 0.487–0.513 / 0.482–0.490 |
| LightGBM clf (unweighted) | 0.489–0.502 / 0.473–0.497 | 0.504–0.509 / 0.482–0.491 |
| LSTM clf (balanced) | 0.480–0.487 / 0.467–0.480 | 0.488–0.495 / 0.489–0.512 |

Every balanced-accuracy CI contains 0.5; no classifier's AUC exceeds 0.512 on clean data.
Baselines: the expanding historical mean's own rank IC is −0.048 [−0.097, −0.007] — a CI
excluding zero for a forecast with no economic content, a reminder that rank-IC CIs alone
are not evidence of signal. Small McNemar p-values in the tables mean *worse* than always-up
(accuracy below the 55.1 % up-rate), not better.

**Conclusions:**
1. **The single-window results did not generalise.** The LSTM's rank IC of 0.12 on the
   2016–17 window (E7) falls to ≈ 0.01 with CIs containing 0 across 2010–2016; its OOS R² is
   indistinguishable from the historical mean. The E4 finding that legacy features gave the
   LightGBM classifier AUC ≈ 0.55 also vanishes (AUC 0.48–0.49 in walk-forward).
2. **Feature-set question resolved in favour of scale-free features**, but for a different
   reason than discrimination: with legacy (price-level) features, Linear Regression
   (OOS R² −4.1 %, CI excludes 0) and the LSTM (−1.4 % to −2.2 %; CI excludes 0 in 2 of 3
   seeds, DM p 0.001 / 0.008 / 0.060) become *worse* than the historical mean — the extrapolation failure the fix was meant to remove.
   With scale-free features no model is significantly worse or better than the benchmark.
3. **No model shows predictive value beyond drift.** No OOS R² CI excludes zero on the
   positive side; no balanced-accuracy CI excludes 0.5; classifier AUCs ≤ 0.51.
4. **One weak, unconfirmed pattern:** Ridge's rank IC is 0.04–0.05 with CIs excluding zero
   under both feature sets and positive in 6/7–7/7 folds, but its OOS R² is ≈ 0 and its
   balanced accuracy ≈ 0.50, so the ordering information is too small to matter as a forecast.
   About 20 model × feature-set combinations were compared, so one or two CIs excluding zero
   is expected by chance. Treat it as a hypothesis for a pre-specified test on new data,
   not as a result.
5. The LSTM adds nothing over linear models; complexity is not justified on this data.

**Limitations:** the 2010–2016 period was not used for any decision in this session, but the
original notebook's 70/20/10 split used 2014-02 → 2016-08 as validation, and feature and
model choices date from that work; data ends 2017-11, so no untouched holdout exists.
Bootstrap CIs are per model (no multiple-comparison correction). The seed varies model
randomness only.

---

## M6 — Backtest of walk-forward predictions (BT1)

**Design** (`backtest.py`, `scripts/backtest.py`): saved WF1 predictions (no retraining);
signal at day i's close; **next-open execution** (fill Open[i+1], hold to Open[i+2]) as the
executable default, same-close execution as an optimistic variant; long/flat, long/short and
volatility-targeted (10 % annual, trailing 21-day vol, max 1×) positions; 5 bps one-way cost
per unit traded; 25 bps/yr short borrow; cash rate 0 (Sharpe = raw return / vol; T-bills
were ~0 % in 2010–15, so this flatters all strategies roughly equally). Prices appear
dividend-adjusted (2017-11-10 close = actual SPY close; 2005 prices ≈ 13 % below actual).
Alpha/beta: OLS of daily strategy returns on buy-and-hold returns under the same execution,
Newey-West SEs. Benchmarks: buy-and-hold, cash, 12-month time-series momentum, 1-day mean
reversion.

- Commands: `uv run python scripts/backtest.py [--predictions results/WF1_relative_seed{42,1,2}_predictions.csv] [--subset clean|all] [--cost-bps 1]`
- Outputs: `results/BT1_WF1_relative_*.txt`, `results/WF1_relative_seed*_backtest_{clean,all}.csv`

**Clean period 2010-01-04 → 2016-08-10, next-open, long/flat, 5 bps (seed 42; seeds 1/2 in brackets for seed-dependent models):**

| Strategy | CAGR | Sharpe | MaxDD | % invested | Turnover/yr | Costs/yr | Beta | Alpha/yr (t) |
|---|---|---|---|---|---|---|---|---|
| Buy-and-hold | 12.36 % | **0.834** | −20.2 % | 100 % | 0.2 | 0.01 % | 1.00 | — |
| Momentum (12m) | 8.54 % | 0.632 | −20.2 % | 94 % | 6.8 | 0.34 % | 0.91 | −2.39 % (−1.49) |
| Mean reversion (1d) | −0.75 % | −0.004 | −21.3 % | 44 % | 126.6 | 6.33 % | 0.59 | −7.67 % (−2.83) |
| Ridge | 6.93 % | 0.603 | −15.1 % | 51 % | 59.0 | 2.95 % | 0.65 | −0.84 % (−0.29) |
| LightGBM | 7.41 % | 0.569 [0.802 / 0.654] | −19.4 % | 89 % | 37.1 | 1.86 % | 0.87 | −2.99 % (−1.42) [t 0.30 / −0.79] |
| LSTM | 9.28 % | 0.734 [0.958 / 0.782] | −17.6 % | 79 % | 11.7 | 0.58 % | 0.74 | 0.20 % (0.08) [t 1.24 / 0.37] |
| Logistic (balanced) | 6.05 % | 0.545 | −21.7 % | 49 % | 77.8 | 3.89 % | 0.62 | −1.35 % (−0.46) |
| LightGBM clf (balanced) | 4.21 % | 0.381 [0.078 / 0.606] | −18.2 % | 66 % | 59.6 | 2.98 % | 0.72 | −4.28 % (−1.52) |
| LSTM clf (balanced) | 3.11 % | 0.322 [0.650 / 0.357] | −17.7 % | 45 % | 26.1 | 1.30 % | 0.57 | −3.56 % (−1.30) |

Sensitivity (seed 42, clean): no model strategy exceeds buy-and-hold's Sharpe under any of
{same-close, next-open} × {long/flat, long/short, vol-targeted}; long/short is worse than
long/flat for every model (shorting a rising market). With costs cut to 1 bp, Ridge and
balanced logistic rise to Sharpe 0.79–0.80 (alpha t 0.51 / 0.59) — still below buy-and-hold.
Over all days incl. the contaminated window, buy-and-hold Sharpe 0.921, best model (LSTM) 0.768.

**Conclusions:**
1. **No strategy built on these models beats buy-and-hold** on a risk-adjusted basis, and no
   model alpha is statistically significant (largest t = 1.24, LSTM seed 1 — one of 3 seeds,
   with the other two at 0.08 and 0.37).
2. Lower volatility and drawdowns of the model strategies come from **being out of the market
   11–55 % of the time** (beta 0.57–0.87), not from timing: alpha ≈ 0 or negative.
3. **Costs matter**: the high-turnover models (Ridge, logistic: 59–78× capital per year) lose
   ~3–4 %/yr to 5 bps costs. The weak Ridge rank-IC from WF1 is not economically exploitable.
4. The simple benchmarks behave as expected: 12-month momentum mostly stays invested and lags;
   1-day mean reversion is destroyed by turnover (t = −2.83).
5. One seed's LSTM Sharpe above buy-and-hold is within seed-to-seed variation; reporting only
   that seed would be cherry-picking.

**Limitations:** cash rate 0; no slippage model beyond the flat bps cost; trading thresholds
are the classification thresholds (no separate validation-chosen trading threshold — the
validation predictions are not saved yet); dividends assumed included via adjusted prices
(not independently verified against a total-return series).

---

## M5 — Cross-asset and calendar feature-group ablation (FA1)

**Hypothesis:** information from other markets (rates, credit, gold, relative equity
performance, sector rotation, stock–bond correlation) or calendar effects improves next-day
SPY forecasts over SPY-only features.

**Design** (`cross_asset.py`, `scripts/feature_ablation.py`): ETFs from the same Kaggle
dataset (same vendor, adjustment and trading calendar as SPY); aligned with backward
`merge_asof` (5-day tolerance, past values only); calendar facts of the next trading day from
the exchange calendar. Excluded for late inception (would break comparability with WF1's
2010 first test year): HYG, UUP, VXX. No rates/VIX index data in this dataset — ETF returns
are used as proxies. Every variant uses **the same rows** (common sample 2005-05-26 →
2017-11-09, 3137 rows), the same 8 walk-forward folds and seed 42; clean subset = 1662 test
days 2010-01-04 → 2016-08-10. ~40 s per variant.

| Group | Features (all 21-day unless noted) |
|---|---|
| rates | TLT 5d & 21d return; TLT − SHY return (curve proxy) |
| credit | LQD − IEF return (IG credit spread proxy) |
| gold | GLD 5d & 21d return |
| equity_relative | IWM, QQQ, EFA, EEM each minus SPY |
| sectors | XLF − SPY, XLE − SPY, (XLU+XLP)/2 − (XLY+XLK)/2 |
| stock_bond_corr | 63-day correlation of SPY and TLT daily returns |
| calendar | next trading day's weekday (Mon–Thu dummies), turn-of-month flag |

- Command: `uv run python scripts/feature_ablation.py --tag FA1`
- Outputs: `results/FA1_seed42.txt`, `results/FA1_ablation_clean.csv`, per-variant
  `results/FA1_<variant>_seed42_{predictions,summary_clean}.csv`

**Rank IC [95 % CI], clean subset:**

| Variant | Ridge | LightGBM | LSTM |
|---|---|---|---|
| base | 0.041 [0.005, 0.081] | 0.013 [−0.037, 0.065] | 0.019 [−0.016, 0.059] |
| +rates | 0.044 [0.004, 0.085] | −0.009 | 0.018 |
| +credit | 0.041 [0.005, 0.082] | 0.014 | 0.033 [−0.004, 0.076] |
| +gold | 0.023 | −0.018 | **0.048 [0.009, 0.092]** |
| +equity_relative | 0.047 [0.008, 0.085] | 0.023 | 0.003 |
| +sectors | 0.032 | 0.004 | 0.011 |
| +stock_bond_corr | 0.039 [0.003, 0.078] | −0.013 | 0.004 |
| +calendar | 0.032 | −0.003 | 0.004 |
| +all (31 features) | 0.034 [−0.003, 0.074] | 0.001 | 0.021 |

**OOS R² % vs historical mean:** every CI contains 0 except LSTM +calendar,
**−1.56 [−3.02, −0.29]** (significantly worse). Best point estimate: LightGBM +equity_relative 0.24.

**Classifiers:** every balanced-accuracy CI contains 0.5 (range 0.473–0.519); AUC 0.467–0.511.

**Conclusions:**
1. **No feature group adds predictive value.** Of 24 group-added return-model variants, one
   (LSTM +gold) has a rank-IC CI newly excluding zero — about what chance predicts at 95 %
   (24 × 0.05 ≈ 1.2) — and its OOS R² CI contains 0. Ridge's rank IC moves only within
   0.023–0.047 across groups (base 0.041; +equity_relative 0.047 and +rates 0.044 are the
   highest point estimates, each well inside the others' CIs); with all groups it falls to
   0.034 and its CI includes zero.
2. Adding features mostly **adds variance**: the LSTM's OOS R² turns negative with most groups,
   significantly so with the 5 calendar dummies — a small-data overfitting signature.
3. The cross-asset information tested here is already priced into SPY by the next day, at
   least at the precision 1662 daily observations can resolve.
4. Deliberately **not** done: re-running more seeds or tweaking the gold features to chase the
   LSTM +gold result. That would be searching the test folds for a significant cell. If it is
   of interest, it is a hypothesis to pre-register and test on post-2017 data.

**Limitations:** one seed for the stochastic models (Ridge/logistic are deterministic); ETF
proxies, not actual yields/VIX; no publication-lag issues arise (market closes only, no
macro releases), but no macro data were tested either; 7 groups × 6 models is a multiple-
comparisons setting with no formal correction.

---

## M1 — Distribution-shift diagnostics (SH1)

`uv run python scripts/distribution_shift.py` → `results/SH1_distribution_shift.{csv,txt}`; figure
`docs/figures/fig5_distribution_shift.png`. Per walk-forward fold (test years 2010–2017), each
feature's test-year rows vs that fold's training rows. 3201 raw rows → 3151 after warm-up and
target drop; 0 missing and 0 infinite feature values.

| Feature set | Test rows outside training range (mean / worst fold) | mean \|SMD\| | mean KS |
|---|---|---|---|
| Legacy price-level (`sma_5/10/20/50`, `true_range`) | 47 % / 80 % (each SMA: 59 % / 100 %) | 2.06 | 0.70 |
| Default scale-free (12) | 0.2 % / 0.9 % | 0.14 | 0.14 |
| Extended scale-free (+12) | 1.7 % / 10.8 % | 0.22 | 0.22 |

Per fold, the raw SMAs are 0 % outside in 2010–2012 (SPY still below its 2007 peak) and
89–100 % from 2013 (new all-time highs absent from every training year) — the mechanism behind
the original pipeline's constant predictions. In the extended set only volatility features shift
noticeably (ATR / Parkinson: 7.5 % mean, 43–44 % worst fold): genuine volatility regimes, not an
artefact of the price level. The dollar `true_range` barely leaves its range (0.1 %) because the
2008 crisis produced dollar ranges as large as later ones, yet its KS of 0.16 shows its
distribution still drifts.

---

## M3 — Sequence architectures and training upgrades (AR1–AR4)

Walk-forward, clean subset (1662 days), seeds 42 / 1 / 2, everything else at defaults.
Commands: `uv run python scripts/walk_forward.py --tag <ID> --seeds 42 1 2 <flags>`; comparison
table `uv run python scripts/compare_runs.py WF1_relative AR1_gru AR2_lstm16 AR3_mlp AR4_adamw_clip`
→ `results/M3_M2_experiments_summary.txt`.

| ID | Sequence model | Flags | Rank IC (seeds 42 / 1 / 2) | OOS R² % (42 / 1 / 2) | Classifier BalAcc |
|---|---|---|---|---|---|
| WF1 | LSTM 64→32 (baseline) | — | 0.014 / 0.016 / 0.008 | 0.06 / 0.11 / −0.02 | 0.480–0.487 |
| AR1 | GRU 64→32 | `--architecture gru` | 0.020 / 0.017 / 0.012 | −0.60 / −0.54 / −0.55 | 0.475–0.495 |
| AR2 | LSTM, 1 × 16 units | `--architecture lstm_small` | 0.045 / 0.035 / 0.016 | 0.05 / −0.91 / −0.27 | 0.488–0.512 |
| AR3 | MLP on flattened window | `--architecture mlp` | **0.068 [0.020, 0.116]** / 0.015 / 0.030 | −0.98 / −2.34 / **−3.76 [−6.82, −1.07]** | 0.503–0.516 |
| AR4 | LSTM + AdamW (wd 0.01) + clip 1.0 | `--optimizer adamw --weight-decay 0.01 --grad-clip 1.0` | 0.014 / 0.012 / 0.008 | 0.06 / 0.21 / −0.02 | 0.480–0.487 |

Every balanced-accuracy CI contains 0.5 (AUC 0.466–0.517).

**Conclusions:**
1. **No architecture beats the baseline LSTM or the linear models.** Only one of 12
   architecture × seed rank ICs has a CI excluding zero (MLP seed 42), and the same MLP is
   *significantly worse* than the historical mean in another seed (OOS R² −3.76 %, DM p 0.041):
   the high-variance signature of a flexible model on noise.
2. **AdamW + clipping changed almost nothing** (seeds 42 and 2 match the baseline to 3 decimals).
   The logged pre-clip gradient norms show clipping did activate (max 0.7–9.5 per fold), but the
   best validation epoch was **epoch 1 in most folds** (seed 42: 1, 2, 1, 1, 9, 1, 1, 27), so early
   stopping restored weights that had seen only one epoch (29–84 steps, depending on the fold) of
   occasional clipping and lr × weight-decay = 1e-5 shrinkage per step.
   That itself is informative: validation loss is lowest almost immediately and only gets worse
   with further training — consistent with there being no learnable signal.
3. Lower-capacity recurrent models (GRU, LSTM-16) are no better; neither is removing recurrence
   (MLP). The model class is not the bottleneck.

---

## M1/M2 — Extended features and alternative targets (FS1, TG1–TG5)

| ID | Change | Flags | Seeds |
|---|---|---|---|
| FS1 | 24 scale-free features (default 12 + 12 extended) | `--feature-set extended` | 42, 1, 2 |
| TG1 | 5-day simple return | `--horizon 5` | 42 |
| TG2 | 20-day simple return | `--horizon 20` | 42 |
| TG3 | 1-day drift-adjusted return | `--target drift_adjusted` | 42 |
| TG4 | 5-day drift-adjusted return | `--horizon 5 --target drift_adjusted` | 42 |
| TG5 | 1-day log return | `--target log` | 42 |

For h > 1, walk-forward purges h − 1 rows between blocks, the bootstrap block length is
max(20, 2h) and Diebold-Mariano uses max(5, h) HAC lags, because overlapping h-day targets are
autocorrelated. Benchmarks are the point-in-time historical mean/median of the same target.

Clean subset, seed 42 (FS1: 3 seeds):

| ID | Ridge rank IC / OOS R² % | LightGBM rank IC / OOS R² % | LSTM rank IC / OOS R² % | Best classifier BalAcc [CI] |
|---|---|---|---|---|
| WF1 (ref.) | 0.042 [0.006, 0.081] / 0.23 | 0.029 / 0.07 | 0.014 / 0.06 | Logistic 0.518 [0.492, 0.543] |
| FS1 | 0.036 [−0.003, 0.075] / 0.03 | 0.021 / 0.021 / −0.017 ; ≈ 0 | 0.032 / 0.023 / 0.025 ; −0.35 to 0.25 | all 0.487–0.502 |
| TG1 h5 | 0.041 [−0.036, 0.117] / 1.23 [−0.80, 3.20] | −0.028 / −0.92 | 0.019 / −1.58 | **LightGBM clf 0.538 [0.509, 0.570]**, AUC 0.512 |
| TG2 h20 | −0.111 / **−4.39 [−8.65, −0.44]** | −0.112 / **−3.91 [−7.30, −1.30]** | −0.054 / **−6.57 [−14.47, −0.04]** | all ≤ 0.511, CIs ∋ 0.5 |
| TG3 drift h1 | **0.040 [0.003, 0.080]** / 0.24 | −0.004 / 0.03 | 0.012 / −0.01 | Logistic / LightGBM clf 0.511 |
| TG4 drift h5 | 0.045 [−0.031, 0.125] / 1.31 [−0.78, 3.40] | −0.052 / −0.73 | 0.032 / −1.21 | LSTM clf **0.458 [0.422, 0.497]** (below chance) |
| TG5 log h1 | 0.037 [−0.000, 0.075] / 0.10 | −0.010 / 0.07 | 0.013 / 0.07 | Logistic 0.518 [0.492, 0.543] |

**Conclusions:**
1. **Extended features (FS1) add nothing.** Ridge's rank IC falls slightly (0.042 → 0.036, CI now
   includes 0); LSTM's rises slightly (≈ 0.01 → 0.03) but every CI contains 0 and OOS R² is ≈ 0.
2. **Longer horizons do not reveal signal.** At 5 days, Ridge's OOS R² point estimate is +1.2 %
   but its CI spans −0.8 to +3.2 %. At 20 days every model is *significantly worse* than the
   historical mean (Ridge, LightGBM, LSTM CIs all below zero): with 1662 overlapping 20-day
   targets there are only ~80 independent observations per run, and the models overfit them.
3. **Drift adjustment changes nothing material** (TG3 ≈ WF1; TG4 ≈ TG1), as expected: the
   point-in-time drift moves slowly, so subtracting it barely changes which days rank high.
   Removing drift does not create signal — the specification's warning holds.
4. **Log vs simple returns is immaterial** at a 1-day horizon (TG5 ≈ WF1).
5. **Multiple comparisons.** M3 + FS1 + TG produced ~80 model × configuration intervals. New
   configurations whose interval excludes the null in the *skill* direction: the MLP's rank IC
   (seed 42 only) and the LightGBM classifier at h = 5 (single seed); Ridge's drift-h1 rank IC is
   the same Ridge pattern already seen in WF1, not a new one. In the *wrong* direction: the MLP's
   OOS R² (seed 2), all three h = 20 regressors, and the LSTM classifier on drift-h5 (below
   chance). At 5 % per interval, ~4 false positives are expected by chance alone.
   **None of these is a finding**; the h = 5 LightGBM classifier would need its own
   pre-specified confirmation on new data.

**Not done, deliberately:** backtesting the multi-day targets. The backtest rebalances daily and
earns daily returns, so it would not double-count overlapping h-day returns, but with no forecast
skill there is nothing to monetise, and adding more strategy variants on the same window would
only add comparisons.
