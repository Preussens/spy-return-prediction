# SPEC.md — project specification (condensed, adapted to this repository)

Source: the user's "Comprehensive Audit, Refactoring and Improvement Specification",
supplied 2026-12-01. This is a condensed record of its requirements; section numbers
match the original so PROGRESS.md can reference them.

**Goal:** establish whether models predict SPY returns beyond unconditional market
drift, inside a reproducible, tested, documented research pipeline. A negative result
is acceptable; an invalid positive result is not. Do not add complexity to chase a
better backtest. Explain substantial decisions so the user can defend them.

**§0 Process.** Existing project: audit before changing; classify each requirement
COMPLETE / PARTIAL / NOT IMPLEMENTED / DEFECTIVE / NOT APPLICABLE; preserve working
code; extend rather than duplicate. CUDA is already fixed — verify, don't redo.
Priority: (1) maths/stats correctness, (2) leakage, (3) features & distribution shift,
(4) targets & losses, (5) baselines & evaluation, (6) out-of-sample generalisation,
(7) backtest validity, (8) tests, (9) efficiency, (10) docs, (11) extra complexity.

**§1 Audit.** Explain the pipeline end to end; locate defects; separate confirmed
defects from hypotheses; record metrics, configs and periods; preserve the original
failed experiment as a baseline; never overwrite historical results.

**§2 Features.** Replace price-level features with scale-free ones (Close/SMA−1,
Close/EMA−1, TR/Close, ATR/Close, MACD/Close, % momentum, Volume/rolling volume,
Bollinger position/bandwidth, realised vol). Consider multi-horizon returns, return
z-scores, EWM and downside vol, vol ratios, overnight vs intraday returns, range-based
vol. For each feature: definition, intuition, availability at prediction time, NaN /
stability, leakage, train/val/test distributions. Preprocessing: question MinMax
[−100,100]; consider Standard/Robust scaling and clipping for NNs; fit on train only;
don't scale for LightGBM unnecessarily; produce distribution-shift diagnostics.

**§3 Targets & losses.** Verify the drift / MSE-mean / MAE-median / mis-scaled Huber
diagnosis. Regression at horizons 1/5/10/20 days, simple or log returns; compare MSE,
MAE, correctly scaled Huber; inverse-transform before interpreting signs. Direction
classification with BCEWithLogits / LightGBM log-loss / logistic regression baseline;
compare unweighted vs balanced; validation-chosen thresholds; report calibration;
distinguish classification thresholds from trading thresholds. Drift-adjusted target
(future return − point-in-time expected return). Explicit, consistent timestamps for
features, signal, execution and forecast window; never label missing targets negative.

**§4 Baselines.** Prediction: zero, historical mean, rolling mean, historical median,
always-up, class-prior, logistic, linear, ridge. Trading: buy-and-hold, cash,
momentum, mean-reversion, exposure-matched. Same periods and targets for all.

**§5 LightGBM.** Regressor and classifier, configurable objective/metric, validation
early stopping on the relevant metric, regularisation, feature importance, prediction
distribution diagnostics, optional SHAP; investigate the 2-tree/constant-prediction
behaviour (leaf assignments); don't force trees; don't over-tune on a small val set.

**§6 LSTM.** Meaningful feature sequences; verify tensor shapes; AdamW + weight decay,
dropout, gradient clipping, val early stopping with best-weights restore, optional LR
schedule, seeds, learning curves, gradient-norm monitoring, prediction diagnostics,
train/eval modes, no_grad. Investigate (don't assume) gate saturation. Compare with
linear, MLP, GRU, smaller LSTM before adding complexity.

**§7 External data.** VIX, rates/yield curve, credit, bonds, gold, dollar, other
indices, sectors, calendar effects, cross-asset transforms — via a modular ingestion
layer with correct calendars/publication lags, no future back-filling, documented
sources, no silent synthetic substitution; evaluate by feature-group ablation.

**§8 Walk-forward.** Expanding/rolling windows; configurable val/test/retrain
frequency and horizons; per fold: point-in-time features, aligned targets, purging of
overlapping targets, train-only preprocessing, val-only model/threshold selection,
record predictions/metrics/metadata. Reserve an untouched holdout if possible, or
document that none exists.

**§9 Evaluation.** Regression: MSE/RMSE/MAE, OOS R² vs a meaningful baseline, Pearson
& Spearman IC, directional accuracy, prediction/actual mean & std, bias. Classification:
accuracy, balanced accuracy, precision/recall/F1, ROC-AUC, PR-AUC, log-loss, Brier,
confusion matrix, calibration, actual vs predicted positive rate. Reliability: per-fold
and aggregate metrics, regime breakdown, block bootstrap / HAC intervals, forecast
comparison tests, multiple-testing caution, exploratory vs confirmatory.

**§10 Backtest.** Separate prediction → signal → sizing → execution → accounting →
attribution. Long/cash, long/short, probability- or return-threshold signals,
vol-scaled sizing. Explicit signal/execution/holding timing; costs, slippage, turnover,
limits, cash return, borrow costs. Thresholds from validation only; correct handling
of overlapping multi-day positions. Metrics: cumulative return, CAGR, vol, Sharpe,
Sortino, max drawdown, Calmar, turnover, % invested, long/short/cash shares, exposure,
costs, benchmark-relative, alpha/beta vs SPY. Flag degenerate strategies (constant
positions, beta-only returns, gains that vanish after costs).

**§11 Tests.** Data integrity, feature correctness (scale invariance, rolling windows,
future-perturbation), target construction, validation framework (purging, train-only
fitting), model mechanics (shapes, finite loss, backward pass, checkpoints, CUDA),
backtest (alignment, costs, compounding, always-long == buy-and-hold), plus research
diagnostics kept separate from correctness tests.

**§12 Efficiency.** Keep the CUDA environment; confirm tensors/params on GPU; avoid
needless transfers; benchmark before optimising; keep LightGBM on CPU.

**§13 Architecture.** Refactor only where it helps correctness/maintainability; type
hints, config-driven runs, minimal duplication; no enterprise framework.

**§14 Experiments.** Controlled, one change at a time, same data/windows/seeds; record
ID, hypothesis, config, periods, seed, metrics, runtime, conclusions, limitations;
never cherry-pick or hide negative results; don't keep re-optimising on one test set.

**§15 Plots.** Distribution shift, correlations, predictions vs actuals, losses,
confusion/ROC/PR/calibration, importance, walk-forward and fold comparisons, equity
curves, drawdowns, rolling Sharpe/exposure, turnover — reproducible from saved outputs.

**§16–17 Docs.** README explains formulation, failure modes and the maths behind them;
maintain CLAUDE.md, SPEC.md, PROGRESS.md, EXPERIMENTS.md.

**§18 Review.** Before/after each change: understand, test, compare, review sceptically
(maths, leakage, shapes, stability, edge cases, misleading conclusions).

**§19 Milestones.** M0 audit · M1 data & features · M2 targets, losses, baselines ·
M3 models · M4 walk-forward · M5 external data · M6 backtest · M7 tests & experiments ·
M8 docs & final review.

**§20 Protocol.** Report per milestone (done, skipped, files, rationale, commands,
tests, results, limitations, next, suggested commit message). No commits/pushes
without approval. Never fabricate results.

**§21 Done when:** CUDA intact; reproducible and locked; no price-level dependence;
alignment verified; no leakage; losses match objectives; baselines in place; models
verified; walk-forward operational; defensible backtest; tests pass; diagnostics in
place; experiments (incl. negative) documented; limitations disclosed; the research
answers whether genuine signal exists.
