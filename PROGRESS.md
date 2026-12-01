# PROGRESS.md

Last updated: 2026-12-01 (session 1: milestones M0–M8 and the follow-up tasks).
Source code, tests and `results/` outputs override anything written here.

## Status at a glance
- Environment: **OK** — `uv run --locked` check passes: torch 2.15.0+cu132, CUDA 13.2, RTX 4090.
  Neural networks train on CUDA (tested); LightGBM / sklearn / bootstrap run on CPU by design.
- Tests: **100 passed** (`uv run pytest -q -W error::UserWarning`, no warnings); smoke test passes;
  CI forces synthetic data (`SPY_FORCE_SYNTHETIC=1`).
- Git: github.com/Preussens/spy-return-prediction (private), `main`; initial commit contains the
  full state after this session (milestone history is in EXPERIMENTS.md / this file).
  The course notebook is deliberately not committed.
- Data: real Kaggle SPY 2005-02-25 → 2017-11-10 (3201 rows) and 15 other ETFs from the same
  dataset; clean. Research scripts refuse synthetic data.
- **Research answer: no predictive value beyond drift.** Walk-forward 2010 → 2016-08 (1662 clean
  test days): no OOS R² CI above zero, no balanced-accuracy CI above 0.5 for any default model;
  no backtest beats buy-and-hold or has significant alpha; cross-asset features, extended
  features, other architectures, optimiser changes and other targets/horizons do not change
  this (EXPERIMENTS.md M4, BT1, FA1, AR1–AR4, FS1, TG1–TG5). The few intervals that exclude the
  null are consistent with chance across ~100+ comparisons.
- Holdout: **no untouched holdout exists** (data end 2017-11-10); 2016-08-11 → 2017-11-09 is
  flagged contaminated and excluded from headline results.

## Pipeline
`data.load_spy_data` / `load_kaggle_etf` → `data.clean_spy_data` → `features.engineer_features`
(scale-free features; configurable target: horizon h, simple/log/drift-adjusted; `target_realized`
for point-in-time baselines) → optional `cross_asset.add_cross_asset_features` →
`walkforward.make_yearly_folds` (expanding, purge h − 1) → per fold `experiment.fit_and_predict`
(scaling on train, selection on val; linear/ridge/logistic, LightGBM, sequence model of the chosen
architecture, baselines) → `walkforward.summarise` (block-bootstrap CIs) → `backtest.py` on saved
predictions → `scripts/make_figures.py`.

## Requirements coverage matrix

| Req (SPEC §) | Status | Implementation | Evidence |
|---|---|---|---|
| 0.3 CUDA | COMPLETE | cu132 index in `pyproject.toml`, `uv.lock` | locked check; `test_lstm_runs_on_cuda_when_available` |
| 1 Audit / baseline | COMPLETE | E0–E4 | `results/` |
| 2.1 Price-level features | COMPLETE | scale-free default set; legacy kept for ablation | `test_price_features_are_scale_free`; WF2 |
| 2.2 Extra features | COMPLETE | `EXTENDED_FEATURE_COLUMNS` (+12: ATR, MACD, EMA distance, return z-score, EWM/rolling/downside vol, Parkinson vol, relative volume, overnight/intraday); README feature table | `test_extended_features_are_scale_free_and_complete`; FS1 |
| 2.3 Preprocessing | COMPLETE | StandardScaler default, MinMax optional, train-only fit | E5–E9 (gate saturation 65–82 % → 0 %) |
| 2.3 Shift diagnostics | COMPLETE | `scripts/distribution_shift.py` (% outside train range, SMD, KS per fold), fig5 | SH1 |
| 3.1 Drift / loss diagnosis | COMPLETE | — | E5 |
| 3.2 Huber scaling | COMPLETE | δ in return units (auto 1.345σ); MSE/MAE options | E5–E9 |
| 3.2 Multi-horizon, log returns | COMPLETE | `target_horizon`, `target_kind` ("simple", "log") | `test_multi_horizon_targets_are_forward_h_day_returns`; TG1, TG2, TG5 |
| 3.3 Classification | COMPLETE (core) | balanced/unweighted logistic & LightGBM, balanced BCE sequence model, val thresholds, log-loss/Brier/mean-P | E7, WF1 — reliability plots not drawn |
| 3.4 Drift-adjusted target | COMPLETE | `target_kind="drift_adjusted"` (expanding mean of realised h-day returns) | `test_log_and_drift_adjusted_targets`, future-perturbation test; TG3, TG4 |
| 3.5 Alignment | COMPLETE | windows end on forecast row; base close C[i]; missing targets dropped | alignment + future-perturbation tests |
| 4 Baselines | COMPLETE | zero, expanding mean/median, rolling mean, persistence (all of the chosen target), LR, ridge, always-up, class prior, logistic; trading: B&H, cash, momentum, mean reversion | `test_experiment.py`; BT1 |
| 5 LightGBM | PARTIAL | regressor + classifier, metric-aligned early stopping | importance/SHAP/leaf diagnostics not done (low value given no signal) |
| 6 Sequence models | COMPLETE | LSTM, GRU, LSTM-16, MLP (`build_sequence_model`); Adam/AdamW, weight decay, grad clipping, grad-norm logging, gate-saturation diagnostic, early stopping w/ best restore | architecture/optimiser/clipping tests; AR1–AR4 |
| 7 External data | COMPLETE (in-dataset ETFs) | `cross_asset.py`, 7 groups | `test_cross_asset.py`; FA1 — yields/VIX/macro need an external source |
| 8 Walk-forward | COMPLETE | expanding yearly folds, purge h − 1, horizon-aware block length and DM lags | `test_walkforward.py`; WF1/WF2 |
| 9 Evaluation | COMPLETE (core) | OOS R², IC, balanced acc., AUC, probability metrics, DM-HAC, McNemar, block bootstrap, per-fold | — no formal multiple-comparison correction (discussed qualitatively) |
| 10 Backtest | COMPLETE | `backtest.py` (next-open default), metrics, alpha/beta, degenerate flags | `test_backtest.py`; BT1 |
| 11 Tests | COMPLETE | 100 tests | — |
| 12 Efficiency | PARTIAL | GPU for neural nets | no CPU-vs-GPU benchmark or fold parallelism (runs take ~1–3 min/seed) |
| 13 Architecture | COMPLETE | flat package + scripts | — |
| 14 Experiments | COMPLETE | EXPERIMENTS.md E0–E9, WF1–2, BT1, FA1, SH1, AR1–4, FS1, TG1–5 | `results/` |
| 15 Visualisations | COMPLETE (core) | fig1–fig5 from `results/` | calibration/ROC/rolling-exposure plots optional |
| 16–17 Docs | COMPLETE | README (formulation, failure modes, feature table, results, limitations), CLAUDE.md, SPEC.md; `notebooks/SPY_findings.ipynb` (guided walkthrough, every claim checked by a cell; built by `scripts/build_findings_notebook.py`); "superseded" banner on the original course notebook | notebook executes with 0 errors; outputs checked against its text |
| CI | COMPLETE | `SPY_FORCE_SYNTHETIC=1` in `ci.yml` | `test_force_synthetic_env_var_skips_the_download` |

## Defects found and fixed (all with regression tests)
1. LSTM inputs one day stale; 2. price reconstruction off by one day; 3. McNemar p = 0 for
identical predictors; 4. raw price-level features (distribution shift); 5. smoke-test device
mismatch; 6. Huber δ mis-scaled; 7. LSTM gate saturation under MinMax ±100; 8. R² benchmarked on
the test mean; 9. "round-trip" cost mislabel; 10. `predict_lstm` assumed the model was already on
the GPU; 11. constant training targets gave an unhelpful Huber error (now a clear ValueError).

## Known limitations / open doubts
- LightGBM refits on train+val; linear models and neural nets fit on train only (documented).
- `true_range` uses the same-day close (kept for ablation parity); `atr_14_pct` uses the textbook previous close.
- Kaggle prices **appear** dividend-adjusted (checked against remembered reference prices).
- No multiple-comparison correction; no untouched holdout; daily data only.
- Multi-day targets are evaluated statistically, not backtested (no skill to monetise).

## Possible next steps (all optional; none expected to change the conclusion)
1. Post-2017 data + pre-registered hypotheses (Ridge rank IC; LightGBM classifier at h = 5) for a confirmatory test.
2. Speed: profile a walk-forward run; parallelise folds across CPU cores.
3. LightGBM importance/SHAP; calibration and ROC plots; rolling exposure plot.
4. External rates/VIX/macro data with publication lags.
