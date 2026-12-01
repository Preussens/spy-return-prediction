#!/usr/bin/env python3
"""
Full pipeline run on the real Kaggle SPY dataset: trains every model and baseline
on one chronological 70/20/10 split (experiment.fit_and_predict) and reports,
on the same test days:

  1. Return forecasts -- out-of-sample R^2 against the point-in-time historical
     mean, information coefficients (Pearson / Spearman), error, and bias.
  2. Direction calls -- accuracy, balanced accuracy, AUC, share of days called
     "up", McNemar's test against "always up", and a long/flat backtest.
  3. Probability quality for classifiers -- log-loss, Brier, calibration-in-the-
     large (mean predicted P(up) vs the actual up-rate), PR-AUC.

Results on this split are EXPLORATORY: the test window (2016-08 -> 2017-11) has been
examined many times. See EXPERIMENTS.md.

By default it REFUSES to run on synthetic data, so a missing Kaggle download can
never be silently mistaken for a real result. Pass --allow-synthetic to override.

Usage:
    uv run python scripts/run_pipeline.py
    uv run python scripts/run_pipeline.py --seed 7 --scaler minmax --loss mse
    uv run python scripts/run_pipeline.py --feature-set legacy   # original raw-price features
"""

import argparse
import dataclasses
import sys
import time

import numpy as np
import torch

from spy_return_prediction.config import EXTENDED_FEATURE_COLUMNS, LEGACY_FEATURE_COLUMNS, PipelineConfig
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.evaluate import (
    apply_transaction_costs,
    compute_direction_metrics,
    compute_probability_metrics,
    compute_return_forecast_metrics,
    compute_sharpe,
    diebold_mariano_style_test,
    paired_mcnemar_test,
)
from spy_return_prediction.experiment import fit_and_predict
from spy_return_prediction.features import chronological_split, engineer_features
from spy_return_prediction.models import DEVICE


def add_config_args(p: argparse.ArgumentParser) -> None:
    """Configuration flags shared by run_pipeline.py, seed_sweep.py and walk_forward.py."""
    d = PipelineConfig()
    p.add_argument("--feature-set", choices=["relative", "legacy", "extended"], default="relative",
                   help="'legacy' = original raw price-level features (baseline only); "
                        "'extended' = relative + 12 further scale-free indicators")
    p.add_argument("--scaler", choices=["standard", "minmax"], default=d.scaler)
    p.add_argument("--loss", choices=["huber", "mse", "mae"], default=d.lstm.loss, help="sequence-model regression loss")
    p.add_argument("--huber-delta", type=float, default=d.lstm.huber_delta,
                   help="Huber delta in RETURN units (default: 1.345 x train return std)")
    p.add_argument("--architecture", choices=["lstm", "gru", "lstm_small", "mlp"], default=d.lstm.architecture)
    p.add_argument("--optimizer", choices=["adam", "adamw"], default=d.lstm.optimizer)
    p.add_argument("--weight-decay", type=float, default=d.lstm.weight_decay)
    p.add_argument("--grad-clip", type=float, default=d.lstm.grad_clip_norm, help="global gradient-norm clip")
    p.add_argument("--horizon", type=int, default=d.target_horizon, help="forecast horizon in trading days")
    p.add_argument("--target", choices=["simple", "log", "drift_adjusted"], default=d.target_kind)


def parse_args() -> argparse.Namespace:
    d = PipelineConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--allow-synthetic", action="store_true",
                   help="run on the synthetic fallback if the Kaggle dataset is unavailable")
    add_config_args(p)
    return p.parse_args()


def build_config(args: argparse.Namespace) -> PipelineConfig:
    cfg = PipelineConfig()
    cfg = dataclasses.replace(
        cfg, seed=args.seed, scaler=args.scaler, target_horizon=args.horizon, target_kind=args.target,
        lstm=dataclasses.replace(cfg.lstm, loss=args.loss, huber_delta=args.huber_delta,
                                 architecture=args.architecture, optimizer=args.optimizer,
                                 weight_decay=args.weight_decay, grad_clip_norm=args.grad_clip),
    )
    if args.feature_set == "legacy":
        cfg = dataclasses.replace(cfg, feature_columns=LEGACY_FEATURE_COLUMNS)
    elif args.feature_set == "extended":
        cfg = dataclasses.replace(cfg, feature_columns=EXTENDED_FEATURE_COLUMNS)
    return cfg


def pct(x: float, width: int = 7, digits: int = 3) -> str:
    return f"{100 * x:{width}.{digits}f}"


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    print(f"Target: {cfg.target_kind} {cfg.target_horizon}-day | architecture={cfg.lstm.architecture} "
          f"optimizer={cfg.lstm.optimizer} weight_decay={cfg.lstm.weight_decay} grad_clip={cfg.lstm.grad_clip_norm}")
    print(f"Config: features={args.feature_set} scaler={cfg.scaler} lstm_loss={cfg.lstm.loss} "
          f"huber_delta={'auto' if cfg.lstm.huber_delta is None else cfg.lstm.huber_delta} seed={cfg.seed}")

    load = load_spy_data(cfg.synthetic, cfg.seed)
    if load.used_synthetic and not args.allow_synthetic:
        print(f"ERROR: {load.source_note}\nRefusing to report results on synthetic data. "
              "Check your Kaggle setup (see README), or pass --allow-synthetic.", file=sys.stderr)
        return 1
    df = load.df
    print(f"Data: {'SYNTHETIC -- NOT real market data' if load.used_synthetic else 'REAL (Kaggle)'}, "
          f"{len(df)} rows, {df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d}")

    featured = engineer_features(clean_spy_data(df), horizon=cfg.target_horizon, target_kind=cfg.target_kind)
    train, val, test = chronological_split(featured, cfg)
    print(f"Split: train {len(train)} ({train['Date'].iloc[0]:%Y-%m-%d}..{train['Date'].iloc[-1]:%Y-%m-%d}), "
          f"val {len(val)}, test {len(test)} ({test['Date'].iloc[0]:%Y-%m-%d}..{test['Date'].iloc[-1]:%Y-%m-%d})")

    t0 = time.perf_counter()
    preds = fit_and_predict(featured, train, val, test, cfg)
    print(f"Fitted all models in {time.perf_counter() - t0:.1f}s")
    print("Diagnostics: " + ", ".join(
        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in preds.info.items()))

    actual, bench = preds.actual_returns, preds.benchmark_returns

    print(f"\n1) RETURN FORECASTS (% units). OOS R2 and DM test are against '{preds.benchmark_name}', "
          "a forecast available in advance; OOS R2 > 0 means the model beat it.")
    print(f"{'Model':32s} {'OOS R2':>8s} {'IC':>7s} {'RankIC':>7s} {'RMSE%':>7s} "
          f"{'mean%':>7s} {'std%':>7s} {'bias%':>7s} {'DM p':>7s}")
    for name, r in preds.returns.items():
        m = compute_return_forecast_metrics(r, actual, bench)
        dm = "" if name == preds.benchmark_name else f"{diebold_mariano_style_test(r, bench, actual).pvalue:7.4f}"
        ic = "" if np.isnan(m.ic_pearson) else f"{m.ic_pearson:7.3f}"
        ric = "" if np.isnan(m.ic_spearman) else f"{m.ic_spearman:7.3f}"
        print(f"{name:32s} {pct(m.oos_r2, 8, 2)} {ic:>7s} {ric:>7s} {pct(m.rmse)} "
              f"{pct(m.pred_mean)} {pct(m.pred_std)} {pct(m.bias)} {dm:>7s}")
    print(f"{'(actual)':32s} {'':8s} {'':7s} {'':7s} {'':7s} {pct(actual.mean())} {pct(actual.std())}")

    cost, ann = cfg.backtest.transaction_cost_bps, cfg.backtest.annualize_days
    print(f"\n2) DIRECTION CALLS ({preds.actual_up.mean():.1%} of test days were up). BalAcc and AUC are 0.5 "
          "for any constant predictor. McNemar: accuracy vs 'Always up'.")
    print(f"   Backtest: long if 'up' else flat; signal and fill at day i's close; {cost:g} bps per position change.")
    print(f"{'Model':32s} {'Acc':>6s} {'BalAcc':>7s} {'AUC':>6s} {'%Up':>6s} {'McN p':>7s} "
          f"{'Sharpe':>7s} {'Net':>7s} {'Trades':>7s}")
    always_up = np.ones_like(actual)
    for name, (pred_up, scores) in preds.calls().items():
        d = compute_direction_metrics(pred_up, preds.actual_up, scores)
        mc = "" if name == "Always up" else \
            f"{paired_mcnemar_test(np.where(pred_up, 1.0, -1.0), always_up, actual).pvalue:7.4f}"
        positions = pred_up.astype(float)
        gross = positions * actual
        net, n_trades = apply_transaction_costs(gross, positions, cost)
        auc = "" if np.isnan(d.auc) else f"{d.auc:6.3f}"
        print(f"{name:32s} {d.accuracy:6.1%} {d.balanced_accuracy:7.3f} {auc:>6s} {d.frac_predicted_up:6.1%} "
              f"{mc:>7s} {compute_sharpe(gross, ann):7.3f} {compute_sharpe(net, ann):7.3f} {n_trades:7d}")

    print(f"\n3) PROBABILITY QUALITY (classifiers). Actual up-rate {preds.actual_up.mean():.3f}; "
          "class-balanced models are expected to be miscalibrated (mean P near 0.5).")
    print(f"{'Model':32s} {'thresh':>7s} {'LogLoss':>8s} {'Brier':>7s} {'meanP':>7s} {'PR-AUC':>7s}")
    for name, p in preds.proba.items():
        m = compute_probability_metrics(p, preds.actual_up)
        print(f"{name:32s} {preds.thresholds[name]:7.3f} {m.log_loss:8.4f} {m.brier:7.4f} "
              f"{m.mean_predicted:7.3f} {m.pr_auc:7.3f}")

    if load.used_synthetic:
        print("\nNOTE: results above are on SYNTHETIC data and say nothing about real markets.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
