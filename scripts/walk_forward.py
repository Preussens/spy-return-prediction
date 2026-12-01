#!/usr/bin/env python3
"""
Expanding-window walk-forward evaluation on the real Kaggle SPY data (one test fold
per calendar year from cfg.walk_forward.first_test_year), every model retrained per
fold. Saves, per seed, under results/:

    <tag>_seed<S>_predictions.csv  -- every test-day prediction from every model
    <tag>_seed<S>_folds.csv        -- fold dates, sizes and model diagnostics
    <tag>_seed<S>_summary_<subset>.csv

and prints pooled metrics with moving-block bootstrap 95% CIs for two subsets:
    clean -- all walk-forward test days EXCEPT the contaminated 2016-08-11..2017-11-09
             window (the original test set, examined repeatedly during development);
    all   -- every walk-forward test day.

Usage:
    uv run python scripts/walk_forward.py --tag WF1_relative
    uv run python scripts/walk_forward.py --tag WF1_legacy --feature-set legacy --seeds 42 1 2
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_pipeline import add_config_args, build_config  # scripts/ is on sys.path when run directly
from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.features import engineer_features
from spy_return_prediction.walkforward import run_walk_forward, summarise

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SHOW = ["n", "pct_up", "bal_acc", "bal_acc_lo", "bal_acc_hi", "auc", "mcnemar_p",
        "oos_r2", "oos_r2_lo", "oos_r2_hi", "dm_p", "rank_ic", "rank_ic_lo", "rank_ic_hi",
        "rank_ic_fold_mean", "ic_pos_folds"]


def fmt_table(summary: pd.DataFrame) -> str:
    def f(v, pct=False):
        if isinstance(v, str):
            return v
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return f"{100 * v:.2f}" if pct else f"{v:.3f}"

    lines = [f"{'Model':30s} {'%Up':>5s} {'Acc':>5s} {'BalAcc [95% CI]':>21s} {'AUC':>6s} {'McN p':>6s} "
             f"{'OOS R2% [95% CI]':>23s} {'DM p':>6s} {'RankIC [95% CI]':>23s} {'IC>0 folds':>10s}"]
    for _, r in summary.iterrows():
        ba = f"{f(r.bal_acc)} [{f(r.get('bal_acc_lo'))},{f(r.get('bal_acc_hi'))}]"
        r2 = "" if np.isnan(r.get("oos_r2", np.nan)) else \
            f"{f(r.oos_r2, True)} [{f(r.get('oos_r2_lo'), True)},{f(r.get('oos_r2_hi'), True)}]"
        ic = "" if np.isnan(r.get("rank_ic", np.nan)) else \
            f"{f(r.rank_ic)} [{f(r.get('rank_ic_lo'))},{f(r.get('rank_ic_hi'))}]"
        lines.append(f"{r.model:30s} {100 * r.pct_up:5.1f} {100 * r.acc:5.1f} {ba:>21s} {f(r.auc):>6s} {f(r.mcnemar_p):>6s} "
                     f"{r2:>23s} {f(r.get('dm_p')):>6s} {ic:>23s} {f(r.get('ic_pos_folds')):>10s}")
    return "\n".join(lines)


def main() -> int:
    d = PipelineConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    add_config_args(p)
    args = p.parse_args()

    load = load_spy_data(d.synthetic, d.seed)
    if load.used_synthetic:
        print(f"ERROR: {load.source_note}", file=sys.stderr)
        return 1
    featured = engineer_features(clean_spy_data(load.df), horizon=args.horizon, target_kind=args.target)
    RESULTS_DIR.mkdir(exist_ok=True)

    for seed in args.seeds:
        args.seed = seed
        cfg = build_config(args)
        print(f"\n=== {args.tag} seed={seed}: target={cfg.target_kind} {cfg.target_horizon}d "
              f"features={args.feature_set} scaler={cfg.scaler} loss={cfg.lstm.loss} "
              f"arch={cfg.lstm.architecture} opt={cfg.lstm.optimizer} wd={cfg.lstm.weight_decay} "
              f"clip={cfg.lstm.grad_clip_norm} first_test_year={cfg.walk_forward.first_test_year} "
              f"val_days={cfg.walk_forward.val_days} block={cfg.walk_forward.block_length} "
              f"n_boot={cfg.walk_forward.n_boot}")
        t0 = time.perf_counter()
        preds, folds = run_walk_forward(featured, cfg)
        print(f"  trained {len(folds)} folds in {time.perf_counter() - t0:.0f}s")
        stem = RESULTS_DIR / f"{args.tag}_seed{seed}"
        preds.to_csv(f"{stem}_predictions.csv", index=False)
        folds.to_csv(f"{stem}_folds.csv", index=False)

        for subset, frame in [("clean", preds[~preds["contaminated"]]), ("all", preds)]:
            s = summarise(frame, cfg, seed=seed)
            s.to_csv(f"{stem}_summary_{subset}.csv", index=False)
            span = f"{frame['Date'].min():%Y-%m-%d}..{frame['Date'].max():%Y-%m-%d}"
            print(f"\n[{subset}] {len(frame)} test days {span}, "
                  f"{frame['actual_up'].mean():.1%} up; OOS R2 and DM vs expanding historical mean")
            print(fmt_table(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
