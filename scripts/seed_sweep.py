#!/usr/bin/env python3
"""
Run experiment.fit_and_predict for several seeds under one configuration and
summarise key metrics per model (mean, min, max across seeds), saving per-seed
rows to a CSV under results/.

The seed changes model randomness only (weight init, bagging, dropout); the data
window is the same in every run. The spread across seeds therefore measures
OPTIMISATION variance, not sampling uncertainty about future data.

Usage (same configuration flags as run_pipeline.py):
    uv run python scripts/seed_sweep.py --tag E8_default
    uv run python scripts/seed_sweep.py --tag E6_minmax --scaler minmax --seeds 42 1 2 3 4 5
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
from spy_return_prediction.evaluate import (
    compute_direction_metrics,
    compute_return_forecast_metrics,
)
from spy_return_prediction.experiment import fit_and_predict
from spy_return_prediction.features import chronological_split, engineer_features

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main() -> int:
    d = PipelineConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tag", required=True, help="experiment id used in the output file name")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5])
    add_config_args(p)
    args = p.parse_args()

    load = load_spy_data(d.synthetic, d.seed)
    if load.used_synthetic:
        print(f"ERROR: {load.source_note}", file=sys.stderr)
        return 1
    featured = engineer_features(clean_spy_data(load.df), horizon=args.horizon, target_kind=args.target)

    rows, t0 = [], time.perf_counter()
    for seed in args.seeds:
        args.seed = seed
        cfg = build_config(args)
        train, val, test = chronological_split(featured, cfg)
        preds = fit_and_predict(featured, train, val, test, cfg)
        for name, (pred_up, scores) in preds.calls().items():
            dm = compute_direction_metrics(pred_up, preds.actual_up, scores)
            row = {"seed": seed, "model": name, "bal_acc": dm.balanced_accuracy, "auc": dm.auc,
                   "pct_up": dm.frac_predicted_up}
            if name in preds.returns:
                rm = compute_return_forecast_metrics(preds.returns[name], preds.actual_returns,
                                                     preds.benchmark_returns)
                row.update(oos_r2=rm.oos_r2, rank_ic=rm.ic_spearman)
            rows.append(row)
        for k, v in preds.info.items():
            rows.append({"seed": seed, "model": f"[info] {k}", "value": v})
    elapsed = time.perf_counter() - t0

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.tag}.csv"
    df.to_csv(out_path, index=False)

    print(f"{args.tag}: features={args.feature_set} scaler={args.scaler} loss={args.loss} "
          f"huber_delta={args.huber_delta} seeds={args.seeds} ({elapsed:.0f}s) -> {out_path.name}")
    metrics = df[~df["model"].str.startswith("[info]")]
    order = list(dict.fromkeys(metrics["model"]))
    summary = metrics.groupby("model")[["oos_r2", "rank_ic", "bal_acc", "auc", "pct_up"]].agg(["mean", "min", "max"])
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(summary.loc[order])
    info = df[df["model"].str.startswith("[info]")].groupby("model")["value"].agg(["mean", "min", "max"])
    with pd.option_context("display.float_format", "{:.4g}".format):
        print(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
