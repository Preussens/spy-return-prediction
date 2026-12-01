#!/usr/bin/env python3
"""
Feature-group ablation through walk-forward: SPY-only base features, base + each
cross-asset/calendar group on its own, and base + all groups. Every variant uses
EXACTLY the same rows (the data are truncated once, to the first date on which
every group's features exist), the same folds and the same seed, so differences
come from the features alone.

Saves results/<tag>_<variant>_seed<S>_{predictions,summary_clean}.csv and prints,
for the clean walk-forward subset, each key model's rank IC / OOS R^2 (return
models) or balanced accuracy / AUC (classifiers), with 95% block-bootstrap CIs.

Usage:
    uv run python scripts/feature_ablation.py --tag FA1
    uv run python scripts/feature_ablation.py --tag FA1 --groups rates credit --seeds 42 1
"""

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import pandas as pd

from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.cross_asset import GROUPS, add_cross_asset_features
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.features import engineer_features
from spy_return_prediction.walkforward import run_walk_forward, summarise

ROOT = Path(__file__).resolve().parent.parent
RETURN_MODELS = ["Ridge", "LightGBM", "LSTM"]
CLASSIFIERS = ["Logistic (balanced)", "LightGBM clf (balanced)", "LSTM clf (balanced)"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = p.parse_args()

    base_cfg = PipelineConfig()
    load = load_spy_data(base_cfg.synthetic, base_cfg.seed)
    if load.used_synthetic:
        print(f"ERROR: {load.source_note}", file=sys.stderr)
        return 1
    prices = clean_spy_data(load.df)
    featured, new_cols = add_cross_asset_features(engineer_features(prices), prices, args.groups)
    group_cols = {g: add_cross_asset_features(featured.iloc[:0], prices, [g])[1] for g in args.groups}

    complete = featured[new_cols].notna().all(axis=1)
    start = featured.loc[complete, "Date"].min()
    featured = featured[featured["Date"] >= start].reset_index(drop=True)
    if featured[new_cols].isna().any().any():
        raise ValueError("gaps in cross-asset features after the warm-up period")
    print(f"Common sample: {featured['Date'].min():%Y-%m-%d} .. {featured['Date'].max():%Y-%m-%d} "
          f"({len(featured)} rows); groups: {args.groups}")

    base_cols = list(base_cfg.feature_columns)
    variants = {"base": base_cols}
    variants.update({f"+{g}": base_cols + group_cols[g] for g in args.groups})
    if len(args.groups) > 1:
        variants["+all"] = base_cols + new_cols

    rows = []
    for seed in args.seeds:
        for variant, cols in variants.items():
            cfg = dataclasses.replace(base_cfg, seed=seed, feature_columns=tuple(cols))
            t0 = time.perf_counter()
            preds, _ = run_walk_forward(featured, cfg, verbose=False)
            stem = ROOT / "results" / f"{args.tag}_{variant.replace('+', 'plus_')}_seed{seed}"
            preds.to_csv(f"{stem}_predictions.csv", index=False)
            s = summarise(preds[~preds["contaminated"]], cfg, seed=seed).set_index("model")
            s.to_csv(f"{stem}_summary_clean.csv")
            print(f"  seed {seed} {variant:18s} ({len(cols)} features) {time.perf_counter() - t0:4.0f}s")
            for m in RETURN_MODELS + CLASSIFIERS:
                r = s.loc[m]
                rows.append({"seed": seed, "variant": variant, "model": m, **r.to_dict()})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / f"{args.tag}_ablation_clean.csv", index=False)

    n_days = int(res["n"].iloc[0])
    print(f"\nClean walk-forward subset ({n_days} test days). Cells: value [95% block-bootstrap CI].")
    fmt = lambda v, lo, hi, pct=False: (f"{100*v:5.2f} [{100*lo:5.2f},{100*hi:5.2f}]" if pct  # noqa: E731
                                         else f"{v:6.3f} [{lo:6.3f},{hi:6.3f}]")
    for seed in args.seeds:
        sub = res[res.seed == seed]
        print(f"\nseed {seed} -- rank IC (return models)")
        print(f"{'variant':18s} " + " ".join(f"{m:>24s}" for m in RETURN_MODELS))
        for v in variants:
            cells = [fmt(*sub[(sub.variant == v) & (sub.model == m)][["rank_ic", "rank_ic_lo", "rank_ic_hi"]].iloc[0])
                     for m in RETURN_MODELS]
            print(f"{v:18s} " + " ".join(f"{c:>24s}" for c in cells))
        print(f"seed {seed} -- OOS R^2 % vs historical mean (return models)")
        for v in variants:
            cells = [fmt(*sub[(sub.variant == v) & (sub.model == m)][["oos_r2", "oos_r2_lo", "oos_r2_hi"]].iloc[0], pct=True)
                     for m in RETURN_MODELS]
            print(f"{v:18s} " + " ".join(f"{c:>24s}" for c in cells))
        print(f"seed {seed} -- balanced accuracy [CI] / AUC (classifiers)")
        print(f"{'variant':18s} " + " ".join(f"{m:>32s}" for m in CLASSIFIERS))
        for v in variants:
            cells = []
            for m in CLASSIFIERS:
                r = sub[(sub.variant == v) & (sub.model == m)].iloc[0]
                cells.append(f"{fmt(r.bal_acc, r.bal_acc_lo, r.bal_acc_hi)} / {r.auc:.3f}")
            print(f"{v:18s} " + " ".join(f"{c:>32s}" for c in cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
