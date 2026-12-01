#!/usr/bin/env python3
"""
Distribution-shift diagnostics for every candidate feature, per walk-forward fold:
how different is each test year's feature distribution from that fold's TRAINING
rows (the data the scaler and models were fit on)?

Per (fold, feature):
  pct_outside  share of test rows below the training minimum or above the maximum.
               Tree models put all of these in their outermost leaf; neural networks
               and linear models extrapolate. The diagnostic that exposed the raw-SMA
               problem.
  smd          standardised mean difference, (test mean - train mean) / train std.
  ks           two-sample Kolmogorov-Smirnov statistic (max gap between the two
               empirical CDFs; 0 = identical, 1 = disjoint).

Shift is a WARNING, not a failure: returns are non-stationary and some shift in a
scale-free feature (e.g. volatility in 2011 vs 2017) is real information. The point
is to see which features are shifted by construction (price levels) rather than by
the market.

Output: results/SH1_distribution_shift.csv (+ printed per-feature summary).
Usage:  uv run python scripts/distribution_shift.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from spy_return_prediction.config import (
    EXTENDED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    PipelineConfig,
)
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.features import engineer_features
from spy_return_prediction.walkforward import make_yearly_folds

ROOT = Path(__file__).resolve().parent.parent


def feature_set_of(col: str) -> str:
    if col in FEATURE_COLUMNS:
        return "scale-free (default)"
    if col in LEGACY_FEATURE_COLUMNS:
        return "legacy price-level"
    return "extended scale-free"


def main() -> int:
    cfg = PipelineConfig()
    load = load_spy_data(cfg.synthetic, cfg.seed)
    if load.used_synthetic:
        print(f"ERROR: {load.source_note}", file=sys.stderr)
        return 1
    raw = clean_spy_data(load.df)
    featured = engineer_features(raw)
    cols = list(dict.fromkeys(LEGACY_FEATURE_COLUMNS + EXTENDED_FEATURE_COLUMNS))
    print(f"Rows: {len(raw)} raw, {len(featured)} after warm-up/target drop "
          f"({len(raw) - len(featured)} removed); missing values in features: "
          f"{int(featured[cols].isna().sum().sum())}; infinite: {int(np.isinf(featured[cols].to_numpy()).sum())}")

    rows = []
    for fold in make_yearly_folds(featured, cfg):
        train, test = featured.iloc[fold.train], featured.iloc[fold.test]
        for c in cols:
            tr, te = train[c].to_numpy(), test[c].to_numpy()
            rows.append({
                "fold": fold.test_year, "feature": c, "set": feature_set_of(c),
                "pct_outside": float(np.mean((te < tr.min()) | (te > tr.max()))),
                "smd": float((te.mean() - tr.mean()) / tr.std()),
                "ks": float(ks_2samp(tr, te).statistic),
            })
    res = pd.DataFrame(rows)
    out = ROOT / "results" / "SH1_distribution_shift.csv"
    res.to_csv(out, index=False)

    summary = (res.assign(abs_smd=res["smd"].abs())
               .groupby(["set", "feature"])
               .agg(pct_outside_mean=("pct_outside", "mean"), pct_outside_max=("pct_outside", "max"),
                    abs_smd_mean=("abs_smd", "mean"), ks_mean=("ks", "mean"))
               .sort_values("pct_outside_mean", ascending=False))
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(f"\nPer feature, across {res['fold'].nunique()} walk-forward folds (test year vs training rows):")
        print(summary)
        print("\nBy feature set (means):")
        print(summary.groupby("set").mean())
    print(f"\nSaved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
