#!/usr/bin/env python3
"""
Side-by-side comparison of saved walk-forward runs (clean subset), read from
results/<TAG>_seed<S>_summary_clean.csv -- nothing is retrained.

Usage:
    uv run python scripts/compare_runs.py WF1_relative AR1_gru AR3_mlp
    uv run python scripts/compare_runs.py TG1_h5 TG2_h20 --models Ridge LightGBM "LightGBM clf (balanced)"
"""

import argparse
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
DEFAULT_MODELS = ["Ridge", "LightGBM", "LSTM", "GRU", "LSTM-16", "MLP", "Logistic (balanced)",
                  "LightGBM clf (balanced)", "LSTM clf (balanced)", "GRU clf (balanced)",
                  "LSTM-16 clf (balanced)", "MLP clf (balanced)"]


def cell(r, a, lo, hi, scale=1.0):
    if pd.isna(r.get(a)):
        return ""
    if pd.isna(r.get(lo)):
        return f"{scale * r[a]:.3f}"
    return f"{scale * r[a]:.3f} [{scale * r[lo]:.3f},{scale * r[hi]:.3f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("tags", nargs="+")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = p.parse_args()
    print(f"{'run':16s} {'seed':>4s} {'model':24s} {'rank IC [95% CI]':>24s} {'OOS R2 % [95% CI]':>26s} "
          f"{'BalAcc [95% CI]':>22s} {'AUC':>6s} {'%up':>4s} {'DM p':>6s}")
    for tag in args.tags:
        files = sorted(RESULTS.glob(f"{tag}_seed*_summary_clean.csv"))
        if not files:
            print(f"{tag}: no summaries found")
            continue
        for f in files:
            seed = f.name[len(tag) + len("_seed"):].split("_", 1)[0]
            s = pd.read_csv(f).set_index("model")
            for m in [m for m in args.models if m in s.index]:
                r = s.loc[m]
                print(f"{tag:16s} {seed:>4s} {m:24s} {cell(r, 'rank_ic', 'rank_ic_lo', 'rank_ic_hi'):>24s} "
                      f"{cell(r, 'oos_r2', 'oos_r2_lo', 'oos_r2_hi', 100):>26s} "
                      f"{cell(r, 'bal_acc', 'bal_acc_lo', 'bal_acc_hi'):>22s} {r['auc']:6.3f} "
                      f"{100 * r['pct_up']:4.0f} {r.get('dm_p', float('nan')):6.3f}")


if __name__ == "__main__":
    main()
