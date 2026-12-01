#!/usr/bin/env python3
"""
Split each model's out-of-sample R^2 (vs the expanding historical mean) into:

  level  -- the OOS R^2 of a CONSTANT forecast equal to the model's own average
            prediction. Positive only because the model's average happened to be
            closer to the test period's average return than history was: no
            day-to-day skill.
  timing -- the model's OOS R^2 measured against that constant. Positive only if
            the model's day-to-day VARIATION lines up with realised returns.

Why it matters: in a test window whose average return differs from the historical
average, any forecast with the "right" constant level earns a positive OOS R^2
without predicting anything about individual days.

Usage: uv run python scripts/oos_r2_decomposition.py [--seed N]
"""

import argparse
import dataclasses

import numpy as np
from scipy.stats import spearmanr

from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.evaluate import out_of_sample_r2
from spy_return_prediction.experiment import fit_and_predict
from spy_return_prediction.features import chronological_split, engineer_features


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=PipelineConfig().seed)
    cfg = dataclasses.replace(PipelineConfig(), seed=p.parse_args().seed)

    load = load_spy_data(cfg.synthetic, cfg.seed)
    assert not load.used_synthetic, load.source_note
    featured = engineer_features(clean_spy_data(load.df))
    train, val, test = chronological_split(featured, cfg)
    preds = fit_and_predict(featured, train, val, test, cfg)
    actual, bench = preds.actual_returns, preds.benchmark_returns
    n = len(actual)
    print(f"n={n}; 1/sqrt(n) = {1 / np.sqrt(n):.3f} (approx s.e. of an IC under no signal, ignoring autocorrelation)")
    for name, r in preds.returns.items():
        if name == preds.benchmark_name or np.allclose(r, r[0]):
            continue
        level_only = np.full(n, r.mean())
        print(f"{name:32s} OOS R2 total {100 * out_of_sample_r2(r, actual, bench):6.2f}%  "
              f"| level {100 * out_of_sample_r2(level_only, actual, bench):6.2f}%  "
              f"| timing {100 * out_of_sample_r2(r, actual, level_only):6.2f}%  "
              f"| rank IC {spearmanr(r, actual)[0]:6.3f}")


if __name__ == "__main__":
    main()
