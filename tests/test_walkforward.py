"""Walk-forward fold construction and an end-to-end run on the synthetic fixture."""

import dataclasses

import numpy as np
import pandas as pd

from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, generate_synthetic_spy
from spy_return_prediction.features import engineer_features
from spy_return_prediction.walkforward import make_yearly_folds, model_names, run_walk_forward, summarise


def _featured(n_days=2600):
    cfg = PipelineConfig()
    cfg = dataclasses.replace(cfg, synthetic=dataclasses.replace(cfg.synthetic, n_days=n_days))
    return cfg, engineer_features(clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed)))


def test_folds_are_chronological_non_overlapping_and_expanding():
    cfg, featured = _featured()
    cfg = dataclasses.replace(cfg, walk_forward=dataclasses.replace(cfg.walk_forward, first_test_year=2008))
    folds = make_yearly_folds(featured, cfg)
    assert len(folds) >= 3
    dates = featured["Date"]
    for prev, fold in zip(folds, folds[1:]):
        assert fold.train.stop > prev.train.stop  # expanding
        assert fold.test.start == prev.test.stop   # test years tile the timeline
    for fold in folds:
        assert fold.train.start == 0
        assert fold.train.stop <= fold.val.start < fold.val.stop <= fold.test.start
        assert fold.val.stop - fold.val.start == cfg.walk_forward.val_days
        assert (dates.iloc[fold.test].dt.year == fold.test_year).all()


def test_purge_gap_keeps_target_windows_out_of_later_blocks():
    """With an h-day horizon, row i's target is realised at row i+h. The last
    training/validation target must be realised no later than the first forecast
    of the next block: last_row + h <= next_first_row."""
    cfg, featured = _featured()
    for horizon in (1, 5, 20):
        c = dataclasses.replace(cfg, target_horizon=horizon,
                                walk_forward=dataclasses.replace(cfg.walk_forward, first_test_year=2008))
        for fold in make_yearly_folds(featured, c):
            assert (fold.train.stop - 1) + horizon <= fold.val.start
            assert (fold.val.stop - 1) + horizon <= fold.test.start


def test_walk_forward_end_to_end_on_synthetic_data():
    cfg, featured = _featured(n_days=1900)
    cfg = dataclasses.replace(
        cfg,
        walk_forward=dataclasses.replace(cfg.walk_forward, first_test_year=2010, n_boot=50),
        lstm=dataclasses.replace(cfg.lstm, epochs=2, patience=1),
        gbm=dataclasses.replace(cfg.gbm, n_estimators=20, early_stopping_rounds=5),
    )
    preds, folds = run_walk_forward(featured, cfg, verbose=False)
    assert len(folds) >= 2
    assert preds["Date"].is_monotonic_increasing and not preds["Date"].duplicated().any()
    # every test-day prediction's actual return equals that day's next-day return
    merged = preds.merge(featured[["Date", cfg.target_column]], on="Date")
    np.testing.assert_allclose(merged["actual_return"], merged[cfg.target_column])
    assert "Ridge" in model_names(preds) and "Always up" in model_names(preds)
    summary = summarise(preds, cfg)
    always_up = summary.set_index("model").loc["Always up"]
    assert always_up["pct_up"] == 1.0 and always_up["bal_acc"] == 0.5
    assert np.isfinite(summary.set_index("model").loc["Ridge", "oos_r2"])
