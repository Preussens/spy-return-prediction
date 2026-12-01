"""Integration test: experiment.fit_and_predict on the synthetic fixture."""

import dataclasses

import numpy as np

from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, generate_synthetic_spy
from spy_return_prediction.experiment import fit_and_predict
from spy_return_prediction.features import chronological_split, engineer_features


def test_fit_and_predict_returns_aligned_finite_predictions_for_every_model():
    base = PipelineConfig()
    cfg = dataclasses.replace(
        base,
        synthetic=dataclasses.replace(base.synthetic, n_days=1200),
        lstm=dataclasses.replace(base.lstm, epochs=3, patience=2),
        gbm=dataclasses.replace(base.gbm, n_estimators=30, early_stopping_rounds=5),
    )
    featured = engineer_features(clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed)))
    train, val, test = chronological_split(featured, cfg)
    preds = fit_and_predict(featured, train, val, test, cfg)

    n = len(test)
    assert preds.dates == test["Date"].to_list()
    np.testing.assert_array_equal(preds.actual_returns, test[cfg.target_column].to_numpy())
    for name, r in preds.returns.items():
        assert r.shape == (n,) and np.all(np.isfinite(r)), name
    for name, p in preds.proba.items():
        assert p.shape == (n,) and np.all((p >= 0) & (p <= 1)), name
        assert name in preds.thresholds
    assert np.allclose(preds.returns["Zero"], 0)
    # point-in-time baselines must use only history: the expanding mean on the
    # first test day equals the mean of every return_1d up to and including it
    first = test["Date"].iloc[0]
    expected = featured.loc[featured["Date"] <= first, "return_1d"].mean()
    assert preds.returns["Historical mean (expanding)"][0] == np.float64(expected)
    calls = preds.calls()
    assert calls["Always up"][0].all()
