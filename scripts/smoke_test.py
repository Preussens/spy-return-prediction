#!/usr/bin/env python3
"""
End-to-end smoke test for CI: exercises the real data -> features -> train ->
evaluate pipeline, using the synthetic-data fallback as its fixture (CI has no
Kaggle credentials, exactly like this pipeline's normal graceful-degradation
path -- this script relies on that same fallback rather than mocking around it).

This is deliberately NOT a research-quality run: epochs, grid sizes, and the
synthetic dataset length are all reduced so the whole thing finishes in well
under a minute, because CI should tell you quickly whether the pipeline is
broken, not attempt to reproduce publication-quality metrics on every push.
The pytest suite in tests/ covers correctness of individual pieces in detail;
this script's job is narrower and different: confirm the pieces still fit
together end to end after a change.

Exit code is 0 on success, 1 on any failure (including a metric landing
outside a sane range), so it can be used directly as a CI step.
"""

import dataclasses
import sys

import numpy as np
import torch

from spy_return_prediction.config import PipelineConfig, SyntheticDataConfig, LSTMConfig, GBMConfig
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.evaluate import (
    compute_metrics,
    compute_sharpe,
    get_actual_prices,
    returns_to_prices,
)
from spy_return_prediction.features import (
    chronological_split,
    create_sequences,
    engineer_features,
    scale_features,
    with_lookback_context,
)
from spy_return_prediction.models import (
    LSTMReturnPredictor,
    fit_lightgbm,
    fit_linear_regression,
    predict_lightgbm,
    predict_lstm,
    train_lstm,
)


def smoke_test_config() -> PipelineConfig:
    """A PipelineConfig scaled down for speed, not for correctness -- every
    step still runs the real logic, just on fewer rows/epochs/trees."""
    base = PipelineConfig()
    return dataclasses.replace(
        base,
        synthetic=dataclasses.replace(base.synthetic, n_days=400),
        lstm=dataclasses.replace(base.lstm, epochs=5, patience=3),
        gbm=dataclasses.replace(base.gbm, n_estimators=50, early_stopping_rounds=10),
    )


def main() -> int:
    cfg = smoke_test_config()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print("[1/6] Loading data (real Kaggle data if available, else synthetic fallback)...")
    load_result = load_spy_data(cfg.synthetic, cfg.seed)
    source = "SYNTHETIC" if load_result.used_synthetic else "REAL (Kaggle)"
    print(f"      Data source: {source} -- {len(load_result.df)} rows, "
          f"{load_result.df['Date'].min():%Y-%m-%d} to {load_result.df['Date'].max():%Y-%m-%d}")
    assert len(load_result.df) == cfg.synthetic.n_days or not load_result.used_synthetic, \
        "synthetic fixture did not produce the expected row count"
    cleaned = clean_spy_data(load_result.df)

    print("[2/6] Engineering features...")
    featured = engineer_features(cleaned)
    assert not featured.isna().any().any(), "NaNs remain after feature engineering"
    assert len(featured) > 100, "unexpectedly few rows survived feature engineering"

    print("[3/6] Splitting and scaling...")
    train, val, test = chronological_split(featured, cfg)
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        assert len(split_df) > cfg.sequence.look_back, f"{split_name} split too small for look_back window"
    train_s, val_s, test_s, feature_scaler, target_scaler = scale_features(train, val, test, cfg)

    X_train, y_train, *_ = create_sequences(train_s, cfg)
    X_val, y_val, *_ = create_sequences(with_lookback_context(train_s, val_s, cfg), cfg)
    X_test, y_test, test_dates, test_closes = create_sequences(with_lookback_context(val_s, test_s, cfg), cfg)
    assert len(X_test) == len(test_s), "expected exactly one LSTM sequence per test row"
    assert len(X_test) > 0, "no test sequences produced -- check split sizes vs. look_back"

    print(f"[4/6] Training LSTM ({cfg.lstm.epochs} max epochs)...")
    torch.manual_seed(cfg.seed)
    model = LSTMReturnPredictor(n_features=len(cfg.feature_columns), lstm_cfg=cfg.lstm)
    result = train_lstm(model, X_train, y_train, X_val, y_val, cfg.lstm, seed=cfg.seed)
    lstm_preds_scaled = predict_lstm(model, X_test)

    print(f"[5/6] Training Linear Regression and LightGBM...")
    feat_cols = list(cfg.feature_columns)
    lr_model = fit_linear_regression(train_s[feat_cols].values, train_s[cfg.target_column].values)
    lr_preds_scaled = lr_model.predict(test_s[feat_cols].values).reshape(-1, 1)

    _, gbm_final, gbm_best_iter = fit_lightgbm(
        train_s[feat_cols].values, train_s[cfg.target_column].values,
        val_s[feat_cols].values, val_s[cfg.target_column].values,
        cfg.gbm, cfg.seed,
    )
    gbm_preds_scaled = predict_lightgbm(gbm_final, test_s[feat_cols].values).reshape(-1, 1)
    assert gbm_best_iter >= 1, "LightGBM selected zero trees -- something is wrong with the fit"

    print("[6/6] Evaluating and sanity-checking metrics...")
    lstm_pred_prices, lstm_pred_returns = returns_to_prices(lstm_preds_scaled, target_scaler, test_closes)
    lstm_actual_prices, lstm_actual_returns = get_actual_prices(y_test, target_scaler, test_closes)
    lr_pred_prices, lr_pred_returns = returns_to_prices(lr_preds_scaled, target_scaler, test_closes)
    gbm_pred_prices, gbm_pred_returns = returns_to_prices(gbm_preds_scaled, target_scaler, test_closes)

    for label, pred_returns, pred_prices in [
        ("LSTM", lstm_pred_returns, lstm_pred_prices),
        ("Linear Regression", lr_pred_returns, lr_pred_prices),
        ("LightGBM", gbm_pred_returns, gbm_pred_prices),
    ]:
        metrics = compute_metrics(pred_returns, lstm_actual_returns, pred_prices, lstm_actual_prices)
        print(f"    {label:20s} RMSE(price)={metrics.rmse_price:8.4f}  "
              f"DirAcc={metrics.directional_accuracy:6.2%}")

        # Sanity ranges, not accuracy claims: on a ~400-day synthetic fixture
        # these are wide bounds meant to catch a badly broken pipeline (e.g.
        # predictions of the wrong sign convention, unscaled outputs, NaN
        # propagation), not to assert any particular level of skill.
        assert np.isfinite(metrics.rmse_price), f"{label}: non-finite RMSE"
        assert 0.0 <= metrics.directional_accuracy <= 1.0, f"{label}: directional accuracy out of [0,1]"
        assert metrics.rmse_price < 50, f"{label}: RMSE implausibly large for a ~$100 synthetic price series"

    positions = np.where(lstm_pred_returns > 0, 1.0, 0.0)
    strategy_returns = positions * lstm_actual_returns
    sharpe = compute_sharpe(strategy_returns)
    assert np.isfinite(sharpe), "non-finite Sharpe ratio"

    print("\nSMOKE TEST PASSED: data -> features -> train -> evaluate pipeline runs end to end.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"\nSMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception:
        print("\nSMOKE TEST FAILED with an unexpected exception:", file=sys.stderr)
        raise
