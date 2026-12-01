"""
Tests for spy_return_prediction.evaluate.

The McNemar's and Diebold-Mariano-style test cases are the most important ones
in this file: each has both a "detects a clear, engineered difference" case and
a "correctly finds no difference between equally-good models" case. A test
suite that only checked "the function runs and returns a p-value" would not
catch a test that always reports significance, or one that never does -- these
tests check the test has actual statistical power in both directions.
"""

import numpy as np
import pytest

from spy_return_prediction.evaluate import (
    apply_transaction_costs,
    compute_metrics,
    compute_sharpe,
    diebold_mariano_style_test,
    get_actual_prices,
    paired_mcnemar_test,
    returns_to_prices,
)


class _IdentityLikeScaler:
    """A minimal stand-in for a fitted MinMaxScaler with a known, hand-checkable
    inverse_transform, so returns_to_prices/get_actual_prices can be tested
    against an exactly-computable expected result rather than an opaque one."""

    def __init__(self, scale: float = 1.0, offset: float = 0.0):
        self.scale = scale
        self.offset = offset

    def inverse_transform(self, X):
        return np.asarray(X) * self.scale + self.offset


def test_returns_to_prices_reconstructs_known_values():
    # scaled predictions -> real returns via a simple, hand-checkable scaler
    scaler = _IdentityLikeScaler(scale=0.01)  # e.g. "scaled value 1.0 means a 1% return"
    pred_returns_scaled = np.array([1.0, 2.0, -1.0, 0.0])  # -> real returns [0.01, 0.02, -0.01, 0.0]
    close_reference = [100.0, 101.0, 103.0, 102.0]

    pred_prices, pred_returns = returns_to_prices(pred_returns_scaled, scaler, close_reference)

    # One output per input: close_reference holds each forecast's own base close.
    np.testing.assert_allclose(pred_returns, [0.01, 0.02, -0.01, 0.0])
    np.testing.assert_allclose(pred_prices, [100.0 * 1.01, 101.0 * 1.02, 103.0 * 0.99, 102.0])


def test_get_actual_prices_matches_returns_to_prices_mechanics():
    scaler = _IdentityLikeScaler(scale=0.01)
    actual_returns_scaled = np.array([0.5, -0.5, 1.0])
    close_reference = [200.0, 198.0, 199.0]
    actual_prices, actual_returns = get_actual_prices(actual_returns_scaled, scaler, close_reference)
    np.testing.assert_allclose(actual_returns, [0.005, -0.005, 0.01])
    np.testing.assert_allclose(actual_prices, [200.0 * 1.005, 198.0 * 0.995, 199.0 * 1.01])


def test_returns_to_prices_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="length mismatch"):
        returns_to_prices(np.array([1.0, 2.0]), _IdentityLikeScaler(), [100.0])


def test_actual_prices_recover_true_next_day_close_end_to_end():
    """Regression test for the base-close alignment bug: on real pipeline output,
    base close * (1 + actual next-day return) must equal the true next-day close.
    The old Close[i-1] base was off by about one average daily move."""
    from spy_return_prediction.config import PipelineConfig
    from spy_return_prediction.data import clean_spy_data, generate_synthetic_spy
    from spy_return_prediction.features import (
        chronological_split, create_sequences, engineer_features, scale_features, with_lookback_context,
    )

    cfg = PipelineConfig()
    featured = engineer_features(clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed)))
    train, val, test = chronological_split(featured, cfg)
    _, val_s, test_s, _, target_scaler = scale_features(train, val, test, cfg)
    _, y_test, dates, closes = create_sequences(with_lookback_context(val_s, test_s, cfg), cfg)
    actual_prices, _ = get_actual_prices(y_test, target_scaler, closes)

    assert list(dates) == test["Date"].to_list()
    # The last row's next close lies beyond the test frame, so compare the rest.
    true_next_close = test["Close"].to_numpy()[1:]
    np.testing.assert_allclose(actual_prices[:-1], true_next_close, rtol=1e-9)


def test_compute_metrics_perfect_predictions_give_perfect_scores():
    actual_returns = np.array([0.01, -0.02, 0.03, -0.01, 0.005])
    actual_prices = np.array([101.0, 99.0, 103.0, 98.0, 100.5])
    metrics = compute_metrics(actual_returns, actual_returns, actual_prices, actual_prices)
    assert metrics.rmse_price == pytest.approx(0.0)
    assert metrics.mae_price == pytest.approx(0.0)
    assert metrics.rmse_return == pytest.approx(0.0)
    assert metrics.r2_return == pytest.approx(1.0)
    assert metrics.directional_accuracy == pytest.approx(1.0)


def test_compute_metrics_directional_accuracy_counts_sign_matches_only():
    # Magnitude is completely wrong here, but every sign matches -- directional
    # accuracy should still be 1.0 even though RMSE/R2 will not be perfect.
    actual_returns = np.array([0.01, -0.02, 0.03, -0.01])
    pred_returns = np.array([0.10, -0.20, 0.30, -0.10])  # same signs, 10x the magnitude
    actual_prices = np.array([101.0, 99.0, 103.0, 98.0])
    pred_prices = np.array([101.0, 99.0, 103.0, 98.0])  # irrelevant to this assertion
    metrics = compute_metrics(pred_returns, actual_returns, pred_prices, actual_prices)
    assert metrics.directional_accuracy == pytest.approx(1.0)
    assert metrics.rmse_return > 0  # magnitude error is real and should show up here


def test_compute_sharpe_zero_variance_returns_zero():
    assert compute_sharpe(np.zeros(50)) == 0.0
    assert compute_sharpe(np.full(50, 0.001)) == 0.0  # constant nonzero returns -> zero std too


def test_compute_sharpe_annualization_scales_by_sqrt_of_periods():
    returns = np.array([0.01, -0.005, 0.02, 0.0, -0.01, 0.015])
    daily = compute_sharpe(returns, annualize=1)
    annualized = compute_sharpe(returns, annualize=252)
    assert annualized == pytest.approx(daily * np.sqrt(252))


def test_apply_transaction_costs_charges_one_trade_for_a_constant_position():
    # Mirrors the "always long" degeneracy pattern observed in the actual
    # pipeline: a position that never changes after day 1 should incur exactly
    # one trade (the initial entry), regardless of how many days follow.
    positions = np.ones(100)
    returns = np.full(100, 0.001)
    net_returns, n_trades = apply_transaction_costs(returns, positions, cost_bps=5.0)
    assert n_trades == 1
    assert net_returns[0] < returns[0]  # cost applied on entry day
    np.testing.assert_allclose(net_returns[1:], returns[1:])  # no cost on any later day


def test_apply_transaction_costs_charges_a_trade_on_every_flip():
    positions = np.array([1.0, 0.0, 1.0, 0.0, 1.0])  # flips every day
    returns = np.zeros(5)
    net_returns, n_trades = apply_transaction_costs(returns, positions, cost_bps=5.0)
    assert n_trades == 5  # every day differs from the previous (0.0 initial -> 1.0 counts too)
    assert (net_returns < 0).all()  # cost was charged every day


def test_apply_transaction_costs_zero_bps_leaves_returns_unchanged():
    positions = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    returns = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    net_returns, n_trades = apply_transaction_costs(returns, positions, cost_bps=0.0)
    np.testing.assert_allclose(net_returns, returns)
    # Position sequence (prepended with an implicit 0.0 starting position) is
    # 0 -> 1 -> 0 -> 1 -> 1 -> 0, i.e. changes at steps 1,2,3,5 (step 4 repeats
    # the prior 1.0, no change) -- 4 trades, even though none of them cost
    # anything at cost_bps=0.
    assert n_trades == 4


def test_mcnemar_detects_a_clear_directional_difference():
    rng = np.random.default_rng(0)
    n = 200
    actual_returns = rng.choice([1.0, -1.0], size=n)
    pred_a = actual_returns.copy()  # model A always calls direction correctly
    # model B is wrong on 40% of days (a large, deliberate gap from A)
    flip_mask = rng.random(n) < 0.4
    pred_b = np.where(flip_mask, -actual_returns, actual_returns)

    result = paired_mcnemar_test(pred_a, pred_b, actual_returns)
    assert result.significant_at_5pct
    assert result.a_right_b_wrong > result.b_right_a_wrong  # A wins on disagreement days


def test_mcnemar_finds_no_significant_difference_for_symmetric_disagreement():
    rng = np.random.default_rng(1)
    n = 200
    actual_returns = rng.choice([1.0, -1.0], size=n)
    # Both models are correct ~70% of the time, but their ERRORS are on
    # different, independent days -- so disagreement should be roughly
    # symmetric, and neither model should look "better" than the other.
    pred_a = np.where(rng.random(n) < 0.30, -actual_returns, actual_returns)
    pred_b = np.where(rng.random(n) < 0.30, -actual_returns, actual_returns)

    result = paired_mcnemar_test(pred_a, pred_b, actual_returns)
    assert not result.significant_at_5pct


def test_diebold_mariano_detects_a_clear_accuracy_difference():
    rng = np.random.default_rng(2)
    n = 300
    actual_returns = rng.normal(0, 0.01, n)
    pred_a = actual_returns + rng.normal(0, 0.001, n)   # A is very close to actual
    pred_b = actual_returns + rng.normal(0, 0.02, n)    # B is much noisier

    result = diebold_mariano_style_test(pred_a, pred_b, actual_returns)
    assert result.significant_at_5pct
    assert result.mean_loss_differential < 0  # A's squared error is lower than B's


def test_diebold_mariano_finds_no_significant_difference_for_equally_noisy_models():
    rng = np.random.default_rng(3)
    n = 300
    actual_returns = rng.normal(0, 0.01, n)
    pred_a = actual_returns + rng.normal(0, 0.01, n)
    pred_b = actual_returns + rng.normal(0, 0.01, n)  # same noise level as A, independent draw

    result = diebold_mariano_style_test(pred_a, pred_b, actual_returns)
    assert not result.significant_at_5pct


def test_mcnemar_reports_no_difference_for_identical_predictions():
    """Regression test: with zero disagreements, statsmodels' continuity-corrected
    statistic is 1/0 = inf, which used to be reported as p = 0 ("significant")."""
    rng = np.random.default_rng(0)
    actual = rng.normal(size=200)
    preds = np.ones(200)
    result = paired_mcnemar_test(preds, preds.copy(), actual)
    assert result.pvalue == 1.0
    assert not result.significant_at_5pct


def test_direction_metrics_score_a_constant_predictor_at_chance():
    from spy_return_prediction.evaluate import compute_direction_metrics

    actual_up = np.array([1, 1, 1, 0, 1, 0, 1, 1, 0, 1], dtype=bool)
    m = compute_direction_metrics(np.ones(10, dtype=bool), actual_up)
    assert m.accuracy == pytest.approx(0.7)       # plain accuracy rewards "always up"...
    assert m.balanced_accuracy == pytest.approx(0.5)  # ...balanced accuracy does not
    assert m.frac_predicted_up == 1.0
    assert m.base_rate_up == pytest.approx(0.7)


def test_choose_threshold_separates_perfectly_separable_scores():
    from spy_return_prediction.evaluate import choose_threshold

    rng = np.random.default_rng(1)
    up = rng.random(500) < 0.6
    scores = np.where(up, rng.uniform(0.55, 0.9, 500), rng.uniform(0.1, 0.45, 500))
    t = choose_threshold(scores, up)
    assert 0.45 <= t < 0.55
    assert np.mean((scores > t) == up) == 1.0


def test_out_of_sample_r2_is_zero_for_the_benchmark_and_positive_for_a_better_forecast():
    from spy_return_prediction.evaluate import out_of_sample_r2

    actual = np.array([0.01, -0.02, 0.015, 0.0])
    bench = np.full(4, 0.001)
    assert out_of_sample_r2(bench, actual, bench) == pytest.approx(0.0)
    assert out_of_sample_r2(actual, actual, bench) == pytest.approx(1.0)
    assert out_of_sample_r2(-actual, actual, bench) < 0


def test_return_forecast_metrics_handle_constant_predictions():
    from spy_return_prediction.evaluate import compute_return_forecast_metrics

    actual = np.array([0.01, -0.02, 0.015, 0.0])
    m = compute_return_forecast_metrics(np.zeros(4), actual, np.full(4, 0.001))
    assert np.isnan(m.ic_pearson) and np.isnan(m.ic_spearman)
    assert m.bias == pytest.approx(-actual.mean())


def test_probability_metrics_of_a_constant_prior():
    from spy_return_prediction.evaluate import compute_probability_metrics

    y = np.array([1, 1, 1, 0])
    m = compute_probability_metrics(np.full(4, 0.75), y)
    assert m.brier == pytest.approx(np.mean((0.75 - y) ** 2))
    assert m.mean_predicted == pytest.approx(0.75)


def test_moving_block_bootstrap_indices_are_contiguous_blocks():
    from spy_return_prediction.evaluate import moving_block_bootstrap_indices

    idx = moving_block_bootstrap_indices(n=100, block_length=10, n_boot=50, seed=0)
    assert idx.shape == (50, 100)
    assert idx.min() >= 0 and idx.max() <= 99
    blocks = idx.reshape(50, 10, 10)
    assert np.all(np.diff(blocks, axis=2) == 1)  # consecutive rows inside every block


def test_bootstrap_ci_covers_the_mean_of_iid_noise():
    from spy_return_prediction.evaluate import bootstrap_ci

    x = np.random.default_rng(0).normal(size=2000)
    lo, hi = bootstrap_ci(lambda i: x[i].mean(), len(x), block_length=20, n_boot=500, seed=1)
    assert lo < 0 < hi
    assert hi - lo < 0.2
