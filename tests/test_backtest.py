"""Correctness tests for backtest.py: alignment, costs, compounding, benchmarks."""

import numpy as np
import pandas as pd
import pytest

from spy_return_prediction.backtest import (
    BacktestAssumptions,
    alpha_beta,
    benchmark_signals,
    execution_returns,
    max_drawdown,
    performance_metrics,
    positions_from_calls,
    simulate,
    size_by_volatility,
)


def _prices(n=300, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    return pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=n), "Open": open_, "Close": close})


def test_execution_returns_use_the_documented_price_intervals():
    prices = pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=4),
                           "Open": [10.0, 11.0, 12.0, 13.0], "Close": [10.5, 11.5, 12.5, 13.5]})
    close = execution_returns(prices, "close")
    nxt = execution_returns(prices, "next_open")
    # decided at close of day 0: "close" earns Close[0]->Close[1]; "next_open" earns Open[1]->Open[2]
    assert close[0] == pytest.approx(11.5 / 10.5 - 1)
    assert nxt[0] == pytest.approx(12.0 / 11.0 - 1)
    assert np.isnan(close[-1]) and np.isnan(nxt[-1]) and np.isnan(nxt[-2])


def test_positions_after_day_k_cannot_change_returns_up_to_day_k():
    """No look-ahead in accounting: perturbing future positions leaves the past alone."""
    prices = _prices()
    r = execution_returns(prices, "next_open")[:-2]
    rng = np.random.default_rng(1)
    pos = rng.integers(0, 2, len(r)).astype(float)
    pos2 = pos.copy()
    pos2[200:] = 1 - pos2[200:]
    a = BacktestAssumptions()
    s1, s2 = simulate(pos, r, a), simulate(pos2, r, a)
    pd.testing.assert_frame_equal(s1.iloc[:200], s2.iloc[:200])


def test_always_long_equals_buy_and_hold_compounded_minus_one_entry_cost():
    prices = _prices()
    r = execution_returns(prices, "close")[:-1]
    a = BacktestAssumptions(execution="close", cost_bps=5.0)
    sim = simulate(np.ones(len(r)), r, a)
    # Buy-and-hold compounds every daily return; the only difference is the single
    # 5 bps entry trade, deducted from day 0's return.
    buy_and_hold = np.prod(1 + r)
    entry_adjustment = (1 + r[0] - 5e-4) / (1 + r[0])
    assert sim["equity"].iloc[-1] == pytest.approx(buy_and_hold * entry_adjustment, rel=1e-12)
    assert sim["turnover"].sum() == pytest.approx(1.0)


def test_cost_is_charged_per_unit_of_position_change():
    a = BacktestAssumptions(cost_bps=10.0)
    sim = simulate(np.array([0.0, 1.0, 1.0, 0.0, -1.0]), np.zeros(5), a)
    np.testing.assert_allclose(sim["turnover"], [0, 1, 0, 1, 1])
    assert sim["cost"].sum() == pytest.approx(3 * 10 / 10_000)
    assert sim["borrow"].iloc[4] > 0 and sim["borrow"].iloc[:4].sum() == 0


def test_flat_position_earns_cash_only_and_pays_nothing():
    r = np.random.default_rng(0).normal(0, 0.01, 50)
    sim = simulate(np.zeros(50), r, BacktestAssumptions(cash_rate_annual=0.0252))
    np.testing.assert_allclose(sim["net"], 0.0252 / 252)
    assert sim["cost"].sum() == 0


def test_simulate_rejects_misaligned_or_missing_inputs():
    with pytest.raises(ValueError):
        simulate(np.ones(3), np.zeros(4), BacktestAssumptions())
    with pytest.raises(ValueError):
        simulate(np.ones(3), np.array([0.0, np.nan, 0.0]), BacktestAssumptions())


def test_max_drawdown_of_a_known_path():
    assert max_drawdown(np.array([1.1, 1.21, 0.605, 0.9])) == pytest.approx(-0.5)
    assert max_drawdown(np.array([0.8, 1.2])) == pytest.approx(-0.2)  # starting capital counts as a peak


def test_alpha_beta_recovers_a_half_exposure_strategy():
    m = np.random.default_rng(0).normal(0.0004, 0.01, 2000)
    ab = alpha_beta(0.5 * m, m)
    assert ab["beta"] == pytest.approx(0.5)
    assert ab["alpha_annual"] == pytest.approx(0.0, abs=1e-12)


def test_buy_and_hold_metrics_have_beta_one_and_zero_alpha():
    prices = _prices(600)
    r = execution_returns(prices, "close")[:-1]
    a = BacktestAssumptions(execution="close", cost_bps=0.0)
    m = performance_metrics(simulate(np.ones(len(r)), r, a), r, a)
    assert m["beta"] == pytest.approx(1.0) and m["alpha_annual"] == pytest.approx(0.0, abs=1e-12)
    assert m["pct_invested"] == 1.0
    assert m["total_return"] == pytest.approx(np.prod(1 + r) - 1)


def test_benchmark_signals_use_only_past_prices():
    prices = _prices(400)
    sig = benchmark_signals(prices)
    perturbed = prices.copy()
    perturbed.loc[300:, "Close"] *= 2.0
    sig2 = benchmark_signals(perturbed)
    for name in sig:
        np.testing.assert_array_equal(sig[name][:300], sig2[name][:300])
    assert not sig["Momentum (12m)"][:252].any()  # no signal without a full lookback


def test_volatility_targeting_scales_and_caps_exposure():
    pos = np.ones(3)
    daily_vol = np.array([0.10, 0.20, 0.05]) / np.sqrt(252)
    np.testing.assert_allclose(size_by_volatility(pos, daily_vol, 0.10), [1.0, 0.5, 1.0])
    assert positions_from_calls(np.array([True, False]), "long_short").tolist() == [1.0, -1.0]
