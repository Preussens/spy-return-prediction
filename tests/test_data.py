"""
Tests for spy_return_prediction.data.

These cover the specific invariants a downstream consumer of this data relies on
implicitly throughout the rest of the pipeline (positive prices, logically
consistent OHLC bars, no zero-volume days) and the reproducibility contract of
the synthetic fallback (same seed -> identical output), since that fallback is
also what CI uses as its fixture.
"""

import numpy as np
import pandas as pd
import pytest

from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, generate_synthetic_spy, load_spy_data


@pytest.fixture
def cfg() -> PipelineConfig:
    return PipelineConfig()


@pytest.fixture
def synthetic_df(cfg: PipelineConfig) -> pd.DataFrame:
    return generate_synthetic_spy(cfg.synthetic, cfg.seed)


def test_synthetic_spy_has_expected_shape(synthetic_df, cfg):
    assert len(synthetic_df) == cfg.synthetic.n_days
    assert set(synthetic_df.columns) == {"Date", "Open", "High", "Low", "Close", "Volume", "OpenInt"}


def test_synthetic_spy_high_is_the_max_of_the_bar(synthetic_df):
    assert (synthetic_df["High"] >= synthetic_df["Low"]).all()
    assert (synthetic_df["High"] >= synthetic_df["Open"]).all()
    assert (synthetic_df["High"] >= synthetic_df["Close"]).all()


def test_synthetic_spy_low_is_the_min_of_the_bar(synthetic_df):
    assert (synthetic_df["Low"] <= synthetic_df["Open"]).all()
    assert (synthetic_df["Low"] <= synthetic_df["Close"]).all()


def test_synthetic_spy_prices_are_strictly_positive(synthetic_df):
    price_cols = ["Open", "High", "Low", "Close"]
    assert (synthetic_df[price_cols] > 0).all().all()


def test_synthetic_spy_volume_is_strictly_positive(synthetic_df):
    # A real zero-volume trading day would be a genuine data anomaly worth flagging;
    # the synthetic generator should never produce one, since it isn't modeling that.
    assert (synthetic_df["Volume"] > 0).all()


def test_synthetic_spy_dates_are_business_days_and_sorted(synthetic_df):
    assert synthetic_df["Date"].is_monotonic_increasing
    weekdays = synthetic_df["Date"].dt.day_of_week
    assert weekdays.max() <= 4  # 0=Monday .. 4=Friday, no weekend rows


def test_synthetic_spy_is_deterministic_given_same_seed(cfg):
    df_a = generate_synthetic_spy(cfg.synthetic, seed=123)
    df_b = generate_synthetic_spy(cfg.synthetic, seed=123)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_synthetic_spy_different_seeds_give_different_paths(cfg):
    df_a = generate_synthetic_spy(cfg.synthetic, seed=1)
    df_b = generate_synthetic_spy(cfg.synthetic, seed=2)
    assert not df_a["Close"].equals(df_b["Close"])


def test_load_spy_data_falls_back_gracefully_without_kaggle_credentials(cfg):
    # This environment (and CI) has no Kaggle credentials, so this exercises the
    # real fallback path end to end, not just the synthetic generator in isolation.
    result = load_spy_data(cfg.synthetic, cfg.seed)
    assert isinstance(result.used_synthetic, bool)
    if result.used_synthetic:
        assert "SYNTHETIC" in result.source_note
    assert len(result.df) > 0
    assert {"Date", "Open", "High", "Low", "Close", "Volume"}.issubset(result.df.columns)


def test_clean_spy_data_drops_openint_and_sorts(cfg):
    raw = generate_synthetic_spy(cfg.synthetic, cfg.seed)
    # Shuffle rows to confirm clean_spy_data actually re-sorts rather than assuming order
    shuffled = raw.sample(frac=1.0, random_state=0).reset_index(drop=True)
    cleaned = clean_spy_data(shuffled)
    assert "OpenInt" not in cleaned.columns
    assert cleaned["Date"].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(cleaned["Date"])
    assert "Return" in cleaned.columns
    # First row's return is necessarily NaN (no prior close to compute a change from)
    assert np.isnan(cleaned["Return"].iloc[0])


def test_force_synthetic_env_var_skips_the_download(monkeypatch, cfg):
    monkeypatch.setenv("SPY_FORCE_SYNTHETIC", "1")
    result = load_spy_data(cfg.synthetic, cfg.seed)
    assert result.used_synthetic
    assert "SPY_FORCE_SYNTHETIC" in result.source_note
    pd.testing.assert_frame_equal(result.df, generate_synthetic_spy(cfg.synthetic, cfg.seed))
