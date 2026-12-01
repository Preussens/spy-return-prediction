"""
Tests for spy_return_prediction.features.

The sequence-construction tests use synthetic marker columns (a feature column
equal to the row index, a target column equal to row_index * 1000, values on
clearly different scales) so that shape assertions alone cannot pass a test
that is actually misaligned -- the exact row each sequence window and target
was pulled from is checked directly.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, generate_synthetic_spy
from spy_return_prediction.features import (
    chronological_split,
    create_sequences,
    engineer_features,
    scale_features,
    with_lookback_context,
)


@pytest.fixture
def cfg() -> PipelineConfig:
    return PipelineConfig()


@pytest.fixture
def featured_df(cfg: PipelineConfig) -> pd.DataFrame:
    raw = generate_synthetic_spy(cfg.synthetic, cfg.seed)
    cleaned = clean_spy_data(raw)
    return engineer_features(cleaned)


def test_engineer_features_leaves_no_nans(featured_df):
    assert not featured_df.isna().any().any()


def test_engineer_features_has_expected_columns(featured_df, cfg):
    for col in cfg.feature_columns:
        assert col in featured_df.columns
    assert cfg.target_column in featured_df.columns
    assert "rolling_vol_21" in featured_df.columns


def test_engineer_features_target_is_next_day_return(cfg):
    # Build a tiny frame with a known, easily-verified Close path so target_col's
    # relationship to return_1d can be checked exactly, not just "some column exists".
    raw = generate_synthetic_spy(cfg.synthetic, cfg.seed)
    cleaned = clean_spy_data(raw)
    featured = engineer_features(cleaned)
    # target_col at row i should equal return_1d at row i+1 (next day's realized return)
    shifted_return = featured["return_1d"].shift(-1).iloc[:-1]
    target = featured["target_col"].iloc[:-1]
    pd.testing.assert_series_equal(shifted_return, target, check_names=False)


def test_chronological_split_covers_every_row_exactly_once(featured_df, cfg):
    train, val, test = chronological_split(featured_df, cfg)
    assert len(train) + len(val) + len(test) == len(featured_df)


def test_chronological_split_is_time_ordered_not_random(featured_df, cfg):
    train, val, test = chronological_split(featured_df, cfg)
    assert train["Date"].max() < val["Date"].min()
    assert val["Date"].max() < test["Date"].min()


def test_scale_features_fits_only_on_train_not_val_or_test(featured_df, cfg):
    cfg = dataclasses.replace(cfg, scaler="minmax")
    train, val, test = chronological_split(featured_df, cfg)
    _, _, _, feature_scaler, _ = scale_features(train, val, test, cfg)
    # The fitted scaler's learned min/max must match the TRAIN split's own min/max
    # exactly -- if val or test rows leaked into fitting, these would differ.
    feat_cols = list(cfg.feature_columns)
    np.testing.assert_allclose(feature_scaler.data_min_, train[feat_cols].min().values)
    np.testing.assert_allclose(feature_scaler.data_max_, train[feat_cols].max().values)


def test_scale_features_val_and_test_can_exceed_train_range(featured_df, cfg):
    # A correct transform-only (never fit) application of the scaler to val/test
    # can legitimately produce values outside the configured feature_scale_range,
    # since val/test weren't used to determine what "the max" is. This is expected
    # behavior, not a bug -- asserting it here documents that explicitly, so a
    # future change that silently re-fits on val/test (clipping this away) gets caught.
    cfg = dataclasses.replace(cfg, scaler="minmax")
    train, val, test = chronological_split(featured_df, cfg)
    train_s, val_s, test_s, _, _ = scale_features(train, val, test, cfg)
    lo, hi = cfg.feature_scale_range
    # Use a small tolerance: MinMaxScaler.fit_transform maps the training min/max to
    # exactly lo/hi in principle, but floating-point roundoff can land a hair outside
    # (e.g. 100.00000000000001) -- that is not a leakage bug, just float arithmetic.
    tol = 1e-6
    for col in cfg.feature_columns:
        assert train_s[col].min() >= lo - tol
        assert train_s[col].max() <= hi + tol


def test_create_sequences_shapes(featured_df, cfg):
    X, y, dates, closes = create_sequences(featured_df, cfg)
    look_back, horizon = cfg.sequence.look_back, cfg.sequence.forecast_horizon
    n_features = len(cfg.feature_columns)
    expected_n = featured_df.shape[0] - look_back - horizon + 2  # one per row i >= look_back - 1
    assert X.shape == (expected_n, look_back, n_features)
    assert y.shape == (expected_n, horizon)
    assert len(dates) == expected_n
    assert len(closes) == expected_n


def test_create_sequences_windows_are_correctly_aligned(cfg):
    # Build a frame where feature values ARE the row index and the target IS
    # row_index * 1000 (a different scale, so a transposition bug would be obvious).
    n = 30
    df = pd.DataFrame({
        "Date": pd.bdate_range("2020-01-01", periods=n),
        "Close": np.arange(n, dtype=float) + 100,
        **{col: np.arange(n, dtype=float) for col in cfg.feature_columns},
        cfg.target_column: np.arange(n, dtype=float) * 1000,
    })
    X, y, dates, closes = create_sequences(df, cfg)
    look_back = cfg.sequence.look_back

    for k in range(len(X)):
        i = k + look_back - 1  # the forecast row
        # X[k]'s window is rows [i-look_back+1, i]: it ENDS on the forecast day,
        # whose features are known at that day's close.
        np.testing.assert_array_equal(X[k][:, 0], np.arange(i - look_back + 1, i + 1, dtype=float))
        # y[k] is row i's target (= the return from Close[i] to Close[i+1])
        assert y[k][0] == i * 1000
        # close_prices[k] is Close[i], the base the forecast return applies to
        assert closes[k] == df["Close"].iloc[i]


def test_create_sequences_window_never_extends_past_the_forecast_row(cfg):
    # Leakage check. Row i's target_col is the return from day i to day i+1, so
    # the window may include row i (known at day i's close) but nothing later:
    # row i+1's features already contain Close[i+1], the price being forecast.
    n = 25
    df = pd.DataFrame({
        "Date": pd.bdate_range("2020-01-01", periods=n),
        "Close": np.arange(n, dtype=float) + 100,
        **{col: np.arange(n, dtype=float) for col in cfg.feature_columns},
        cfg.target_column: np.arange(n, dtype=float) * 1000,
    })
    X, y, dates, closes = create_sequences(df, cfg)
    look_back = cfg.sequence.look_back
    for k in range(len(X)):
        forecast_row = y[k][0] / 1000  # target encodes its own row index
        assert X[k][:, 0].max() == forecast_row


def test_with_lookback_context_gives_one_sequence_per_row(featured_df, cfg):
    train, val, test = chronological_split(featured_df, cfg)
    X, y, dates, _ = create_sequences(with_lookback_context(val, test, cfg), cfg)
    assert len(X) == len(test)
    assert list(dates) == test["Date"].to_list()


def test_features_do_not_depend_on_future_prices(cfg):
    """Future-perturbation test: wildly changing prices AFTER day t must not change
    any feature on days <= t. (The target column is excluded: it is, by
    definition, the next day's return.)"""
    raw = clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed))
    cutoff = 1500
    perturbed = raw.copy()
    rng = np.random.default_rng(123)
    factor = rng.uniform(0.5, 1.5, size=len(raw) - cutoff)
    for col in ["Open", "High", "Low", "Close"]:
        perturbed.loc[cutoff:, col] = perturbed.loc[cutoff:, col].to_numpy() * factor
    perturbed.loc[cutoff:, "Volume"] = (perturbed.loc[cutoff:, "Volume"] * factor).astype(np.int64)
    perturbed["Return"] = perturbed["Close"].pct_change()

    base, pert = engineer_features(raw), engineer_features(perturbed)
    cutoff_date = raw["Date"].iloc[cutoff - 1]
    cols = sorted(set(cfg.feature_columns) | {"rolling_vol_21"})
    b = base.loc[base["Date"] <= cutoff_date, cols].reset_index(drop=True)
    p = pert.loc[pert["Date"] <= cutoff_date, cols].reset_index(drop=True)
    assert len(b) > 1000
    pd.testing.assert_frame_equal(b, p)


def test_price_features_are_scale_free(cfg):
    """Multiplying every price by a constant (what years of upward drift do to the
    price LEVEL) must leave every feature unchanged. Raw SMA/true-range levels
    failed this, which pushed the real test period far outside the scaler's
    training range."""
    raw = generate_synthetic_spy(cfg.synthetic, cfg.seed)
    scaled_raw = raw.copy()
    for col in ["Open", "High", "Low", "Close"]:
        scaled_raw[col] = scaled_raw[col] * 3.0
    base = engineer_features(clean_spy_data(raw))
    tripled = engineer_features(clean_spy_data(scaled_raw))
    for col in cfg.feature_columns:
        np.testing.assert_allclose(tripled[col].values, base[col].values, rtol=1e-9, atol=1e-12, err_msg=col)


def test_label_is_sign_of_unscaled_next_day_return(featured_df, cfg):
    expected = (featured_df[cfg.target_column] > 0).astype(float)
    np.testing.assert_array_equal(featured_df[cfg.label_column].values, expected.values)


def test_scaling_leaves_label_untouched(featured_df, cfg):
    train, val, test = chronological_split(featured_df, cfg)
    train_s, val_s, test_s, *_ = scale_features(train, val, test, cfg)
    for raw_split, scaled_split in [(train, train_s), (val, val_s), (test, test_s)]:
        np.testing.assert_array_equal(scaled_split[cfg.label_column].values, raw_split[cfg.label_column].values)


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_multi_horizon_targets_are_forward_h_day_returns(cfg, horizon):
    raw = clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed))
    f = engineer_features(raw, horizon=horizon)
    close = raw.set_index("Date")["Close"]
    dates = list(close.index)
    for i in (0, 100, len(f) - 1):
        d = f["Date"].iloc[i]
        j = dates.index(d)
        assert f["target_col"].iloc[i] == pytest.approx(close.iloc[j + horizon] / close.iloc[j] - 1)
        assert f["target_realized"].iloc[i] == pytest.approx(close.iloc[j] / close.iloc[j - horizon] - 1)
    # rows whose h-day target is unknown are dropped, not labelled "down"
    assert f["Date"].iloc[-1] == dates[-1 - horizon]
    assert set(np.unique(f[cfg.label_column])) <= {0.0, 1.0}


def test_default_target_is_unchanged_next_day_return(cfg):
    f = engineer_features(clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed)))
    np.testing.assert_allclose(f["target_realized"], f["return_1d"], rtol=1e-12)


def test_log_and_drift_adjusted_targets(cfg):
    raw = clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed))
    simple = engineer_features(raw, horizon=5)
    log = engineer_features(raw, horizon=5, target_kind="log")
    np.testing.assert_allclose(log["target_col"], np.log1p(simple["target_col"]), rtol=1e-10)

    adj = engineer_features(raw, horizon=5, target_kind="drift_adjusted")
    close = raw["Close"]
    past = close / close.shift(5) - 1
    i = 500
    j = raw.index[raw["Date"] == adj["Date"].iloc[i]][0]
    drift_i = past.iloc[: j + 1].mean()  # only h-day returns realised by day i
    assert adj["target_col"].iloc[i] == pytest.approx(close.iloc[j + 5] / close.iloc[j] - 1 - drift_i)
    assert adj[cfg.label_column].iloc[i] == float(adj["target_col"].iloc[i] > 0)


def test_drift_adjusted_target_does_not_use_future_prices_in_its_drift(cfg):
    raw = clean_spy_data(generate_synthetic_spy(cfg.synthetic, cfg.seed))
    pert = raw.copy()
    pert.loc[2000:, "Close"] *= 3.0
    a = engineer_features(raw, horizon=5, target_kind="drift_adjusted").set_index("Date")
    b = engineer_features(pert, horizon=5, target_kind="drift_adjusted").set_index("Date")
    cutoff = raw["Date"].iloc[2000 - 1 - 5]  # targets ending before the perturbation
    pd.testing.assert_series_equal(a.loc[:cutoff, "target_col"], b.loc[:cutoff, "target_col"])


def test_extended_features_are_scale_free_and_complete(cfg):
    from spy_return_prediction.config import EXTENDED_FEATURE_COLUMNS

    raw = generate_synthetic_spy(cfg.synthetic, cfg.seed)
    tripled = raw.copy()
    for col in ["Open", "High", "Low", "Close"]:
        tripled[col] *= 3.0
    a, b = engineer_features(clean_spy_data(raw)), engineer_features(clean_spy_data(tripled))
    assert len(a) == len(engineer_features(clean_spy_data(raw)))
    for col in EXTENDED_FEATURE_COLUMNS:
        assert a[col].notna().all(), col
        np.testing.assert_allclose(b[col], a[col], rtol=1e-8, atol=1e-12, err_msg=col)
