"""
Feature engineering for the SPY next-day-return prediction pipeline.

engineer_features() builds the technical indicators used by every model in this
project (returns at multiple horizons, distance from moving averages, RSI,
volatility ratio, Bollinger position, true range, volume change) plus the
next-day-return target and its binary up/down label. Every price-derived
feature is expressed relative to the current price, never as a raw price level,
so the features stay in-distribution as SPY's price level trends over time.

chronological_split() and scale_features() implement the pipeline's core
no-leakage discipline: the split happens before scaling, and scalers are fit
only on the training split, exactly as the original notebook does. This
discipline is deliberately kept as separate, explicit functions rather than
folded into one "prepare_data" call, so each step's contract (and the leakage
it avoids) stays visible and independently testable.

create_sequences() builds the sliding 10-day windows the LSTM consumes.
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import LABEL_COLUMN, PipelineConfig


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


TARGET_KINDS = ("simple", "log", "drift_adjusted")


def _targets(close: pd.Series, horizon: int, kind: str) -> tuple[pd.Series, pd.Series]:
    """
    (target, target_realized) for forecast horizon h on the full close series.

      target[i]          the quantity forecast at day i's close, over days i -> i+h:
          simple          C[i+h] / C[i] - 1
          log             ln(C[i+h] / C[i])
          drift_adjusted  (C[i+h] / C[i] - 1) - m[i], where m[i] is the mean of every
                          h-day return REALISED by day i (R_h[j] = C[j]/C[j-h] - 1, j <= i).
                          The expected return is estimated with past data only, at the
                          same horizon, so subtracting it adds no future information.
      target_realized[i] the same quantity for the window that ENDED at day i, i.e. the
                         most recent value of the target known at day i's close. Used by
                         the point-in-time baselines (historical mean/median, persistence).
                         For h = 1, simple, it equals return_1d.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    fwd_simple = close.shift(-horizon) / close - 1
    past_simple = close / close.shift(horizon) - 1
    if kind == "simple":
        return fwd_simple, past_simple
    if kind == "log":
        return np.log(close.shift(-horizon) / close), np.log(close / close.shift(horizon))
    if kind == "drift_adjusted":
        drift = past_simple.expanding().mean()  # m[i]: mean of h-day returns realised by day i
        return fwd_simple - drift, past_simple - drift.shift(horizon)
    raise ValueError(f"unknown target kind {kind!r}; expected one of {TARGET_KINDS}")


def engineer_features(df: pd.DataFrame, horizon: int = 1, target_kind: str = "simple") -> pd.DataFrame:
    """
    Takes a cleaned OHLCV dataframe (must already have a 'Return' column, e.g.
    from data.clean_spy_data) and returns a new dataframe with every engineered
    feature, the target column (`target_col`, see _targets(); default: next-day
    simple return), `target_realized` and the binary label. Rows with NaNs in any
    rolling-window feature (the warm-up period) are dropped, as are the final
    `horizon` rows, whose target is not yet known. Missing targets are DROPPED,
    never labelled as "down".

    Every feature at row i uses only data up to and including day i (OHLCV of
    day i is known at its close). See the feature table in README.md.
    """
    out = df.copy()
    out = out.rename(columns={"Return": "return_1d"})
    out["return_5d"] = out["Close"].pct_change(5)
    out["return_10d"] = out["Close"].pct_change(10)

    # Distance of Close from each moving average, as a fraction (Close / SMA - 1).
    # Raw SMA price levels are NOT used: SPY's price trends upward, so a scaler fit
    # on the training years maps test-period SMAs far outside the training range
    # (scaled values of ~160-270 vs. a fitted range of +/-100 on the real data),
    # forcing every model to extrapolate. These ratios are scale-free and stationary.
    for window in (5, 10, 20, 50):
        sma = out["Close"].rolling(window).mean()
        out[f"dist_sma_{window}"] = out["Close"] / sma - 1
        out[f"sma_{window}"] = sma  # legacy raw level; only used by LEGACY_FEATURE_COLUMNS

    out["RSI"] = _compute_rsi(out["Close"])

    out["vol_ratio"] = (
        out["Close"].pct_change().rolling(5).std()
        / out["Close"].pct_change().rolling(20).std()
    )

    rolling_mean = out["Close"].rolling(20).mean()
    rolling_std = out["Close"].rolling(20).std()
    out["bollinger_position"] = (out["Close"] - rolling_mean) / (2 * rolling_std)

    # True range as a fraction of Close, for the same reason as dist_sma_*: a
    # dollar-denominated range grows with the price level.
    # (Close here is the PREVIOUS close in the textbook definition of true range;
    # this formula uses the same-day close, as the original notebook did. Kept
    # unchanged so the feature ablation isolates the scale fix alone.)
    out["true_range"] = out[["High", "Close"]].max(axis=1) - out[["Low", "Close"]].min(axis=1)
    out["true_range_pct"] = out["true_range"] / out["Close"]

    out["volume_change"] = out["Volume"].pct_change()

    # 21-day rolling volatility of returns, used by the walk-forward regime-stability
    # check. (The original notebook referenced this column in that section without
    # ever defining it -- it is computed here, alongside every other rolling-window
    # feature, so it is always available.)
    out["rolling_vol_21"] = out["Close"].pct_change().rolling(21).std()

    # ---- extended scale-free features (EXTENDED_FEATURE_COLUMNS) ----------------
    # Every window is <= 50 days, so adding them does not shorten the sample.
    close, high, low, open_ = out["Close"], out["High"], out["Low"], out["Open"]
    prev_close = close.shift(1)
    ret = close.pct_change()
    true_range_prev = pd.concat([high, prev_close], axis=1).max(axis=1) - pd.concat([low, prev_close], axis=1).min(axis=1)
    out["atr_14_pct"] = true_range_prev.ewm(alpha=1 / 14, adjust=False).mean() / close  # Wilder ATR / price
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / close                                   # MACD as a fraction of price
    out["macd_pct"] = macd
    out["macd_hist_pct"] = macd - macd.ewm(span=9, adjust=False).mean()
    out["dist_ema_20"] = close / close.ewm(span=20, adjust=False).mean() - 1
    out["ret_zscore_20"] = (ret - ret.rolling(20).mean()) / ret.rolling(20).std()
    out["ewm_vol_20"] = ret.ewm(span=20, adjust=False).std()
    out["downside_vol_20"] = np.sqrt((np.minimum(ret, 0.0) ** 2).rolling(20).mean())
    out["rel_volume_20"] = out["Volume"] / out["Volume"].rolling(20).mean() - 1
    out["overnight_ret"] = open_ / prev_close - 1                     # close(i-1) -> open(i)
    out["intraday_ret"] = close / open_ - 1                           # open(i) -> close(i)
    # Parkinson (1980) range-based volatility: uses the high-low range, which is a
    # more efficient volatility estimator than close-to-close returns.
    out["parkinson_vol_20"] = np.sqrt((np.log(high / low) ** 2).rolling(20).mean() / (4 * np.log(2)))

    out = out.dropna(subset=["dist_sma_5", "dist_sma_10", "dist_sma_20", "dist_sma_50",
                             "vol_ratio", "bollinger_position"])

    target, realized = _targets(df["Close"], horizon, target_kind)  # on the FULL series, before any row drop
    out["target_col"] = target.loc[out.index]
    out["target_realized"] = realized.loc[out.index]
    out = out.dropna().reset_index(drop=True)
    # Binary direction label (1 = next day up) for the classification models.
    # Derived from the UNSCALED target: MinMax scaling does not preserve zero, so
    # the sign of the scaled target is not the sign of the real return.
    out[LABEL_COLUMN] = (out["target_col"] > 0).astype(np.float32)
    return out


def chronological_split(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits df into (train, val, test) by row order -- NOT randomly -- so no row
    from the future ever appears in an earlier split. This must happen before
    any scaler is fit; see scale_features().
    """
    n = df.shape[0]
    train_end = int(n * cfg.split.train_frac)
    val_end = int(n * cfg.split.val_frac)
    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    return train, val, test


def scale_features(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, cfg: PipelineConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, "MinMaxScaler | StandardScaler", "MinMaxScaler | StandardScaler"]:
    """
    Fits a scaler (cfg.scaler: StandardScaler or MinMaxScaler) on feature_columns,
    and a separate one on target_column, using ONLY the training split, then
    applies (transform, never fit) them to val and test. Returns new dataframes
    (inputs are not mutated) plus the fitted scalers, which downstream code needs
    to invert predictions back to real return units. Both scalers are affine
    (x -> a*x + b), so a scaled value's SIGN is not the real value's sign: always
    inverse-transform before interpreting a predicted return as up or down.
    """
    train, val, test = train.copy(), val.copy(), test.copy()

    def make_scaler():
        if cfg.scaler == "minmax":
            return MinMaxScaler(feature_range=cfg.feature_scale_range)
        if cfg.scaler == "standard":
            return StandardScaler()
        raise ValueError(f"unknown scaler {cfg.scaler!r}; expected 'standard' or 'minmax'")

    feature_scaler = make_scaler()
    train[list(cfg.feature_columns)] = feature_scaler.fit_transform(train[list(cfg.feature_columns)])
    val[list(cfg.feature_columns)] = feature_scaler.transform(val[list(cfg.feature_columns)])
    test[list(cfg.feature_columns)] = feature_scaler.transform(test[list(cfg.feature_columns)])

    target_scaler = make_scaler()
    train[[cfg.target_column]] = target_scaler.fit_transform(train[[cfg.target_column]])
    val[[cfg.target_column]] = target_scaler.transform(val[[cfg.target_column]])
    test[[cfg.target_column]] = target_scaler.transform(test[[cfg.target_column]])

    return train, val, test, feature_scaler, target_scaler


def create_sequences(
    df: pd.DataFrame, cfg: PipelineConfig
) -> tuple[np.ndarray, np.ndarray, list, list]:
    """
    Builds sliding-window sequences for the LSTM. Timing convention (the same one
    the tabular models use, row by row):

        row i's features are known at the CLOSE of day i;
        row i's target_col is the return from Close[i] to Close[i+1].

    So for each forecast row i:
        X[k]            = feature rows i-look_back+1 .. i (inclusive) -- the most
                          recent look_back days, ENDING on the forecast day;
        y[k]            = target_column at rows i .. i+horizon-1;
        dates[k]        = Date[i], the day the forecast is made (at its close);
        close_prices[k] = Close[i], the base price the forecast return is applied to,
                          so Close[i] * (1 + y) is the next day's close.

    (A previous version ended the window at row i-1 and used Close[i-1] as the
    base price. That handed the LSTM one-day-stale inputs relative to the tabular
    models, and made every reconstructed "actual price" differ from the true
    next-day close by about one average day's move.)

    Every row i with a full window yields exactly one sequence. To get one
    sequence per row of a validation/test split, prepend the preceding split's
    last look_back - 1 rows -- see with_lookback_context().
    """
    look_back, horizon = cfg.sequence.look_back, cfg.sequence.forecast_horizon
    feature_cols, target_col = list(cfg.feature_columns), cfg.target_column

    features = df[feature_cols].to_numpy()
    target = df[target_col].to_numpy()
    date_col = df["Date"].to_list()
    close_col = df["Close"].to_list()

    X, y, dates, close_prices = [], [], [], []
    for i in range(look_back - 1, df.shape[0] - horizon + 1):
        X.append(features[i - look_back + 1:i + 1, :])
        y.append(target[i:i + horizon])
        dates.append(date_col[i])
        close_prices.append(close_col[i])

    return np.array(X), np.array(y), dates, close_prices


def with_lookback_context(previous: pd.DataFrame, current: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """
    Prepends the last look_back - 1 rows of the preceding split to `current`, so
    create_sequences() yields exactly one sequence per row of `current`. The
    prepended rows only ever appear as INPUT history (they are earlier in time),
    never as targets, so this does not leak anything from `current` backwards.
    """
    context = previous.tail(cfg.sequence.look_back - 1)
    return pd.concat([context, current]).reset_index(drop=True)
