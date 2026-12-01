"""
Central configuration for the SPY next-day-return prediction pipeline.

Every hyperparameter that was previously a bare literal scattered across notebook
cells (look_back=10, lr=0.001, dropout=0.2, ...) lives here instead, as a single,
typed, documented source of truth. Downstream modules take a PipelineConfig
instance rather than reading module-level constants, so a script or test can
override any subset of hyperparameters without touching the pipeline code itself.

Hyperparameter defaults below match the values used throughout the original
notebook. The feature set does NOT: price-level features (SMAs, true range) are
expressed relative to the current price here, which the notebook does not do --
see FEATURE_COLUMNS.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SplitConfig:
    """Chronological train/val/test split fractions. train_frac + (val_frac - train_frac)
    is the validation share; (1 - val_frac) is the test share."""
    train_frac: float = 0.70
    val_frac: float = 0.90  # cumulative: train ends at train_frac, val ends at val_frac


@dataclass(frozen=True)
class SequenceConfig:
    """LSTM input windowing."""
    look_back: int = 10
    # Number of CONSECUTIVE target rows each LSTM sequence predicts (multi-output).
    # Keep at 1. For a multi-day forecast, set PipelineConfig.target_horizon, which
    # changes the target itself (an h-day return) and the walk-forward purging.
    forecast_horizon: int = 1


@dataclass(frozen=True)
class LSTMConfig:
    """Architecture and optimization hyperparameters for the primary LSTM model
    (Sequential([LSTM(64, return_sequences=True), Dropout(0.2), LSTM(32), Dense(1)])
    in the original Keras notebook)."""
    lstm1_units: int = 64
    lstm2_units: int = 32
    dropout: float = 0.2
    learning_rate: float = 0.001
    epochs: int = 50
    batch_size: int = 32
    patience: int = 10
    # Regression loss: "huber", "mse" or "mae". See models.regression_loss().
    loss: str = "huber"
    # Huber delta in RETURN units (0.01 = a 1% residual). None => 1.345 x the
    # training-target standard deviation (Huber's classic tuning constant: ~95%
    # of MSE's efficiency under normal errors). The original value, 1.0 in
    # MinMax-scaled units, was only ~0.12% in return units -- below 85% of daily
    # residuals -- so the loss behaved like MAE and pulled predictions to the median.
    huber_delta: "float | None" = None
    # Sequence-model architecture (models.build_sequence_model): "lstm" (default,
    # 64->32 two-layer LSTM), "gru" (same shape, GRU cells), "lstm_small" (one
    # 16-unit LSTM layer) or "mlp" (the flattened window through one hidden layer).
    architecture: str = "lstm"
    # Optimiser: "adam" (default; no weight decay) or "adamw" (decoupled weight decay,
    # Loshchilov & Hutter 2019). grad_clip_norm: clip the global gradient L2 norm
    # to this value before each step (None = no clipping). Gradient norms are
    # logged either way (TrainResult.history["grad_norm_*"]).
    optimizer: str = "adam"
    weight_decay: float = 0.0
    grad_clip_norm: "float | None" = None


@dataclass(frozen=True)
class GBMConfig:
    """LightGBM hyperparameters. Deliberately conservative for a small-N tabular
    problem (num_leaves well below LightGBM's default of 31, small L1/L2 penalties,
    row/column subsampling) -- chosen before looking at test-set performance, not
    tuned against it."""
    n_estimators: int = 500  # upper bound; early stopping on validation loss finds the real count
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    early_stopping_rounds: int = 30


@dataclass(frozen=True)
class BacktestConfig:
    """Economic-significance backtest settings."""
    # ONE-WAY cost in basis points per unit of position change (entering and later
    # exiting a position costs 2x this). Previously mislabelled "round-trip".
    transaction_cost_bps: float = 5.0
    annualize_days: int = 252
    ensemble_alpha: float = 0.7  # weight on the LSTM in the LR+LSTM ensemble blend


@dataclass(frozen=True)
class WalkForwardConfig:
    """Expanding-window walk-forward evaluation (see walkforward.py)."""
    first_test_year: int = 2010     # earlier years give < ~3.5 years of training data
    val_days: int = 252             # validation block: the year immediately before each test year
    min_train_days: int = 504       # skip a fold with less training history than this
    block_length: int = 20          # moving-block bootstrap block length (trading days)
    n_boot: int = 1000              # bootstrap replications


# The test window of the original 70/20/10 split. It was inspected repeatedly while
# diagnosing and fixing the pipeline (EXPERIMENTS.md E0-E9), so results on it are
# not out-of-sample in the research sense. Walk-forward reports flag and exclude it.
CONTAMINATED_WINDOW: tuple = ("2016-08-11", "2017-11-09")


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Parameters for the synthetic OHLCV fallback used when Kaggle credentials are
    unavailable. Calibrated in expectation to realistic long-run US large-cap equity
    statistics; a single random draw's realized statistics will vary around these."""
    start_date: str = "2005-01-03"
    n_days: int = 3500
    annual_drift: float = 0.09
    annual_vol: float = 0.17
    start_price: float = 100.0


FEATURE_COLUMNS: tuple = (
    "return_1d", "return_5d", "return_10d",
    # Close / SMA - 1. The original notebook used raw SMA price levels, which put
    # the test period far outside the training range; see features.engineer_features.
    "dist_sma_5", "dist_sma_10", "dist_sma_20", "dist_sma_50",
    "RSI", "vol_ratio", "bollinger_position", "true_range_pct", "volume_change",
)
# The original notebook's feature set, with raw price-level SMAs and a dollar true
# range. Kept ONLY to reproduce the original (failed) experiment as a baseline:
#   dataclasses.replace(PipelineConfig(), feature_columns=LEGACY_FEATURE_COLUMNS)
# or `scripts/run_pipeline.py --feature-set legacy`. Do not use for new work.
LEGACY_FEATURE_COLUMNS: tuple = (
    "return_1d", "return_5d", "return_10d",
    "sma_5", "sma_10", "sma_20", "sma_50",
    "RSI", "vol_ratio", "bollinger_position", "true_range", "volume_change",
)
# FEATURE_COLUMNS plus 12 further scale-free indicators (features.engineer_features,
# feature table in README.md). `--feature-set extended` in the scripts.
EXTENDED_FEATURE_COLUMNS: tuple = FEATURE_COLUMNS + (
    "atr_14_pct", "macd_pct", "macd_hist_pct", "dist_ema_20", "ret_zscore_20", "ewm_vol_20",
    "downside_vol_20", "rel_volume_20", "overnight_ret", "intraday_ret", "parkinson_vol_20",
    "rolling_vol_21",
)
TARGET_COLUMN: str = "target_col"
LABEL_COLUMN: str = "label_up"  # 1.0 if next-day return > 0, else 0.0 (classification target)
FEATURE_SCALE_RANGE: tuple = (-100, 100)  # only used when scaler == "minmax"


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level config aggregating every sub-config. Pass an instance of this to
    pipeline functions rather than reading hardcoded constants."""
    seed: int = 42
    # Forecast target (features.engineer_features): horizon in trading days and
    # kind ("simple", "log" or "drift_adjusted"). Walk-forward purge gaps, bootstrap
    # block length and Diebold-Mariano lags scale with the horizon.
    target_horizon: int = 1
    target_kind: str = "simple"
    split: SplitConfig = field(default_factory=SplitConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    gbm: GBMConfig = field(default_factory=GBMConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    synthetic: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    feature_columns: tuple = FEATURE_COLUMNS
    target_column: str = TARGET_COLUMN
    label_column: str = LABEL_COLUMN
    feature_scale_range: tuple = FEATURE_SCALE_RANGE
    # "standard" (zero mean, unit variance on TRAIN rows) or "minmax" (train
    # min/max -> feature_scale_range; the original notebook's choice). Inputs of
    # magnitude ~100 drive LSTM gate pre-activations deep into the flat parts of
    # sigmoid/tanh (see models.lstm_gate_saturation); standardised inputs do not.
    # LightGBM is invariant to either (monotone per-feature transforms), and plain
    # linear regression is equivariant to any affine rescaling.
    scaler: str = "standard"
