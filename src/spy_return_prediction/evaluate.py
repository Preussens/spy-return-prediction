"""
Evaluation utilities for the SPY next-day-return prediction pipeline.

Covers three distinct layers, deliberately kept as separate, composable
functions rather than one big "evaluate everything" call, since each answers a
different question:

  - compute_metrics(): point-forecast accuracy (RMSE, MAE, R², directional
    accuracy) -- "how close were the predictions".
  - compute_sharpe() / apply_transaction_costs(): economic significance -- "would
    acting on these predictions have made money, net of trading costs".
  - paired_mcnemar_test() / diebold_mariano_style_test(): statistical
    significance -- "is model A actually distinguishable from model B, given
    that both are scored on the same test days", as opposed to each merely
    beating a coin flip independently.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from statsmodels.stats.contingency_tables import mcnemar
import statsmodels.api as sm


def returns_to_prices(
    pred_returns_scaled: np.ndarray, target_scaler: MinMaxScaler, close_reference: list
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inverse-transforms scaled predicted returns back to real return units, then
    reconstructs the implied next-day close: close_reference[k] * (1 + return[k]),
    where close_reference[k] is the close ON THE DAY THE FORECAST IS MADE (the
    base of the forecast return; see features.create_sequences). Both inputs must
    be the same length and index-aligned. Returns (pred_prices, pred_returns).
    """
    pred_returns = target_scaler.inverse_transform(pred_returns_scaled.reshape(-1, 1)).flatten()
    if len(pred_returns) != len(close_reference):
        raise ValueError(f"length mismatch: {len(pred_returns)} returns vs {len(close_reference)} base closes")
    pred_prices = np.asarray(close_reference, dtype=float) * (1 + pred_returns)
    return pred_prices, pred_returns


def get_actual_prices(
    actual_returns_scaled: np.ndarray, target_scaler: MinMaxScaler, close_reference: list
) -> tuple[np.ndarray, np.ndarray]:
    """Same reconstruction as returns_to_prices(), applied to the true (actual)
    scaled returns. With correctly aligned base closes this recovers the true
    next-day close (up to float round-off from the scaler round trip)."""
    return returns_to_prices(actual_returns_scaled, target_scaler, close_reference)


@dataclass
class ModelMetrics:
    rmse_price: float
    mae_price: float
    rmse_return: float
    mae_return: float
    r2_return: float
    directional_accuracy: float


def compute_metrics(
    pred_returns: np.ndarray, actual_returns: np.ndarray,
    pred_prices: np.ndarray, actual_prices: np.ndarray,
) -> ModelMetrics:
    return ModelMetrics(
        rmse_price=float(np.sqrt(mean_squared_error(actual_prices, pred_prices))),
        mae_price=float(mean_absolute_error(actual_prices, pred_prices)),
        rmse_return=float(np.sqrt(mean_squared_error(actual_returns, pred_returns))),
        mae_return=float(mean_absolute_error(actual_returns, pred_returns)),
        r2_return=float(r2_score(actual_returns, pred_returns)),
        directional_accuracy=float(np.mean(np.sign(pred_returns) == np.sign(actual_returns))),
    )


@dataclass
class ReturnForecastMetrics:
    """Return-forecast quality, in return units (0.01 = 1%)."""
    rmse: float
    mae: float
    oos_r2: float          # 1 - SSE(model) / SSE(benchmark forecast); > 0 means it beat the benchmark
    ic_pearson: float      # correlation of predicted and realised returns
    ic_spearman: float     # rank correlation: does the model ORDER days correctly?
    pred_mean: float
    pred_std: float
    actual_mean: float
    actual_std: float
    bias: float            # mean(pred - actual)


def out_of_sample_r2(pred: np.ndarray, actual: np.ndarray, benchmark_pred: np.ndarray) -> float:
    """
    Campbell-Thompson out-of-sample R^2: 1 - sum((actual - pred)^2) / sum((actual - benchmark)^2).

    The benchmark must be a forecast that was AVAILABLE AT PREDICTION TIME, e.g.
    the historical mean return up to the forecast date. sklearn's r2_score instead
    uses the test-period mean of `actual` as its benchmark -- information nobody
    had in advance -- which makes it a harder and less interpretable bar: a model
    predicting the true historical mean scores below 0 there whenever the test
    period's average differs from history.
    """
    actual = np.asarray(actual, dtype=float)
    sse_model = np.sum((actual - np.asarray(pred, dtype=float)) ** 2)
    sse_bench = np.sum((actual - np.asarray(benchmark_pred, dtype=float)) ** 2)
    return float(1.0 - sse_model / sse_bench)


def compute_return_forecast_metrics(
    pred_returns: np.ndarray, actual_returns: np.ndarray, benchmark_returns: np.ndarray
) -> ReturnForecastMetrics:
    from scipy.stats import pearsonr, spearmanr

    pred = np.asarray(pred_returns, dtype=float)
    actual = np.asarray(actual_returns, dtype=float)
    constant = np.allclose(pred, pred[0])  # correlation is undefined for a constant forecast
    return ReturnForecastMetrics(
        rmse=float(np.sqrt(np.mean((pred - actual) ** 2))),
        mae=float(np.mean(np.abs(pred - actual))),
        oos_r2=out_of_sample_r2(pred, actual, benchmark_returns),
        ic_pearson=float("nan") if constant else float(pearsonr(pred, actual)[0]),
        ic_spearman=float("nan") if constant else float(spearmanr(pred, actual)[0]),
        pred_mean=float(pred.mean()), pred_std=float(pred.std()),
        actual_mean=float(actual.mean()), actual_std=float(actual.std()),
        bias=float(np.mean(pred - actual)),
    )


@dataclass
class ProbabilityMetrics:
    """Quality of P(up) forecasts as probabilities (not just as rankings)."""
    log_loss: float
    brier: float
    mean_predicted: float   # compare with the actual up-rate: a gap means miscalibration
    pr_auc: float           # average precision for the "up" class


def compute_probability_metrics(proba_up: np.ndarray, actual_up: np.ndarray) -> ProbabilityMetrics:
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

    p = np.clip(np.asarray(proba_up, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(actual_up).astype(int)
    return ProbabilityMetrics(
        log_loss=float(log_loss(y, p, labels=[0, 1])),
        brier=float(brier_score_loss(y, p)),
        mean_predicted=float(p.mean()),
        pr_auc=float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
    )


@dataclass
class DirectionMetrics:
    """Up/down metrics that, unlike plain directional accuracy, a constant
    "always up" predictor cannot score well on."""
    accuracy: float
    balanced_accuracy: float  # mean of up-day recall and down-day recall; constant predictor => 0.5
    auc: float                # threshold-free ranking quality; NaN if no scores were given
    frac_predicted_up: float  # share of days the model calls "up" -- near 1.0 means it collapsed to "always up"
    base_rate_up: float       # share of days actually up: the accuracy of "always up"
    precision_up: float       # of the days called "up", the share that were up (NaN if none called up)
    recall_up: float          # of the up days, the share called "up"
    recall_down: float        # of the down days, the share called "down"
    f1_up: float


def compute_direction_metrics(
    pred_up: np.ndarray, actual_up: np.ndarray, scores: "np.ndarray | None" = None
) -> DirectionMetrics:
    """pred_up / actual_up are boolean (or 0/1) arrays; scores, if given, are the
    model's continuous up-scores (probabilities or predicted returns) used for AUC."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    pred_up = np.asarray(pred_up).astype(bool)
    actual_up = np.asarray(actual_up).astype(bool)
    auc = float("nan")
    if scores is not None and len(np.unique(actual_up)) == 2:
        auc = float(roc_auc_score(actual_up, scores))
    tp = int(np.sum(pred_up & actual_up))
    precision = tp / pred_up.sum() if pred_up.any() else float("nan")
    recall = tp / actual_up.sum() if actual_up.any() else float("nan")
    recall_down = np.sum(~pred_up & ~actual_up) / np.sum(~actual_up) if (~actual_up).any() else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0 else float("nan"))
    return DirectionMetrics(
        accuracy=float(np.mean(pred_up == actual_up)),
        balanced_accuracy=float(balanced_accuracy_score(actual_up, pred_up)),
        auc=auc,
        frac_predicted_up=float(pred_up.mean()),
        base_rate_up=float(actual_up.mean()),
        precision_up=float(precision), recall_up=float(recall),
        recall_down=float(recall_down), f1_up=float(f1),
    )


def choose_threshold(val_scores: np.ndarray, val_actual_up: np.ndarray, n_candidates: int = 99) -> float:
    """
    Picks the decision threshold on VALIDATION scores that maximizes balanced
    accuracy -- never on test data. Candidates are quantiles of the validation
    scores, so the search adapts to however the model's scores are distributed
    (a class-weighted classifier's probabilities need not centre on 0.5).
    """
    from sklearn.metrics import balanced_accuracy_score

    val_scores = np.asarray(val_scores, dtype=float).ravel()
    val_actual_up = np.asarray(val_actual_up).astype(bool).ravel()
    candidates = np.unique(np.quantile(val_scores, np.linspace(0.01, 0.99, n_candidates)))
    best = max(candidates, key=lambda t: balanced_accuracy_score(val_actual_up, val_scores > t))
    return float(best)


def moving_block_bootstrap_indices(n: int, block_length: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """
    (n_boot, n) array of resampled row indices. Each replicate is built by
    concatenating blocks of `block_length` CONSECUTIVE rows starting at uniformly
    random positions, then trimming to n. Resampling blocks instead of single days
    preserves short-range dependence (volatility clustering, autocorrelated
    forecast errors) inside each block; an i.i.d. bootstrap would ignore it and
    produce intervals that are too narrow.
    """
    if block_length < 1 or block_length > n:
        raise ValueError(f"block_length must be in [1, n={n}], got {block_length}")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_length)[None, None, :]).reshape(n_boot, -1)
    return idx[:, :n]


def bootstrap_ci(statistic, n: int, block_length: int, n_boot: int, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile confidence interval of statistic(idx) over moving-block resamples.
    `statistic` takes an index array and returns a float (NaNs are dropped)."""
    idx = moving_block_bootstrap_indices(n, block_length, n_boot, seed)
    stats = np.array([statistic(i) for i in idx], dtype=float)
    stats = stats[np.isfinite(stats)]
    alpha = (1 - level) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def compute_sharpe(strategy_returns: np.ndarray, annualize: int = 252) -> float:
    strategy_returns = np.asarray(strategy_returns, dtype=float)
    if strategy_returns.std() == 0:
        return 0.0
    return float((strategy_returns.mean() / strategy_returns.std()) * np.sqrt(annualize))


def apply_transaction_costs(
    strategy_returns: np.ndarray, positions: np.ndarray, cost_bps: float
) -> tuple[np.ndarray, int]:
    """
    Charges cost_bps (ONE-WAY, in basis points, per unit of position change) on
    every day the position changes from the previous day's (the very first day
    counts as one trade -- the initial entry -- since positions are diffed against
    an implicit 0.0 starting position); a full round trip therefore costs
    2 * cost_bps. Returns (net_returns, n_trades). For full portfolio accounting
    (borrow, cash, execution timing, metrics) use backtest.simulate().
    """
    positions = np.asarray(positions, dtype=float)
    position_changes = np.abs(np.diff(positions, prepend=0.0))
    costs = position_changes * (cost_bps / 10_000)
    net_returns = np.asarray(strategy_returns, dtype=float) - costs
    n_trades = int(np.sum(position_changes > 0))
    return net_returns, n_trades


@dataclass
class McNemarResult:
    statistic: float
    pvalue: float
    a_right_b_wrong: int
    b_right_a_wrong: int
    both_right: int
    both_wrong: int

    @property
    def significant_at_5pct(self) -> bool:
        return self.pvalue < 0.05


def paired_mcnemar_test(
    pred_returns_a: np.ndarray, pred_returns_b: np.ndarray, actual_returns: np.ndarray
) -> McNemarResult:
    """
    Tests whether model A and model B have significantly different DIRECTIONAL
    (sign) accuracy on the same test days, using only the days where they
    disagreed -- the correct paired test for "is model A's hit rate really
    different from model B's", as opposed to comparing each model's accuracy to
    50% independently, which discards the pairing information.
    """
    correct_a = np.sign(pred_returns_a) == np.sign(actual_returns)
    correct_b = np.sign(pred_returns_b) == np.sign(actual_returns)

    both_right = int(np.sum(correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))
    a_right_b_wrong = int(np.sum(correct_a & ~correct_b))
    a_wrong_b_right = int(np.sum(~correct_a & correct_b))

    if a_right_b_wrong + a_wrong_b_right == 0:
        # The models never disagree, so there is no evidence of any difference.
        # statsmodels' continuity-corrected statistic is (|0| - 1)^2 / 0 = inf
        # here, which would report p = 0 -- "maximally significant" -- for two
        # identical predictors.
        statistic, pvalue = 0.0, 1.0
    else:
        table = [[both_right, a_right_b_wrong], [a_wrong_b_right, both_wrong]]
        result = mcnemar(table, exact=False, correction=True)
        statistic, pvalue = float(result.statistic), float(result.pvalue)

    return McNemarResult(
        statistic=statistic, pvalue=pvalue,
        a_right_b_wrong=a_right_b_wrong, b_right_a_wrong=a_wrong_b_right,
        both_right=both_right, both_wrong=both_wrong,
    )


@dataclass
class DieboldMarianoResult:
    statistic: float
    pvalue: float
    mean_loss_differential: float  # negative => model A has lower average squared error than B

    @property
    def significant_at_5pct(self) -> bool:
        return self.pvalue < 0.05


def diebold_mariano_style_test(
    pred_returns_a: np.ndarray, pred_returns_b: np.ndarray, actual_returns: np.ndarray, maxlags: int = 5
) -> DieboldMarianoResult:
    """
    Tests whether model A and model B have significantly different POINT-FORECAST
    accuracy (squared error) on the same test days, using a HAC (Newey-West)
    robust standard error on the day-by-day loss differential rather than an
    ordinary t-test -- forecast errors on adjacent trading days are typically
    autocorrelated, so an ordinary t-test would understate the true uncertainty.
    """
    loss_a = (np.asarray(pred_returns_a) - np.asarray(actual_returns)) ** 2
    loss_b = (np.asarray(pred_returns_b) - np.asarray(actual_returns)) ** 2
    loss_diff = loss_a - loss_b

    X = np.ones((len(loss_diff), 1))
    dm_model = sm.OLS(loss_diff, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

    return DieboldMarianoResult(
        statistic=float(dm_model.tvalues[0]),
        pvalue=float(dm_model.pvalues[0]),
        mean_loss_differential=float(loss_diff.mean()),
    )
