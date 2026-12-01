"""
Fit every model and baseline on ONE chronological train/val/test split and return
their test-period predictions, aligned day by day.

This is the unit of work that both scripts/run_pipeline.py (one split) and the
walk-forward evaluation (one call per fold) are built from, so every model is
trained and scored under exactly the same rules:

Timing (see features.create_sequences): a prediction for test row i is made at the
close of day i, from information up to and including day i, for the return from
Close[i] to Close[i+1].

Fitting rules:
  - scalers: fit on train rows only (features.scale_features);
  - hyperparameters (ridge alpha, logistic C, tree count, LSTM epoch) and
    classification thresholds: chosen on validation rows only;
  - test rows: used only to produce the returned predictions.
  - LightGBM is refit on train+val at the validation-chosen tree count (as before);
    the linear models and the LSTM are not refit. This asymmetry is inherited and
    documented rather than hidden; it slightly favours LightGBM (more data).

Nothing here computes a metric -- see evaluate.py -- so the same predictions can be
scored, compared and backtested in different ways without retraining.
"""

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from .config import PipelineConfig
from .evaluate import choose_threshold
from .features import create_sequences, scale_features, with_lookback_context
from .models import (
    SEQUENCE_MODEL_NAMES,
    build_sequence_model,
    direction_loss,
    fit_lightgbm,
    fit_lightgbm_classifier,
    fit_linear_regression,
    fit_logistic,
    fit_ridge,
    lstm_gate_saturation,
    predict_lightgbm,
    predict_lightgbm_proba,
    predict_lstm,
    predict_lstm_proba,
    regression_loss,
    target_scale_factor,
    train_lstm,
)

ROLLING_MEAN_WINDOW = 252  # one trading year


@dataclass
class SplitPredictions:
    """Test-period predictions from every model, one entry per test row."""
    dates: list
    actual_returns: np.ndarray          # realised Close[i] -> Close[i+1] return
    actual_up: np.ndarray               # bool, actual_returns > 0
    base_close: np.ndarray              # Close[i]
    returns: dict = field(default_factory=dict)     # name -> predicted return (return units)
    proba: dict = field(default_factory=dict)       # name -> P(up)
    thresholds: dict = field(default_factory=dict)  # name -> P(up) cut-off ("up" if proba > t)
    benchmark_name: str = "Historical mean (expanding)"
    info: dict = field(default_factory=dict)        # diagnostics: trees, epochs, saturation, ...

    @property
    def benchmark_returns(self) -> np.ndarray:
        return self.returns[self.benchmark_name]

    def calls(self) -> dict:
        """name -> (predicted up?, continuous score for AUC or None). Regression
        models call "up" when the predicted RETURN is > 0; classifiers when
        P(up) exceeds their validation-chosen threshold."""
        out = {"Always up": (np.ones_like(self.actual_up, dtype=bool), None)}
        for name, r in self.returns.items():
            out[name] = (r > 0, None if np.allclose(r, r[0]) else r)
        for name, p in self.proba.items():
            out[name] = (p > self.thresholds[name], None if np.allclose(p, p[0]) else p)
        return out


def _lstm_regressor_and_classifier(cfg, train_s, val_s, test_s, train, target_scaler, info):
    cfg_label = dataclasses.replace(cfg, target_column=cfg.label_column)
    seq = {
        "train": train_s,
        "val": with_lookback_context(train_s, val_s, cfg),
        "test": with_lookback_context(val_s, test_s, cfg),
    }
    X = {k: create_sequences(d, cfg)[0] for k, d in seq.items()}
    y = {k: create_sequences(d, cfg)[1] for k, d in seq.items()}
    ylab = {k: create_sequences(d, cfg_label)[1] for k, d in seq.items()}
    n_features = len(cfg.feature_columns)

    # Regressor
    torch.manual_seed(cfg.seed)  # seed BEFORE constructing the model; see train_lstm docstring
    reg = build_sequence_model(n_features, cfg.lstm, cfg.sequence.look_back)
    info["lstm_saturation_at_init"] = lstm_gate_saturation(reg, X["test"])
    criterion = regression_loss(cfg.lstm, target_scale_factor(target_scaler), train[cfg.target_column].to_numpy())
    result = train_lstm(reg, X["train"], y["train"], X["val"], y["val"], cfg.lstm, seed=cfg.seed, criterion=criterion)
    info["lstm_epochs"] = len(result.history["loss"])
    info["lstm_best_epoch"] = int(np.argmin(result.history["val_loss"])) + 1
    info["lstm_saturation_trained"] = lstm_gate_saturation(reg, X["test"])
    info["lstm_grad_norm_max"] = float(max(result.history["grad_norm_max"]))
    if cfg.lstm.loss == "huber":
        info["lstm_huber_delta_scaled"] = float(criterion.delta)
    pred_scaled = predict_lstm(reg, X["test"])

    # Classifier: same architecture, class-balanced BCE on the 0/1 label
    torch.manual_seed(cfg.seed)
    clf = build_sequence_model(n_features, cfg.lstm, cfg.sequence.look_back)
    clf_result = train_lstm(clf, X["train"], ylab["train"], X["val"], ylab["val"], cfg.lstm,
                            seed=cfg.seed, criterion=direction_loss(ylab["train"]))
    info["lstm_clf_epochs"] = len(clf_result.history["loss"])
    threshold = choose_threshold(predict_lstm_proba(clf, X["val"]), ylab["val"])
    return pred_scaled, predict_lstm_proba(clf, X["test"]), threshold


def fit_and_predict(featured: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame,
                    test: pd.DataFrame, cfg: PipelineConfig) -> SplitPredictions:
    """
    `featured` is the full engineer_features() frame the splits were cut from; it
    is used only for point-in-time history baselines (expanding/rolling statistics
    of returns already realised by each test day's close).
    """
    train_s, val_s, test_s, _, target_scaler = scale_features(train, val, test, cfg)
    feats, tgt, lab = list(cfg.feature_columns), cfg.target_column, cfg.label_column
    Xtr, Xva, Xte = train_s[feats].values, val_s[feats].values, test_s[feats].values
    ytr_s, yva_s = train_s[tgt].values, val_s[tgt].values     # scaled targets
    ltr, lva = train[lab].values.astype(int), val[lab].values.astype(int)

    def unscale(pred_scaled):
        return target_scaler.inverse_transform(np.asarray(pred_scaled).reshape(-1, 1)).ravel()

    out = SplitPredictions(
        dates=test["Date"].to_list(),
        actual_returns=test[tgt].to_numpy(dtype=float),
        actual_up=test[lab].to_numpy().astype(bool),
        base_close=test["Close"].to_numpy(dtype=float),
    )

    # ---- point-in-time statistical baselines --------------------------------
    # target_realized at row j is the value of the target variable whose window
    # ENDED at day j (for the default 1-day simple target: return_1d, the
    # Close[j-1] -> Close[j] return), so statistics of it up to and including row
    # i are known when the forecast for row i is made.
    hist = featured.set_index("Date")["target_realized"]
    at_test = lambda s: s.reindex(test["Date"]).to_numpy(dtype=float)  # noqa: E731
    out.returns["Zero"] = np.zeros(len(test))
    out.returns["Historical mean (expanding)"] = at_test(hist.expanding().mean())
    out.returns["Historical median (expanding)"] = at_test(hist.expanding().median())
    out.returns[f"Rolling mean ({ROLLING_MEAN_WINDOW}d)"] = at_test(hist.rolling(ROLLING_MEAN_WINDOW).mean())
    out.returns["Naive persistence"] = test["target_realized"].to_numpy(dtype=float)

    # ---- linear models -------------------------------------------------------
    out.returns["Linear Regression"] = unscale(fit_linear_regression(Xtr, ytr_s).predict(Xte))
    ridge, alpha = fit_ridge(Xtr, ytr_s, Xva, yva_s)
    out.returns["Ridge"] = unscale(ridge.predict(Xte))
    out.info["ridge_alpha"] = alpha

    # ---- LightGBM regressor ---------------------------------------------------
    _, gbm, gbm_iter = fit_lightgbm(Xtr, ytr_s, Xva, yva_s, cfg.gbm, cfg.seed)
    out.returns["LightGBM"] = unscale(predict_lightgbm(gbm, Xte))
    out.info["lgbm_trees"] = gbm_iter

    # ---- LSTM regressor + classifier ------------------------------------------
    lstm_scaled, lstm_clf_proba, lstm_clf_t = _lstm_regressor_and_classifier(
        cfg, train_s, val_s, test_s, train, target_scaler, out.info)
    seq = SEQUENCE_MODEL_NAMES[cfg.lstm.architecture]  # "LSTM" for the default architecture
    out.returns[seq] = unscale(lstm_scaled)
    alpha_ens = cfg.backtest.ensemble_alpha
    out.returns[f"Ensemble ({alpha_ens:.1f} {seq}/{1 - alpha_ens:.1f} LR)"] = (
        alpha_ens * out.returns[seq] + (1 - alpha_ens) * out.returns["Linear Regression"])

    # ---- classifiers ------------------------------------------------------------
    prior = float(ltr.mean())
    out.proba["Class prior"] = np.full(len(test), prior)
    out.thresholds["Class prior"] = 0.5  # a constant probability: "up" iff the prior exceeds 1/2

    for balanced in (False, True):
        tag = "balanced" if balanced else "unweighted"
        logit, c = fit_logistic(Xtr, ltr, Xva, lva, balanced=balanced)
        name = f"Logistic ({tag})"
        out.proba[name] = logit.predict_proba(Xte)[:, 1]
        out.thresholds[name] = choose_threshold(logit.predict_proba(Xva)[:, 1], lva)
        out.info[f"logistic_{tag}_C"] = c

        gbm_val, gbm_clf, it = fit_lightgbm_classifier(Xtr, ltr, Xva, lva, cfg.gbm, cfg.seed, balanced=balanced)
        name = f"LightGBM clf ({tag})"
        out.proba[name] = predict_lightgbm_proba(gbm_clf, Xte)
        out.thresholds[name] = choose_threshold(predict_lightgbm_proba(gbm_val, Xva), lva)
        out.info[f"lgbm_clf_{tag}_trees"] = it

    out.proba[f"{seq} clf (balanced)"] = lstm_clf_proba
    out.thresholds[f"{seq} clf (balanced)"] = lstm_clf_t

    for name, r in out.returns.items():
        if not np.all(np.isfinite(r)):
            raise ValueError(f"{name}: non-finite predictions (insufficient history for a rolling baseline?)")
    return out
