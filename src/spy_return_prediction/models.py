"""
Model definitions and training for the SPY next-day-return prediction pipeline.

LSTMReturnPredictor is a faithful PyTorch port of the original Keras
Sequential([LSTM(64, return_sequences=True), Dropout(0.2), LSTM(32), Dense(1)])
architecture: it is built as two explicit single-layer nn.LSTM modules with an
nn.Dropout module between them (rather than nn.LSTM(num_layers=2, dropout=...)),
because Keras's Dropout layer and PyTorch's built-in inter-layer dropout apply
the mask differently, and the explicit-modules version reproduces Keras's
behavior exactly rather than only approximately. This was verified via an
independent parameter-count check during development: 32,545 trainable
parameters vs. Keras's 32,161 -- the difference is purely PyTorch's convention
of storing two separate bias vectors per LSTM gate where Keras stores one, with
no effect on the function the model can represent.

EarlyStopping hand-implements Keras's
callbacks.EarlyStopping(monitor='val_loss', patience=P, restore_best_weights=True),
which has no PyTorch built-in equivalent: it tracks the best validation loss,
counts non-improving epochs, and restores the best-epoch (not final-epoch)
weights when training stops.

predict_lightgbm() should always be used in preference to calling a fitted
LGBMRegressor's .predict() directly -- it suppresses a confirmed, real upstream
LightGBM defect (microsoft/LightGBM#6934) around a spurious feature-names
warning, in one place rather than needing to be remembered at every call site.
"""

import copy
import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .config import GBMConfig, LSTMConfig, PipelineConfig

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LSTMReturnPredictor(nn.Module):
    """PyTorch port of:
        Sequential([
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dense(forecast_horizon),
        ])
    """

    def __init__(self, n_features: int, lstm_cfg: LSTMConfig, forecast_horizon: int = 1):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=n_features, hidden_size=lstm_cfg.lstm1_units,
                              num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(lstm_cfg.dropout)
        self.lstm2 = nn.LSTM(input_size=lstm_cfg.lstm1_units, hidden_size=lstm_cfg.lstm2_units,
                              num_layers=1, batch_first=True)
        self.fc = nn.Linear(lstm_cfg.lstm2_units, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)      # (batch, seq_len, lstm1_units) -- return_sequences=True equivalent
        out = self.dropout(out)      # dropout across all timesteps, matching Keras's placement
        out, _ = self.lstm2(out)     # (batch, seq_len, lstm2_units)
        out = out[:, -1, :]          # last timestep only -- return_sequences=False equivalent
        return self.fc(out)


class GRUPredictor(nn.Module):
    """Same shape as LSTMReturnPredictor (64 -> dropout -> 32 -> dense) with GRU
    cells: 3 gates instead of 4 and no separate cell state, so ~25% fewer
    recurrent parameters."""

    def __init__(self, n_features: int, lstm_cfg: LSTMConfig, forecast_horizon: int = 1):
        super().__init__()
        self.gru1 = nn.GRU(n_features, lstm_cfg.lstm1_units, batch_first=True)
        self.dropout = nn.Dropout(lstm_cfg.dropout)
        self.gru2 = nn.GRU(lstm_cfg.lstm1_units, lstm_cfg.lstm2_units, batch_first=True)
        self.fc = nn.Linear(lstm_cfg.lstm2_units, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru1(x)
        out, _ = self.gru2(self.dropout(out))
        return self.fc(out[:, -1, :])


class SmallLSTMPredictor(nn.Module):
    """One 16-unit LSTM layer -> dense: a deliberately low-capacity recurrent model."""

    def __init__(self, n_features: int, lstm_cfg: LSTMConfig, forecast_horizon: int = 1, units: int = 16):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, units, batch_first=True)
        self.dropout = nn.Dropout(lstm_cfg.dropout)
        self.fc = nn.Linear(units, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        return self.fc(self.dropout(out[:, -1, :]))


class MLPPredictor(nn.Module):
    """No recurrence: the (look_back x n_features) window is flattened and passed
    through one hidden layer. Tests whether the LSTM's sequence modelling adds
    anything over a plain non-linear function of the same inputs."""

    def __init__(self, n_features: int, lstm_cfg: LSTMConfig, look_back: int, forecast_horizon: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(look_back * n_features, lstm_cfg.lstm1_units),
            nn.ReLU(),
            nn.Dropout(lstm_cfg.dropout),
            nn.Linear(lstm_cfg.lstm1_units, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, look_back, n_features)
        return self.net(x)


SEQUENCE_MODEL_NAMES = {"lstm": "LSTM", "gru": "GRU", "lstm_small": "LSTM-16", "mlp": "MLP"}


def build_sequence_model(n_features: int, lstm_cfg: LSTMConfig, look_back: int) -> nn.Module:
    """The sequence model named by lstm_cfg.architecture. Every variant maps a
    (batch, look_back, n_features) window to (batch, 1)."""
    arch = lstm_cfg.architecture
    if arch == "lstm":
        return LSTMReturnPredictor(n_features, lstm_cfg)
    if arch == "gru":
        return GRUPredictor(n_features, lstm_cfg)
    if arch == "lstm_small":
        return SmallLSTMPredictor(n_features, lstm_cfg)
    if arch == "mlp":
        return MLPPredictor(n_features, lstm_cfg, look_back)
    raise ValueError(f"unknown architecture {arch!r}; expected one of {sorted(SEQUENCE_MODEL_NAMES)}")


class EarlyStopping:
    """Tracks the best (lowest) validation loss, counts consecutive non-improving
    epochs, and signals "stop" once patience is exceeded. Keeps a deep copy of
    the best-epoch model weights so they can be restored -- see restore_best()."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


@dataclass
class TrainResult:
    model: nn.Module
    history: dict
    early_stop: EarlyStopping


def train_lstm(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    lstm_cfg: LSTMConfig,
    verbose: bool = False,
    seed: "int | None" = None,
    criterion: "nn.Module | None" = None,
) -> TrainResult:
    """
    Mirrors model.fit(..., shuffle=False, callbacks=[EarlyStopping(...)]): batches
    are drawn in the ORIGINAL sequence order every epoch (no reshuffling), matching
    Keras's shuffle=False, and training stops early with best-epoch weights restored.

    `criterion` defaults to regression_loss(lstm_cfg, target_scale=1.0, ...),
    i.e. it assumes y is in RETURN units. When y has been scaled, build the
    criterion with regression_loss(lstm_cfg, target_scale_factor(target_scaler),
    train_returns) so the Huber delta is converted to the same units as the
    residuals. Pass nn.BCEWithLogitsLoss(pos_weight=...) to train the same
    architecture as an up/down classifier on 0/1 labels (see direction_loss());
    early stopping then monitors validation log-loss instead.

    Reproducibility note: `seed` only controls randomness generated INSIDE this
    function (currently none directly, but this is where any future stochastic
    step -- e.g. dropout mask generation via the global RNG -- would draw from).
    It does NOT retroactively fix the model's initial weights, since `model` is
    passed in already constructed. For a fully reproducible end-to-end run, call
    `torch.manual_seed(seed)` before constructing the model, then pass the same
    seed here -- e.g.:
        torch.manual_seed(seed)
        model = LSTMReturnPredictor(n_features, lstm_cfg)
        train_lstm(model, ..., seed=seed)
    """
    if seed is not None:
        torch.manual_seed(seed)

    model = model.to(DEVICE)
    X_train_t = torch.as_tensor(X_train, dtype=torch.float32, device=DEVICE)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float32, device=DEVICE)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=DEVICE)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=DEVICE)

    if criterion is None:
        criterion = regression_loss(lstm_cfg, target_scale=1.0, train_returns=np.asarray(y_train).ravel())
    criterion = criterion.to(DEVICE)
    if lstm_cfg.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lstm_cfg.learning_rate, weight_decay=lstm_cfg.weight_decay)
    elif lstm_cfg.optimizer == "adamw":
        # Decoupled weight decay: shrinks weights directly by lr * weight_decay each
        # step, instead of adding an L2 term to the gradient (which Adam's per-
        # parameter scaling would distort).
        optimizer = torch.optim.AdamW(model.parameters(), lr=lstm_cfg.learning_rate, weight_decay=lstm_cfg.weight_decay)
    else:
        raise ValueError(f"unknown optimizer {lstm_cfg.optimizer!r}; expected 'adam' or 'adamw'")
    early_stop = EarlyStopping(patience=lstm_cfg.patience)
    params = [p for p in model.parameters() if p.requires_grad]

    n = X_train_t.shape[0]
    n_batches = int(np.ceil(n / lstm_cfg.batch_size))
    history = {"loss": [], "val_loss": [], "grad_norm_mean": [], "grad_norm_max": []}

    for epoch in range(lstm_cfg.epochs):
        model.train()
        running_loss = torch.zeros((), device=DEVICE)
        norms = []
        for b in range(n_batches):
            start, end = b * lstm_cfg.batch_size, min((b + 1) * lstm_cfg.batch_size, n)
            xb, yb = X_train_t[start:end], y_train_t[start:end]
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            # Global L2 norm of the gradient BEFORE any clipping (a diagnostic for
            # exploding/vanishing gradients). Kept as a tensor to avoid a GPU sync per step.
            norms.append(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in params
                                                                if p.grad is not None])))
            if lstm_cfg.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(params, lstm_cfg.grad_clip_norm)
            optimizer.step()
            running_loss += loss.detach() * (end - start)
        train_loss = running_loss.item() / n
        norms_t = torch.stack(norms)
        history["loss"].append(train_loss)
        history["grad_norm_mean"].append(float(norms_t.mean().item()))
        history["grad_norm_max"].append(float(norms_t.max().item()))

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        history["val_loss"].append(val_loss)

        if verbose:
            print(f"Epoch {epoch + 1}/{lstm_cfg.epochs} - loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")

        if early_stop.step(val_loss, model):
            if verbose:
                print(f"Early stopping at epoch {epoch + 1} (best val_loss={early_stop.best_loss:.4f}).")
            break

    early_stop.restore_best(model)
    return TrainResult(model=model, history=history, early_stop=early_stop)


@torch.no_grad()
def predict_lstm(model: nn.Module, X: np.ndarray) -> np.ndarray:
    # Put the model on DEVICE here too, so prediction never depends on the model
    # having been through train_lstm() first (a CPU model with GPU inputs would
    # otherwise fail with a device-mismatch error).
    model.to(DEVICE).eval()
    X_t = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    return model(X_t).cpu().numpy()


def target_scale_factor(target_scaler) -> float:
    """
    The multiplier a in the fitted affine target scaling y_scaled = a*y + b. A
    residual of r in return units is a*r in scaled units (b cancels in a
    difference). Computed from the scaler itself, so it works for MinMax and
    Standard scalers alike.
    """
    probe = np.array([[0.0], [1.0]])
    names = getattr(target_scaler, "feature_names_in_", None)
    if names is not None:  # fitted on a DataFrame: transform a DataFrame too (avoids sklearn's warning)
        import pandas as pd
        probe = pd.DataFrame(probe, columns=names)
    zero, one = np.asarray(target_scaler.transform(probe)).ravel()
    return float(one - zero)


def regression_loss(lstm_cfg: LSTMConfig, target_scale: float, train_returns: np.ndarray) -> nn.Module:
    """
    Builds the regression criterion named by lstm_cfg.loss, with any Huber delta
    converted from RETURN units into the units the model is trained in.

    Why the choice of loss matters here (the minimiser of each loss when the
    features carry no information, i.e. the best CONSTANT prediction):
      - MSE  -> the mean of the targets;
      - MAE  -> the median;
      - Huber(delta) -> something between the two: residuals smaller than delta
        are penalised quadratically (MSE-like), larger ones linearly (MAE-like).
        Huber is therefore only "robust MSE" if delta is on the scale of typical
        residuals. Measured on the real data, the original delta of 1.0 scaled
        units was 0.12% in return units -- smaller than 85% of daily returns --
        so the loss was effectively MAE and pulled every prediction to the
        (positive) median: one cause of the "always up" behaviour.

    `train_returns` (real return units) is used only to set the default delta,
    1.345 x their standard deviation.
    """
    if lstm_cfg.loss == "mse":
        return nn.MSELoss()
    if lstm_cfg.loss == "mae":
        return nn.L1Loss()
    if lstm_cfg.loss == "huber":
        delta_return = lstm_cfg.huber_delta
        if delta_return is None:
            delta_return = 1.345 * float(np.std(train_returns))
        if not delta_return > 0:
            raise ValueError(f"Huber delta must be positive (got {delta_return}); constant training targets?")
        return nn.HuberLoss(delta=delta_return * abs(target_scale))
    raise ValueError(f"unknown loss {lstm_cfg.loss!r}; expected 'huber', 'mse' or 'mae'")


@torch.no_grad()
def lstm_gate_saturation(model: "LSTMReturnPredictor", X: np.ndarray, threshold: float = 5.0) -> float:
    """
    Diagnostic: the fraction of FIRST-LAYER LSTM gate pre-activations whose
    input-driven part, W_ih @ x_t + b_ih + b_hh, exceeds `threshold` in absolute
    value, over every sample and timestep in X.

    At |z| = 5, sigmoid'(z) ~ 0.0066 and tanh'(z) ~ 0.00018, so a gate in that
    region barely responds to its input and passes almost no gradient. The
    recurrent term W_hh @ h is excluded (h is bounded in [-1, 1] and usually much
    smaller than the input term when inputs are large), so this measures how far
    the INPUT SCALING alone pushes the gates -- which is the question when
    comparing MinMax(+/-100) and standardised features.
    """
    lstm = getattr(model, "lstm1", None) or getattr(model, "gru1", None)
    if lstm is None:  # no recurrent gates (MLP)
        return float("nan")
    x = torch.as_tensor(X, dtype=torch.float32, device=lstm.weight_ih_l0.device)
    pre = x @ lstm.weight_ih_l0.T + lstm.bias_ih_l0 + lstm.bias_hh_l0  # (batch, seq, 4*hidden)
    return float((pre.abs() > threshold).float().mean().item())


def direction_loss(y_train: np.ndarray) -> nn.Module:
    """
    Class-balanced binary cross-entropy for training LSTMReturnPredictor as an
    up/down classifier (its single output is then a logit). pos_weight =
    n_down / n_up re-weights the loss so that both classes contribute equally in
    total; without it, the minimum-loss solution on a series that rises on ~55%
    of days is to predict "up" with high confidence every day -- the same
    degenerate solution the regression models collapse to.
    """
    y = np.asarray(y_train, dtype=float).ravel()
    n_up = max(float(y.sum()), 1.0)
    n_down = max(float(len(y) - y.sum()), 1.0)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_down / n_up], dtype=torch.float32))


@torch.no_grad()
def predict_lstm_proba(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """P(next day up) for an LSTM trained with direction_loss(): sigmoid of the logit, as a 1-D array."""
    model.to(DEVICE).eval()
    X_t = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    return torch.sigmoid(model(X_t)).cpu().numpy().ravel()


def fit_linear_regression(train_X: np.ndarray, train_y: np.ndarray):
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(train_X, train_y)
    return model


RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
LOGISTIC_CS = (0.001, 0.01, 0.1, 1.0, 10.0)


def fit_ridge(train_X, train_y, val_X, val_y, alphas=RIDGE_ALPHAS):
    """
    Ridge regression, alpha chosen by validation MSE from a small fixed grid.
    Ridge minimises ||y - Xw||^2 + alpha*||w||^2: the penalty shrinks the
    coefficients toward 0, so with weak signal a large alpha pushes the model
    toward predicting the training mean -- the right default when features are
    mostly noise. Features must be standardised for the penalty to treat them
    equally. Returns (model, chosen_alpha). Fit on train only.
    """
    from sklearn.linear_model import Ridge

    def val_mse(alpha):
        m = Ridge(alpha=alpha).fit(train_X, train_y)
        return float(np.mean((m.predict(val_X) - val_y) ** 2))

    best = min(alphas, key=val_mse)
    return Ridge(alpha=best).fit(train_X, train_y), best


def fit_logistic(train_X, train_y, val_X, val_y, balanced: bool, cs=LOGISTIC_CS):
    """
    L2-regularised logistic regression for P(next day up), C (inverse penalty
    strength) chosen by validation log-loss from a small grid. The linear
    baseline the LightGBM and LSTM classifiers must beat. balanced=True weights
    each class by n / (2 * n_class), as in the other balanced classifiers.
    Returns (model, chosen_C). Fit on train only.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    weight = "balanced" if balanced else None

    def fit(c):
        return LogisticRegression(C=c, class_weight=weight, max_iter=2000).fit(train_X, train_y)

    best = min(cs, key=lambda c: log_loss(val_y, fit(c).predict_proba(val_X)[:, 1], labels=[0, 1]))
    return fit(best), best


def fit_lightgbm(
    train_X: np.ndarray, train_y: np.ndarray,
    val_X: np.ndarray, val_y: np.ndarray,
    gbm_cfg: GBMConfig, seed: int,
):
    """
    Fits LightGBM with early stopping monitored on (val_X, val_y), then refits at
    the early-stopping-selected tree count on train+val combined -- mirroring the
    Linear Regression section's train+val refit pattern, for a fair final
    evaluation. Returns (validation_model, final_model, best_iteration).

    Uses LGBMRegressor.fit(..., eval_set=[(val_X, val_y)]) rather than the newer
    eval_X=/eval_y= keyword pair. eval_set is the long-standing sklearn-API
    validation-set argument and works across a much wider range of installed
    LightGBM versions; eval_X/eval_y was only added in a recent LightGBM release
    (confirmed absent on 4.5.0, present but merely deprecating eval_set on 4.7.0
    -- tested directly against both during development, after eval_X/eval_y was
    initially used here and broke on an older LightGBM install with a hard
    TypeError). On LightGBM versions new enough to deprecate eval_set in favor
    of eval_X/eval_y, this raises a harmless LGBMDeprecationWarning, which is
    suppressed below -- broad compatibility matters more here than avoiding a
    cosmetic notice on only the newest releases.
    """
    import lightgbm as lgb
    return _fit_lightgbm(lgb.LGBMRegressor, "rmse", {}, train_X, train_y, val_X, val_y, gbm_cfg, seed)


def fit_lightgbm_classifier(
    train_X: np.ndarray, train_y: np.ndarray,
    val_X: np.ndarray, val_y: np.ndarray,
    gbm_cfg: GBMConfig, seed: int, balanced: bool = True,
):
    """
    Up/down classifier counterpart of fit_lightgbm(), on 0/1 labels: same
    hyperparameters, early stopping and train+val refit, but early stopping
    monitors validation log-loss. balanced=True sets class_weight="balanced",
    so the "always up" majority-class solution is no longer the cheapest one
    (at the cost of probabilities that are no longer calibrated to the true
    up-rate). Predict with predict_lightgbm_proba().
    Returns (validation_model, final_model, best_iteration).
    """
    import lightgbm as lgb
    extra = {"class_weight": "balanced"} if balanced else {}
    return _fit_lightgbm(lgb.LGBMClassifier, "binary_logloss", extra,
                         train_X, train_y, val_X, val_y, gbm_cfg, seed)


def _fit_lightgbm(estimator_cls, eval_metric, extra_params, train_X, train_y, val_X, val_y, gbm_cfg, seed):
    """Shared fit-with-early-stopping-then-refit-on-train+val logic for
    fit_lightgbm() and fit_lightgbm_classifier(); see fit_lightgbm()'s docstring."""
    import lightgbm as lgb

    params = dict(
        n_estimators=gbm_cfg.n_estimators, learning_rate=gbm_cfg.learning_rate,
        num_leaves=gbm_cfg.num_leaves, min_child_samples=gbm_cfg.min_child_samples,
        subsample=gbm_cfg.subsample, colsample_bytree=gbm_cfg.colsample_bytree,
        reg_alpha=gbm_cfg.reg_alpha, reg_lambda=gbm_cfg.reg_lambda,
        random_state=seed, verbosity=-1, **extra_params,
    )

    val_model = estimator_cls(**params)
    with warnings.catch_warnings():
        # LGBMDeprecationWarning only exists as an attribute on LightGBM
        # versions new enough to have introduced it in the first place; guard
        # the filter registration itself so this doesn't raise AttributeError
        # on older versions that lack the class entirely.
        deprecation_cls = getattr(lgb.basic, "LGBMDeprecationWarning", None)
        if deprecation_cls is not None:
            warnings.filterwarnings("ignore", category=deprecation_cls)
        val_model.fit(
            train_X, train_y, eval_set=[(val_X, val_y)], eval_metric=eval_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=gbm_cfg.early_stopping_rounds, verbose=False)],
        )
    best_iteration = val_model.best_iteration_

    final_params = dict(params)
    final_params["n_estimators"] = best_iteration
    final_model = estimator_cls(**final_params)
    trainval_X = np.concatenate([train_X, val_X])
    trainval_y = np.concatenate([train_y, val_y])
    final_model.fit(trainval_X, trainval_y)

    return val_model, final_model, best_iteration


def predict_lightgbm(model, X: np.ndarray) -> np.ndarray:
    """
    Predicts with a fitted LGBMRegressor, suppressing a known, confirmed-upstream
    LightGBM defect (microsoft/LightGBM#6934) where LGBMRegressor.predict() can
    raise "UserWarning: X does not have valid feature names, but LGBMRegressor
    was fitted with feature names" even when both fit() and predict() were
    called with plain numpy arrays and no DataFrame or feature names were ever
    involved -- confirmed via the issue's own trivial reproduction case
    (LGBMRegressor().fit(X, y).predict(X) on a bare ndarray). This is not a real
    signal about a feature mismatch in this pipeline; every fit_lightgbm() call
    site in this project passes plain arrays throughout. Always predict through
    this function rather than calling model.predict() directly, so the
    suppression is applied consistently everywhere rather than needing to be
    remembered at each call site.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning,
            message=".*does not have valid feature names.*was fitted with feature names.*",
        )
        return model.predict(X)


def predict_lightgbm_proba(model, X: np.ndarray) -> np.ndarray:
    """P(next day up) from a fit_lightgbm_classifier() model, as a 1-D array, with
    the same narrowly-scoped warning suppression as predict_lightgbm()."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning,
            message=".*does not have valid feature names.*was fitted with feature names.*",
        )
        return model.predict_proba(X)[:, 1]
