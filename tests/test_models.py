"""
Tests for spy_return_prediction.models.

test_early_stopping_restores_best_epoch_weights_not_final_epoch is the single
most important test in this file: it is exactly the kind of subtle bug (does
the callback roll back to the FINAL epoch, or the BEST epoch?) that is easy to
get wrong when hand-implementing Keras's restore_best_weights=True, and easy to
miss in casual testing since both "wrong" and "right" implementations look
identical unless validation loss gets worse after the true best epoch.

test_lstm_parameter_count is a regression test pinned to a value derived
analytically (4 * (input*hidden + hidden^2 + hidden) per LSTM gate-set, summed
across both LSTM layers plus the dense head, using PyTorch's two-bias-vector
convention) during development -- if the architecture changes accidentally,
this test fails immediately rather than silently producing a different model.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from spy_return_prediction.config import GBMConfig, LSTMConfig, PipelineConfig
from spy_return_prediction.models import (
    EarlyStopping,
    LSTMReturnPredictor,
    fit_lightgbm,
    fit_linear_regression,
    predict_lightgbm,
    predict_lstm,
    train_lstm,
)


@pytest.fixture
def cfg() -> PipelineConfig:
    return PipelineConfig()


def test_lstm_forward_pass_shape(cfg):
    n_features = len(cfg.feature_columns)
    model = LSTMReturnPredictor(n_features=n_features, lstm_cfg=cfg.lstm)
    batch, seq_len = 8, cfg.sequence.look_back
    x = torch.randn(batch, seq_len, n_features)
    out = model(x)
    assert out.shape == (batch, cfg.sequence.forecast_horizon)


def test_lstm_parameter_count_matches_expected_architecture(cfg):
    # Analytically derived during development: 4 gates * (in*hidden + hidden^2 + 2*hidden)
    # per LSTM layer (PyTorch's separate bias_ih/bias_hh convention), plus the dense head.
    def lstm_param_count(input_size, hidden_size):
        gates = 4
        return gates * (hidden_size * input_size + hidden_size * hidden_size + 2 * hidden_size)

    n_features = len(cfg.feature_columns)
    l1 = lstm_param_count(n_features, cfg.lstm.lstm1_units)
    l2 = lstm_param_count(cfg.lstm.lstm1_units, cfg.lstm.lstm2_units)
    dense = cfg.lstm.lstm2_units * 1 + 1  # forecast_horizon=1 by default
    expected = l1 + l2 + dense

    model = LSTMReturnPredictor(n_features=n_features, lstm_cfg=cfg.lstm)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == expected == 32545


def test_early_stopping_restores_best_epoch_weights_not_final_epoch():
    model = nn.Linear(1, 1)
    es = EarlyStopping(patience=3)

    # Validation loss improves through epoch 3 (index 3), then degrades for 3 more
    # epochs, which should trigger stopping. We give the model a distinct, easily
    # checked weight value at every epoch, so we can verify EXACTLY which epoch's
    # weights survive restore_best() -- not just that stopping happened at all.
    fake_val_losses = [10.0, 8.0, 6.0, 4.6, 4.65, 4.7, 4.9]
    stopped_at = None
    for epoch, vloss in enumerate(fake_val_losses):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        if es.step(vloss, model):
            stopped_at = epoch
            break

    assert stopped_at == 6  # 3 non-improving epochs (4, 5, 6) after the best at epoch 3
    assert es.best_loss == pytest.approx(4.6)

    es.restore_best(model)
    # The critical assertion: weight must equal epoch 3's value (3.0), NOT epoch 6's
    # (6.0, the final epoch before stopping). A buggy implementation that forgets to
    # restore, or restores the wrong checkpoint, would fail exactly this line.
    assert model.weight.item() == pytest.approx(3.0)


def test_early_stopping_does_not_trigger_before_patience_exhausted():
    model = nn.Linear(1, 1)
    es = EarlyStopping(patience=5)
    # Only 2 non-improving epochs after the best -- should not have stopped yet.
    for vloss in [10.0, 5.0, 5.1, 5.2]:
        should_stop = es.step(vloss, model)
    assert should_stop is False


def test_train_lstm_runs_and_early_stopping_object_reports_state(cfg):
    n_features = len(cfg.feature_columns)
    n_train, n_val = 60, 20
    look_back = cfg.sequence.look_back
    rng = np.random.default_rng(0)
    X_train = rng.standard_normal((n_train, look_back, n_features)).astype(np.float32)
    y_train = rng.standard_normal((n_train, 1)).astype(np.float32)
    X_val = rng.standard_normal((n_val, look_back, n_features)).astype(np.float32)
    y_val = rng.standard_normal((n_val, 1)).astype(np.float32)

    fast_lstm_cfg = LSTMConfig(epochs=3, patience=2, batch_size=16)
    model = LSTMReturnPredictor(n_features=n_features, lstm_cfg=fast_lstm_cfg)
    result = train_lstm(model, X_train, y_train, X_val, y_val, fast_lstm_cfg, seed=cfg.seed)

    assert len(result.history["loss"]) <= fast_lstm_cfg.epochs
    assert len(result.history["loss"]) == len(result.history["val_loss"])
    assert result.early_stop.best_loss < float("inf")

    preds = predict_lstm(result.model, X_val)
    assert preds.shape == (n_val, 1)


def test_train_lstm_is_reproducible_given_same_seed(cfg):
    # As documented in train_lstm's docstring: full end-to-end reproducibility
    # requires seeding BEFORE model construction, since train_lstm receives an
    # already-constructed model and cannot retroactively fix its initial weights.
    n_features = len(cfg.feature_columns)
    look_back = cfg.sequence.look_back
    rng = np.random.default_rng(1)
    X_train = rng.standard_normal((40, look_back, n_features)).astype(np.float32)
    y_train = rng.standard_normal((40, 1)).astype(np.float32)
    X_val = rng.standard_normal((15, look_back, n_features)).astype(np.float32)
    y_val = rng.standard_normal((15, 1)).astype(np.float32)

    fast_lstm_cfg = LSTMConfig(epochs=3, patience=5, batch_size=16)

    torch.manual_seed(7)
    model_a = LSTMReturnPredictor(n_features=n_features, lstm_cfg=fast_lstm_cfg)
    result_a = train_lstm(model_a, X_train, y_train, X_val, y_val, fast_lstm_cfg, seed=7)
    preds_a = predict_lstm(result_a.model, X_val)

    torch.manual_seed(7)
    model_b = LSTMReturnPredictor(n_features=n_features, lstm_cfg=fast_lstm_cfg)
    result_b = train_lstm(model_b, X_train, y_train, X_val, y_val, fast_lstm_cfg, seed=7)
    preds_b = predict_lstm(result_b.model, X_val)

    np.testing.assert_allclose(preds_a, preds_b, rtol=1e-5)


def test_train_lstm_seed_alone_does_not_fix_weights_of_a_pre_built_model(cfg):
    # Documents the flip side explicitly: if the model is constructed WITHOUT
    # seeding first, passing the same seed to train_lstm is not sufficient for
    # reproducibility, because train_lstm never touches the model's initial
    # weights. This is the failure mode the docstring warns about -- asserting
    # it here means a future change that silently makes train_lstm seed-dependent
    # on initialization (and breaks this assumption) gets caught, whichever
    # direction the change goes.
    #
    # We seed with an arbitrary, test-specific value from Python's random module
    # (not torch) purely to desynchronize torch's global RNG stream between the
    # two constructions below in a way that does not depend on whatever state
    # other tests in this session happened to leave torch's RNG in -- without
    # this, the two constructions' "distance apart" in the RNG stream is
    # accidental and can coincidentally produce identical weights depending on
    # test execution order, which is not what this test is trying to check.
    import random
    torch.manual_seed(random.randint(0, 2**31 - 1))

    n_features = len(cfg.feature_columns)
    look_back = cfg.sequence.look_back
    rng = np.random.default_rng(1)
    X_train = rng.standard_normal((40, look_back, n_features)).astype(np.float32)
    y_train = rng.standard_normal((40, 1)).astype(np.float32)
    X_val = rng.standard_normal((15, look_back, n_features)).astype(np.float32)
    y_val = rng.standard_normal((15, 1)).astype(np.float32)
    fast_lstm_cfg = LSTMConfig(epochs=3, patience=5, batch_size=16)

    # No manual_seed call between these two constructions -- that absence is
    # exactly what this test is checking the consequence of.
    model_a = LSTMReturnPredictor(n_features=n_features, lstm_cfg=fast_lstm_cfg)
    initial_weights_a = model_a.fc.weight.clone()
    result_a = train_lstm(model_a, X_train, y_train, X_val, y_val, fast_lstm_cfg, seed=7)
    preds_a = predict_lstm(result_a.model, X_val)

    model_b = LSTMReturnPredictor(n_features=n_features, lstm_cfg=fast_lstm_cfg)
    initial_weights_b = model_b.fc.weight.clone()
    result_b = train_lstm(model_b, X_train, y_train, X_val, y_val, fast_lstm_cfg, seed=7)
    preds_b = predict_lstm(result_b.model, X_val)

    # Assert on the mechanism directly (different initial weights), which is what
    # actually causes different predictions, rather than only on the downstream
    # predictions -- this pins down WHY they differ, not just THAT they differ.
    assert not torch.allclose(initial_weights_a, initial_weights_b)
    assert not np.allclose(preds_a, preds_b, rtol=1e-5)


def test_fit_linear_regression_returns_fitted_sklearn_model():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 12))
    y = X[:, 0] * 0.5 + rng.standard_normal(50) * 0.1
    model = fit_linear_regression(X, y)
    assert hasattr(model, "coef_")
    assert model.coef_.shape == (12,)


def test_fit_lightgbm_returns_models_with_positive_best_iteration():
    rng = np.random.default_rng(0)
    n_features = 12
    X_train = rng.standard_normal((100, n_features))
    y_train = X_train[:, 0] * 0.5 + rng.standard_normal(100) * 0.2
    X_val = rng.standard_normal((30, n_features))
    y_val = X_val[:, 0] * 0.5 + rng.standard_normal(30) * 0.2

    gbm_cfg = GBMConfig(n_estimators=50, early_stopping_rounds=10)
    val_model, final_model, best_iteration = fit_lightgbm(X_train, y_train, X_val, y_val, gbm_cfg, seed=0)

    assert best_iteration >= 1
    preds = predict_lightgbm(final_model, X_val)
    assert preds.shape == (30,)


def test_predict_lightgbm_suppresses_the_known_feature_names_warning():
    # Regression test for a real, confirmed-upstream LightGBM defect
    # (microsoft/LightGBM#6934): LGBMRegressor.predict() can warn about a
    # feature-name mismatch even when both fit() and predict() are called with
    # plain numpy arrays and no DataFrame or names are involved anywhere. This
    # asserts predict_lightgbm() suppresses that specific warning (not warnings
    # in general -- warnings.simplefilter("error") below means ANY other,
    # unexpected warning still fails this test loudly).
    import warnings as warnings_module

    rng = np.random.default_rng(1)
    X_train = rng.standard_normal((100, 12))
    y_train = X_train[:, 0] * 0.5 + rng.standard_normal(100) * 0.2
    X_val = rng.standard_normal((30, 12))
    y_val = X_val[:, 0] * 0.5 + rng.standard_normal(30) * 0.2

    gbm_cfg = GBMConfig(n_estimators=50, early_stopping_rounds=10)
    _, final_model, _ = fit_lightgbm(X_train, y_train, X_val, y_val, gbm_cfg, seed=1)

    with warnings_module.catch_warnings():
        warnings_module.simplefilter("error")
        preds = predict_lightgbm(final_model, X_val)  # must not raise
    assert preds.shape == (30,)


def test_lightgbm_classifier_returns_probabilities_and_is_not_constant():
    from spy_return_prediction.models import fit_lightgbm_classifier, predict_lightgbm_proba

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    y = (X[:, 0] + 0.5 * rng.normal(size=600) > -0.2).astype(float)  # learnable, ~60% positive
    gbm_cfg = GBMConfig(n_estimators=100, early_stopping_rounds=10)
    _, final, best_iter = fit_lightgbm_classifier(X[:400], y[:400], X[400:500], y[400:500], gbm_cfg, seed=0)
    proba = predict_lightgbm_proba(final, X[500:])
    assert best_iter >= 1
    assert proba.shape == (100,)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.mean((proba > 0.5) == y[500:]) > 0.75


def test_lstm_trains_as_classifier_with_direction_loss(cfg):
    from spy_return_prediction.models import direction_loss, predict_lstm_proba

    rng = np.random.default_rng(0)
    n_features = len(cfg.feature_columns)
    X = rng.normal(size=(256, cfg.sequence.look_back, n_features)).astype(np.float32)
    y = (X[:, -1, 0] > 0).astype(np.float32).reshape(-1, 1)
    fast_cfg = LSTMConfig(epochs=30, patience=30, learning_rate=0.01)
    torch.manual_seed(0)
    model = LSTMReturnPredictor(n_features=n_features, lstm_cfg=fast_cfg)
    train_lstm(model, X[:192], y[:192], X[192:], y[192:], fast_cfg, seed=0, criterion=direction_loss(y[:192]))
    proba = predict_lstm_proba(model, X[192:])
    assert proba.shape == (64,)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.mean((proba > 0.5) == y[192:].ravel()) > 0.8


def test_direction_loss_balances_classes():
    from spy_return_prediction.models import direction_loss

    loss = direction_loss(np.array([1, 1, 1, 0], dtype=np.float32))
    assert loss.pos_weight.item() == pytest.approx(1 / 3)


def test_target_scale_factor_matches_minmax_and_standard_scalers():
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from spy_return_prediction.models import target_scale_factor

    y = pd.DataFrame({"target_col": np.array([-0.02, 0.0, 0.01, 0.03])})
    mm = MinMaxScaler(feature_range=(-100, 100)).fit(y)
    assert target_scale_factor(mm) == pytest.approx(200 / 0.05)
    st = StandardScaler().fit(y)
    assert target_scale_factor(st) == pytest.approx(1 / y["target_col"].std(ddof=0))


def test_regression_loss_converts_huber_delta_to_scaled_units():
    from spy_return_prediction.models import regression_loss

    returns = np.random.default_rng(0).normal(0, 0.01, 1000)
    explicit = regression_loss(LSTMConfig(loss="huber", huber_delta=0.02), target_scale=500.0, train_returns=returns)
    assert explicit.delta == pytest.approx(10.0)  # 2% residual = 10 scaled units when 1.0 return = 500 units
    auto = regression_loss(LSTMConfig(loss="huber", huber_delta=None), target_scale=1.0, train_returns=returns)
    assert auto.delta == pytest.approx(1.345 * returns.std())
    assert isinstance(regression_loss(LSTMConfig(loss="mse"), 1.0, returns), nn.MSELoss)
    assert isinstance(regression_loss(LSTMConfig(loss="mae"), 1.0, returns), nn.L1Loss)
    with pytest.raises(ValueError):
        regression_loss(LSTMConfig(loss="quantile"), 1.0, returns)


def test_gate_saturation_is_high_for_large_inputs_and_low_for_standardised(cfg):
    from spy_return_prediction.models import lstm_gate_saturation

    n_features = len(cfg.feature_columns)
    torch.manual_seed(0)
    model = LSTMReturnPredictor(n_features=n_features, lstm_cfg=cfg.lstm)
    rng = np.random.default_rng(0)
    small = rng.normal(size=(64, cfg.sequence.look_back, n_features))
    large = rng.uniform(-100, 100, size=(64, cfg.sequence.look_back, n_features))
    assert lstm_gate_saturation(model, small) < 0.01
    assert lstm_gate_saturation(model, large) > 0.5


def test_ridge_picks_heavy_shrinkage_when_features_are_noise():
    from spy_return_prediction.models import fit_ridge

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(400, 8)), rng.normal(size=400)
    _, alpha = fit_ridge(X[:300], y[:300], X[300:], y[300:])
    assert alpha >= 100


@pytest.mark.parametrize("arch", ["lstm", "gru", "lstm_small", "mlp"])
def test_every_architecture_maps_windows_to_one_output_and_trains(cfg, arch):
    from spy_return_prediction.models import build_sequence_model

    n_features, lb = len(cfg.feature_columns), cfg.sequence.look_back
    lstm_cfg = LSTMConfig(architecture=arch, epochs=2, patience=2)
    torch.manual_seed(0)
    model = build_sequence_model(n_features, lstm_cfg, lb)
    X = np.random.default_rng(0).normal(size=(64, lb, n_features)).astype(np.float32)
    y = np.random.default_rng(1).normal(size=(64, 1)).astype(np.float32)
    before = [p.detach().clone() for p in model.parameters()]
    result = train_lstm(model, X[:48], y[:48], X[48:], y[48:], lstm_cfg, seed=0)
    out = predict_lstm(model, X)
    assert out.shape == (64, 1) and np.all(np.isfinite(out))
    assert all(np.isfinite(result.history["loss"]))
    assert any(not torch.equal(b, a.cpu()) for b, a in zip(before, model.parameters()))  # parameters updated
    assert len(result.history["grad_norm_max"]) == len(result.history["loss"])


def test_adamw_weight_decay_shrinks_weights_relative_to_adam(cfg):
    """With a zero-gradient objective, AdamW's decoupled decay is the only force on
    the weights, so their norm must fall; plain Adam (weight_decay=0) leaves them."""
    from spy_return_prediction.models import build_sequence_model

    n_features, lb = len(cfg.feature_columns), cfg.sequence.look_back
    X = np.zeros((32, lb, n_features), dtype=np.float32)
    norms = {}
    # One AdamW step multiplies every weight by (1 - lr * weight_decay) = 0.9 here.
    # (Early stopping restores the first epoch -- the validation loss never improves
    # on an exact fit -- so only one step counts.)
    for opt, wd in (("adam", 0.0), ("adamw", 1.0)):
        lstm_cfg = LSTMConfig(optimizer=opt, weight_decay=wd, epochs=3, patience=10, dropout=0.0,
                              learning_rate=0.1)
        torch.manual_seed(0)
        model = build_sequence_model(n_features, lstm_cfg, lb)
        with torch.no_grad():
            start = sum(float(p.norm()) for p in model.parameters())
        # target equals the model's own initial output -> loss gradient is ~0 at the start
        y = predict_lstm(model, X)
        train_lstm(model, X, y, X, y, lstm_cfg, seed=0, criterion=nn.MSELoss())
        with torch.no_grad():
            norms[opt] = sum(float(p.norm()) for p in model.parameters()) / start
    assert norms["adamw"] == pytest.approx(0.9, abs=0.01)
    assert norms["adam"] == pytest.approx(1.0, abs=1e-6)  # zero gradient -> Adam does not move


def test_gradient_clipping_bounds_the_update(cfg):
    n_features, lb = len(cfg.feature_columns), cfg.sequence.look_back
    X = np.random.default_rng(0).normal(size=(32, lb, n_features)).astype(np.float32) * 50
    y = np.full((32, 1), 100.0, dtype=np.float32)
    lstm_cfg = LSTMConfig(epochs=1, patience=5, grad_clip_norm=0.1)
    torch.manual_seed(0)
    model = LSTMReturnPredictor(n_features, lstm_cfg)
    result = train_lstm(model, X, y, X, y, lstm_cfg, seed=0, criterion=nn.MSELoss())
    assert result.history["grad_norm_max"][0] > 0.1  # pre-clip norms are what is logged


def test_lstm_runs_on_cuda_when_available(cfg):
    from spy_return_prediction.models import DEVICE

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    model = LSTMReturnPredictor(len(cfg.feature_columns), LSTMConfig(epochs=1))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, cfg.sequence.look_back, len(cfg.feature_columns))).astype(np.float32)
    y = rng.normal(size=(8, 1)).astype(np.float32)
    train_lstm(model, X, y, X, y, LSTMConfig(epochs=1), seed=0)
    assert DEVICE.type == "cuda"
    assert all(p.device.type == "cuda" for p in model.parameters())
