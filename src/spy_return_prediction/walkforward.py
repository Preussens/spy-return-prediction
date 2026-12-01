"""
Expanding-window walk-forward evaluation.

One fold per calendar test year. For test year Y:

    train = every row from the start of the data up to the validation block
    val   = the `val_days` rows immediately before year Y (minus purge gaps)
    test  = every row dated in year Y

and experiment.fit_and_predict() is called on (train, val, test) exactly as for the
single split -- scalers fit on train, hyperparameters/thresholds chosen on val,
test used only for predictions. Every model is therefore retrained from scratch
each year on all data available up to that point, and the pooled test predictions
cover 2010 onwards instead of one 316-day window.

Purging. Row i's target is the return Close[i] -> Close[i+horizon-1+1], which is
realised at the close of day i+horizon. A training row must not have a target that
is still unknown at the close of the first validation day (the first moment a
validation forecast is made), and likewise for validation vs test. With row
indices that means: last_train_row + horizon <= first_val_row, i.e. a gap of
horizon - 1 rows. For the 1-day target the gap is ZERO: the last training target
(the return into day k) becomes known at day k's close, which is exactly when the
first validation forecast is made, so the blocks can be contiguous. The general
formula is implemented so multi-day horizons purge correctly when added.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CONTAMINATED_WINDOW, PipelineConfig
from .experiment import fit_and_predict


@dataclass(frozen=True)
class Fold:
    test_year: int
    train: slice   # row positions in the featured frame
    val: slice
    test: slice


def make_yearly_folds(featured: pd.DataFrame, cfg: PipelineConfig) -> list[Fold]:
    """Builds the expanding-window folds described in the module docstring."""
    wf = cfg.walk_forward
    gap = cfg.target_horizon - 1
    years = featured["Date"].dt.year.to_numpy()
    folds = []
    for year in range(wf.first_test_year, int(years.max()) + 1):
        test_rows = np.flatnonzero(years == year)
        if len(test_rows) == 0:
            continue
        test_start, test_end = int(test_rows[0]), int(test_rows[-1]) + 1
        val_end = test_start - gap
        val_start = val_end - wf.val_days
        train_end = val_start - gap
        if train_end < wf.min_train_days:
            continue
        folds.append(Fold(year, slice(0, train_end), slice(val_start, val_end), slice(test_start, test_end)))
    return folds


def run_walk_forward(featured: pd.DataFrame, cfg: PipelineConfig, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs fit_and_predict on every fold and returns:

      predictions -- one row per test day across all folds, with columns
          Date, fold, contaminated, actual_return, actual_up, base_close,
          ret::<model>    predicted return (regression models and baselines),
          proba::<model>  P(up) (classifiers),
          call::<model>   the model's up/down call (bool), using each fold's
                          validation-chosen threshold for classifiers;
      fold_info   -- one row per fold: dates, sizes, and model diagnostics.
    """
    lo, hi = (pd.Timestamp(d) for d in CONTAMINATED_WINDOW)
    frames, infos = [], []
    for fold in make_yearly_folds(featured, cfg):
        train, val, test = (featured.iloc[s].reset_index(drop=True) for s in (fold.train, fold.val, fold.test))
        preds = fit_and_predict(featured, train, val, test, cfg)
        frame = pd.DataFrame({
            "Date": preds.dates, "fold": fold.test_year,
            "actual_return": preds.actual_returns, "actual_up": preds.actual_up,
            "base_close": preds.base_close,
        })
        frame["contaminated"] = frame["Date"].between(lo, hi)
        cols = {f"ret::{k}": v for k, v in preds.returns.items()}
        cols.update({f"proba::{k}": v for k, v in preds.proba.items()})
        cols.update({f"call::{k}": up for k, (up, _) in preds.calls().items()})
        frames.append(pd.concat([frame, pd.DataFrame(cols)], axis=1))
        info = {"fold": fold.test_year,
                "train_start": train["Date"].iloc[0].date(), "train_end": train["Date"].iloc[-1].date(),
                "val_start": val["Date"].iloc[0].date(), "val_end": val["Date"].iloc[-1].date(),
                "test_start": test["Date"].iloc[0].date(), "test_end": test["Date"].iloc[-1].date(),
                "n_train": len(train), "n_val": len(val), "n_test": len(test), **preds.info}
        infos.append(info)
        if verbose:
            print(f"  fold {fold.test_year}: train {info['train_start']}..{info['train_end']} ({len(train)}), "
                  f"val ..{info['val_end']} ({len(val)}), test {info['test_start']}..{info['test_end']} ({len(test)})")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(infos)


def model_names(predictions: pd.DataFrame) -> list[str]:
    """Every model with an up/down call column, in the order they were produced."""
    return [c.split("::", 1)[1] for c in predictions.columns if c.startswith("call::")]


BENCHMARK = "Historical mean (expanding)"


def summarise(predictions: pd.DataFrame, cfg: PipelineConfig, seed: int = 0) -> pd.DataFrame:
    """
    One row per model, computed on the pooled test days in `predictions` (pass a
    subset, e.g. excluding the contaminated window, to summarise only those days):

      n, pct_up, acc, bal_acc [95% CI], auc, mcnemar_p (accuracy vs always-up --
      two-sided: compare acc with the up-rate to see whether a small p means
      better or WORSE than always-up);
      for return forecasts: oos_r2 [CI] vs the expanding historical mean,
      rank_ic [CI], dm_p (Diebold-Mariano-style vs the historical mean);
      per-fold: rank_ic_fold_mean, ic_pos_folds ("k/K" folds with rank IC > 0),
      bal_acc_fold_mean.

    CIs are moving-block bootstrap percentile intervals (cfg.walk_forward), which
    keep serial dependence within blocks. They are per-model intervals: with ~17
    models compared, about one would be expected to exclude zero by chance at 95%.
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from .evaluate import (
        bootstrap_ci,
        diebold_mariano_style_test,
        out_of_sample_r2,
        paired_mcnemar_test,
    )

    wf = cfg.walk_forward
    h = cfg.target_horizon
    # Overlapping h-day targets are autocorrelated up to lag h-1: blocks must be
    # longer than that, and the DM test's HAC window must cover it.
    block, dm_lags = max(wf.block_length, 2 * h), max(5, h)
    df = predictions.reset_index(drop=True)
    n = len(df)
    actual = df["actual_return"].to_numpy(float)
    up = df["actual_up"].to_numpy(bool)
    bench = df[f"ret::{BENCHMARK}"].to_numpy(float)
    folds = df["fold"].to_numpy()

    def bal_acc(call, idx):
        u, c = up[idx], call[idx]
        if u.all() or (~u).all():
            return np.nan
        return 0.5 * (c[u].mean() + (~c[~u]).mean())

    def rank_ic(pred, idx):
        p = pred[idx]
        return np.nan if np.allclose(p, p[0]) else spearmanr(p, actual[idx])[0]

    rows = []
    every = np.arange(n)
    for name in model_names(df):
        call = df[f"call::{name}"].to_numpy(bool)
        score = None
        if f"ret::{name}" in df:
            score = df[f"ret::{name}"].to_numpy(float)
        elif f"proba::{name}" in df:
            score = df[f"proba::{name}"].to_numpy(float)
        if score is not None and np.allclose(score, score[0]):
            score = None

        row = {"model": name, "n": n, "pct_up": call.mean(), "acc": float(np.mean(call == up)),
               "bal_acc": bal_acc(call, every)}
        row["bal_acc_lo"], row["bal_acc_hi"] = bootstrap_ci(lambda i: bal_acc(call, i), n,
                                                            block, wf.n_boot, seed)
        row["auc"] = roc_auc_score(up, score) if score is not None else np.nan
        row["mcnemar_p"] = (np.nan if name == "Always up" else
                            paired_mcnemar_test(np.where(call, 1.0, -1.0), np.ones(n), actual).pvalue)
        per_fold_ba = [bal_acc(call, np.flatnonzero(folds == f)) for f in np.unique(folds)]
        row["bal_acc_fold_mean"] = np.nanmean(per_fold_ba)

        if f"ret::{name}" in df:
            pred = df[f"ret::{name}"].to_numpy(float)
            row["oos_r2"] = out_of_sample_r2(pred, actual, bench)
            if name != BENCHMARK:
                row["oos_r2_lo"], row["oos_r2_hi"] = bootstrap_ci(
                    lambda i: out_of_sample_r2(pred[i], actual[i], bench[i]), n, block, wf.n_boot, seed)
                row["dm_p"] = diebold_mariano_style_test(pred, bench, actual, maxlags=dm_lags).pvalue
            row["rank_ic"] = rank_ic(pred, every)
            if np.isfinite(row["rank_ic"]):
                row["rank_ic_lo"], row["rank_ic_hi"] = bootstrap_ci(
                    lambda i: rank_ic(pred, i), n, block, wf.n_boot, seed)
                per_fold_ic = np.array([rank_ic(pred, np.flatnonzero(folds == f)) for f in np.unique(folds)])
                row["rank_ic_fold_mean"] = np.nanmean(per_fold_ic)
                row["ic_pos_folds"] = f"{int(np.sum(per_fold_ic > 0))}/{int(np.sum(np.isfinite(per_fold_ic)))}"
        rows.append(row)
    return pd.DataFrame(rows)
