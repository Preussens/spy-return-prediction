"""
Data loading and cleaning for the SPY next-day-return prediction pipeline.

load_spy_data() tries the real Kaggle dataset first, and falls back to a clearly-
labeled synthetic OHLCV series if Kaggle credentials are unavailable -- this is
what lets the pipeline (and, importantly, CI) run end to end without requiring
any external account or manual setup. See generate_synthetic_spy() for details
on how the synthetic series is constructed and what it is and is not a
substitute for.
"""

import logging
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SyntheticDataConfig

logger = logging.getLogger(__name__)

KAGGLE_DATASET_SLUG = "borismarjanovic/price-volume-data-for-all-us-stocks-etfs"


@dataclass(frozen=True)
class LoadResult:
    """Wraps the loaded dataframe together with provenance, so callers never have
    to guess (or silently assume) whether they got real or synthetic data."""
    df: pd.DataFrame
    used_synthetic: bool
    source_note: str


def generate_synthetic_spy(cfg: SyntheticDataConfig, seed: int) -> pd.DataFrame:
    """
    Synthetic OHLCV fallback used ONLY when the real Kaggle dataset cannot be
    downloaded. NOT real market data.

    Close prices follow a fat-tailed (Student-t innovations), volatility-clustered
    GBM process, calibrated *in expectation* to realistic long-run US large-cap
    equity statistics. Because it is a single random draw, the realized statistics
    of any specific run will vary around those targets -- this is expected
    behavior for a simulated path, not a defect in the generator.

    Open/High/Low are derived from Close with a small, randomized intraday range
    and then corrected to guarantee OHLC logical consistency (High >= {Open,
    Close} >= Low, and all prices strictly positive). Volume follows a lognormal
    process weakly correlated with |return|, mirroring the well-documented
    volume-volatility relationship seen in real markets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=cfg.start_date, periods=cfg.n_days)

    dt = 1 / 252
    mu, sigma = cfg.annual_drift, cfg.annual_vol

    vol_shocks = rng.normal(0, 0.02, cfg.n_days)
    daily_vol = np.clip(sigma / np.sqrt(252) + np.cumsum(vol_shocks) * 0.001, 0.003, 0.05)
    daily_vol = sigma / np.sqrt(252) * (daily_vol / daily_vol.mean())

    z = rng.standard_t(df=5, size=cfg.n_days)
    z = z / z.std()
    log_returns = (mu * dt - 0.5 * daily_vol ** 2) + daily_vol * z

    close = np.exp(np.log(cfg.start_price) + np.cumsum(log_returns))

    intraday_range_pct = np.abs(rng.normal(0.006, 0.003, cfg.n_days))
    high = close * (1 + intraday_range_pct * rng.uniform(0.3, 1.0, cfg.n_days))
    low = close * (1 - intraday_range_pct * rng.uniform(0.3, 1.0, cfg.n_days))
    open_ = low + (high - low) * rng.uniform(0.2, 0.8, cfg.n_days)

    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])

    abs_ret = np.abs(np.diff(close, prepend=close[0])) / close
    volume = (5_000_000 * (1 + 8 * abs_ret) * rng.lognormal(0, 0.25, cfg.n_days)).astype(np.int64)

    return pd.DataFrame({
        "Date": dates, "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume, "OpenInt": 0,
    })


def load_kaggle_etf(symbol: str) -> pd.DataFrame:
    """
    Loads one ETF's daily OHLCV file from the same Kaggle dataset as SPY (so the
    same vendor, adjustment method and trading calendar). Unlike load_spy_data()
    there is NO synthetic fallback: a missing cross-asset series raises, because
    silently substituting fake data for a real predictor would invalidate any
    result built on it.
    """
    import kagglehub
    path = kagglehub.dataset_download(KAGGLE_DATASET_SLUG)
    df = pd.read_csv(os.path.join(path, "ETFs", f"{symbol.lower()}.us.txt"), parse_dates=["Date"])
    df = df.drop(columns=["OpenInt"], errors="ignore").sort_values("Date").reset_index(drop=True)
    if df["Date"].duplicated().any():
        raise ValueError(f"{symbol}: duplicate dates in source file")
    return df


def load_spy_data(synthetic_cfg: SyntheticDataConfig, seed: int) -> LoadResult:
    """
    Attempts to download the real SPY dataset from Kaggle via kagglehub. Falls
    back to generate_synthetic_spy() on ANY failure (missing credentials, no
    network access, package not installed, dataset renamed, etc.) -- the except
    clause is deliberately broad because every one of those failure modes should
    have the same graceful outcome: fall back and clearly say so, rather than
    crash the pipeline.
    """
    if os.environ.get("SPY_FORCE_SYNTHETIC") == "1":
        # Set in CI: never download the Kaggle dataset on every push. Research
        # scripts refuse synthetic data, so this cannot leak into reported results.
        note = "SPY_FORCE_SYNTHETIC=1: using a SYNTHETIC OHLCV series -- NOT real market data."
        logger.warning(note)
        return LoadResult(df=generate_synthetic_spy(synthetic_cfg, seed), used_synthetic=True, source_note=note)
    try:
        import kagglehub  # imported here, inside the try block, so a missing
                           # kagglehub install is itself just another reason to fall back
        path = kagglehub.dataset_download(KAGGLE_DATASET_SLUG)
        df = pd.read_csv(os.path.join(path, "ETFs", "spy.us.txt"), parse_dates=["Date"])
        note = f"Loaded real SPY data from Kaggle ({KAGGLE_DATASET_SLUG})."
        logger.info(note)
        return LoadResult(df=df, used_synthetic=False, source_note=note)
    except Exception as exc:  # noqa: BLE001 -- intentionally broad; see docstring
        note = (f"Kaggle download unavailable ({type(exc).__name__}: {exc}). "
                f"Falling back to a SYNTHETIC OHLCV series -- NOT real market data.")
        logger.warning(note)
        df = generate_synthetic_spy(synthetic_cfg, seed)
        return LoadResult(df=df, used_synthetic=True, source_note=note)


def clean_spy_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops the always-zero OpenInt column, ensures Date is datetime and sorted,
    and adds the daily simple return column. Does not drop or alter rows -- the
    original notebook's data-quality checks (missing values, duplicates, price
    inconsistencies, trading-day gaps) are diagnostic prints, not filters, and
    are intentionally left out of this cleaning step since they don't change
    the data itself; run them separately if you want the diagnostics.
    """
    out = df.drop(columns=["OpenInt"]) if "OpenInt" in df.columns else df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").reset_index(drop=True)
    out["Return"] = out["Close"].pct_change()
    return out
