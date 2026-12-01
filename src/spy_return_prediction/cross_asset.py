"""
Cross-asset and calendar features, organised in GROUPS so each group's
contribution can be measured by ablation (add one group at a time to the SPY-only
feature set and re-run walk-forward).

Source: other ETFs in the same Kaggle dataset as SPY (same vendor, same price
adjustment, same exchange calendar: TLT/IEF/SHY/LQD/GLD/IWM/EFA/EEM/XL* all have
exactly SPY's 3201 trading days from 2005-02-25). Excluded because their histories
start too late to keep the walk-forward folds identical to WF1 (first test year
2010 needs data from 2005): HYG (2007-04), UUP (2007-02), VXX (2009-01).
Rates and VIX index levels are not in this dataset; ETF returns are used as
market-implied proxies (e.g. TLT - SHY return ~ change in the curve's slope).

Timing: every feature for day i uses closes on or before day i. ETF closes are
NYSE Arca 4pm closes, the same moment as SPY's close. Series are aligned with
merge_asof(direction="backward"), i.e. only past values can be matched, with a
5-day tolerance (no stale value is carried further). The calendar group uses the
DATE of the next trading day, which is known in advance from the published
exchange calendar -- not any price from that day.
"""

import numpy as np
import pandas as pd

from .data import load_kaggle_etf

R = 21  # ~one month of trading days

GROUP_SYMBOLS = {
    "rates": ["TLT", "SHY"],
    "credit": ["LQD", "IEF"],
    "gold": ["GLD"],
    "equity_relative": ["IWM", "QQQ", "EFA", "EEM"],
    "sectors": ["XLF", "XLE", "XLU", "XLP", "XLY", "XLK"],
    "stock_bond_corr": ["TLT"],
    "calendar": [],
}
GROUPS = tuple(GROUP_SYMBOLS)


def _ret(close: pd.Series, n: int) -> pd.Series:
    return close / close.shift(n) - 1


def _group_features(group: str, closes: pd.DataFrame) -> pd.DataFrame:
    """Feature columns for one group, indexed like `closes` (one column per symbol,
    including SPY, on SPY's dates)."""
    c, spy = closes, closes["SPY"]
    f = pd.DataFrame(index=closes.index)
    if group == "rates":
        # Long-bond momentum, and the long-minus-short Treasury return: positive
        # when long yields fell relative to short ones (curve flattening / falling rates).
        f["tlt_ret_5"] = _ret(c["TLT"], 5)
        f["tlt_ret_21"] = _ret(c["TLT"], R)
        f["curve_proxy_21"] = _ret(c["TLT"], R) - _ret(c["SHY"], R)
    elif group == "credit":
        # Corporate bonds minus Treasuries of similar duration: negative when credit
        # spreads widen (a classic risk-off signal).
        f["credit_proxy_21"] = _ret(c["LQD"], R) - _ret(c["IEF"], R)
    elif group == "gold":
        f["gld_ret_5"] = _ret(c["GLD"], 5)
        f["gld_ret_21"] = _ret(c["GLD"], R)
    elif group == "equity_relative":
        # Relative momentum vs SPY: small caps, Nasdaq-100, developed ex-US, emerging.
        for s in ("IWM", "QQQ", "EFA", "EEM"):
            f[f"{s.lower()}_minus_spy_21"] = _ret(c[s], R) - _ret(spy, R)
    elif group == "sectors":
        f["xlf_minus_spy_21"] = _ret(c["XLF"], R) - _ret(spy, R)
        f["xle_minus_spy_21"] = _ret(c["XLE"], R) - _ret(spy, R)
        defensive = (_ret(c["XLU"], R) + _ret(c["XLP"], R)) / 2
        cyclical = (_ret(c["XLY"], R) + _ret(c["XLK"], R)) / 2
        f["defensive_minus_cyclical_21"] = defensive - cyclical  # > 0: risk-off rotation
    elif group == "stock_bond_corr":
        f["spy_tlt_corr_63"] = spy.pct_change().rolling(63).corr(c["TLT"].pct_change())
    else:
        raise ValueError(f"group {group!r} is built by calendar_features()")
    return f


def calendar_features(price_dates: pd.Series) -> pd.DataFrame:
    """
    Indexed by trading date. For the forecast made at day i's close, the target
    is the return over the NEXT trading day, so the relevant calendar facts are
    those of the next trading date (known in advance from the exchange calendar):
    its weekday (Mon-Thu dummies; Friday is the omitted level) and whether it falls
    at the turn of the month (last trading day of a month or first three of the next).
    """
    d = pd.Series(pd.to_datetime(price_dates).to_numpy())
    nxt = d.shift(-1)
    month = d.dt.to_period("M")
    last_of_month = month != month.shift(-1)
    rank_in_month = d.groupby(month).cumcount()
    turn = last_of_month | (rank_in_month < 3)
    out = pd.DataFrame(index=d)
    for k, name in enumerate(["mon", "tue", "wed", "thu"]):
        out[f"next_is_{name}"] = (nxt.dt.day_of_week == k).astype(float).to_numpy()
    out["next_is_turn_of_month"] = turn.shift(-1).astype(float).to_numpy()
    out.loc[nxt.isna().to_numpy(), :] = np.nan  # last date: next trading day unknown in this data
    return out


def add_cross_asset_features(featured: pd.DataFrame, spy_prices: pd.DataFrame,
                             groups: "list[str] | tuple[str, ...]") -> tuple[pd.DataFrame, list[str]]:
    """
    Returns (featured with the requested groups' columns added, list of the new
    column names). `spy_prices` is the cleaned SPY OHLC frame the features were
    built from (its full date list is needed for lookbacks and the calendar).
    Rows are NOT dropped here; callers decide how to handle the warm-up NaNs.
    """
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}; known: {GROUPS}")
    dates = spy_prices[["Date"]].sort_values("Date").reset_index(drop=True)
    symbols = sorted({s for g in groups for s in GROUP_SYMBOLS[g]})
    closes = dates.copy()
    closes["SPY"] = spy_prices.sort_values("Date")["Close"].to_numpy()
    for s in symbols:
        etf = load_kaggle_etf(s)[["Date", "Close"]].rename(columns={"Close": s})
        closes = pd.merge_asof(closes, etf, on="Date", direction="backward", tolerance=pd.Timedelta(days=5))
    closes = closes.set_index("Date")

    parts = []
    for g in groups:
        parts.append(calendar_features(dates["Date"]) if g == "calendar" else _group_features(g, closes))
    new = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=closes.index)
    new = new.replace([np.inf, -np.inf], np.nan)
    out = featured.merge(new, left_on="Date", right_index=True, how="left")
    return out, list(new.columns)
