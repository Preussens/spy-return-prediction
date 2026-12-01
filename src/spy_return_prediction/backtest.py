"""
Backtesting on saved predictions -- kept separate from model training so the same
predictions can be traded under different, explicit assumptions.

Pipeline (each step is its own function):

  prediction  -> signal     : model call (up / down) or a benchmark rule, known at the
                              CLOSE of day i (all features use data up to that close)
  signal      -> position   : long/flat {0, 1}, long/short {-1, +1}, optionally scaled by
                              volatility targeting (size_by_volatility)
  position    -> fills      : execution_returns() decides WHICH price interval a
                              position decided on day i earns:
        "close"     -- filled at Close[i] (the same close that produced the signal),
                       earns Close[i] -> Close[i+1]. Optimistic: in reality the
                       signal needs the close, and a market-on-close order must be
                       sent before it. Matches the forecast target exactly.
        "next_open" -- filled at Open[i+1], held to Open[i+2]; earns Open[i+1] ->
                       Open[i+2]. Executable with information available at the
                       close of day i. The forecast target (close-to-close) and the
                       traded interval then differ by a day's overnight gap -- part
                       of the realistic cost of acting on a close-based signal.
  fills       -> accounting : simulate() -- costs on every unit of position change,
                              borrow cost on shorts, cash earns cash_rate, daily
                              compounding
  accounting  -> metrics    : performance_metrics(), alpha_beta(), degenerate_flags()

Units: returns are simple daily returns; cost_bps is a ONE-WAY cost per unit of
position traded (commission + half-spread + slippage), so entering and later
exiting a full position costs 2 * cost_bps. (The earlier pipeline's docstring
called the same charge "round-trip", which understated the true round-trip cost.)
Positions are a fraction of capital; |position| <= max_leverage.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestAssumptions:
    execution: str = "next_open"     # "next_open" (executable) or "close" (optimistic)
    cost_bps: float = 5.0            # one-way, per unit of position change
    borrow_bps_annual: float = 25.0  # cost of a short SPY position, per year
    cash_rate_annual: float = 0.0    # return on uninvested capital (see note in metrics)
    annualize_days: int = 252
    max_leverage: float = 1.0


# ---- prediction/benchmark -> signal ---------------------------------------------

def benchmark_signals(prices: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Trading benchmarks as up/down signals known at day i's close, aligned with the
    rows of `prices` (which must include enough history before the backtest rows
    for the lookbacks; NaN where history is insufficient).
      Buy-and-hold    -- always long.
      Cash            -- never invested.
      Momentum (12m)  -- long if Close[i] / Close[i-252] - 1 > 0 (time-series momentum).
      Mean reversion  -- long the day after a down close (return_1d[i] < 0).
    """
    close = prices["Close"]
    mom = close / close.shift(252) - 1
    ret1 = close.pct_change()
    return {
        "Buy-and-hold": np.ones(len(prices), dtype=bool),
        "Cash": np.zeros(len(prices), dtype=bool),
        "Momentum (12m)": (mom > 0).to_numpy() & mom.notna().to_numpy(),
        "Mean reversion (1d)": (ret1 < 0).to_numpy(),
    }


def positions_from_calls(calls: np.ndarray, mode: str = "long_flat") -> np.ndarray:
    """up/down calls -> target positions: long_flat {0,1} or long_short {-1,+1}."""
    calls = np.asarray(calls, dtype=bool)
    if mode == "long_flat":
        return calls.astype(float)
    if mode == "long_short":
        return np.where(calls, 1.0, -1.0)
    raise ValueError(f"unknown mode {mode!r}")


def size_by_volatility(positions: np.ndarray, trailing_vol_daily: np.ndarray,
                       target_vol_annual: float = 0.10, annualize_days: int = 252,
                       max_leverage: float = 1.0) -> np.ndarray:
    """
    Volatility targeting: scale each position by target_vol / forecast_vol, capped
    at max_leverage. forecast_vol must be known at day i's close (e.g. trailing
    21-day realised volatility); it is annualised with sqrt(annualize_days).
    Exposure falls when markets are turbulent and rises (up to the cap) when calm.
    """
    ann = np.asarray(trailing_vol_daily, dtype=float) * np.sqrt(annualize_days)
    scale = np.clip(target_vol_annual / ann, 0.0, max_leverage)
    return np.asarray(positions, dtype=float) * scale


# ---- position -> fills ------------------------------------------------------------

def execution_returns(prices: pd.DataFrame, execution: str) -> np.ndarray:
    """
    For each row i of `prices` (a contiguous, date-sorted OHLC frame), the return a
    position decided at day i's close earns. NaN where the needed future price is
    beyond the data. See the module docstring for the two conventions.
    """
    if execution == "close":
        r = prices["Close"].shift(-1) / prices["Close"] - 1
    elif execution == "next_open":
        r = prices["Open"].shift(-2) / prices["Open"].shift(-1) - 1
    else:
        raise ValueError(f"unknown execution {execution!r}")
    return r.to_numpy(dtype=float)


# ---- fills -> accounting ------------------------------------------------------------

def simulate(positions: np.ndarray, asset_returns: np.ndarray, a: BacktestAssumptions) -> pd.DataFrame:
    """
    Daily accounting. On day t the portfolio holds positions[t] (fraction of capital,
    clipped to +/- max_leverage) over the interval whose return is asset_returns[t].
    The trade into that position happens at the start of the interval, against the
    previous position (positions[-1] is taken as 0, so the first entry is charged).

        net[t] = pos[t] * r[t]                         market P&L
               - cost * |pos[t] - pos[t-1]|            trading cost
               - borrow_daily * max(-pos[t], 0)        short borrow
               + cash_daily * max(1 - |pos[t]|, 0)     interest on idle capital

    Returns a frame with position, asset_return, gross, cost, borrow, cash, net, equity
    (equity = cumulative product of 1 + net, starting from 1).
    """
    pos = np.clip(np.asarray(positions, dtype=float), -a.max_leverage, a.max_leverage)
    r = np.asarray(asset_returns, dtype=float)
    if pos.shape != r.shape:
        raise ValueError(f"positions {pos.shape} and returns {r.shape} must align")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(pos)):
        raise ValueError("non-finite positions or returns: drop rows without a known fill first")
    turnover = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * r
    cost = turnover * a.cost_bps / 10_000
    borrow = np.maximum(-pos, 0.0) * a.borrow_bps_annual / 10_000 / a.annualize_days
    cash = np.maximum(1.0 - np.abs(pos), 0.0) * a.cash_rate_annual / a.annualize_days
    net = gross - cost - borrow + cash
    return pd.DataFrame({"position": pos, "asset_return": r, "turnover": turnover, "gross": gross,
                         "cost": cost, "borrow": borrow, "cash": cash, "net": net,
                         "equity": np.cumprod(1.0 + net)})


# ---- accounting -> metrics -----------------------------------------------------------

def max_drawdown(equity: np.ndarray) -> float:
    """Largest peak-to-trough fall of the equity curve, as a negative fraction.
    The running peak includes the starting capital of 1."""
    eq = np.concatenate([[1.0], np.asarray(equity, dtype=float)])
    return float(np.min(eq / np.maximum.accumulate(eq) - 1.0))


def alpha_beta(strategy: np.ndarray, market: np.ndarray, annualize_days: int = 252,
               maxlags: int = 5) -> dict:
    """
    OLS of daily strategy returns on daily market (buy-and-hold) returns:
        strategy_t = alpha + beta * market_t + e_t
    with Newey-West (HAC) standard errors. alpha is reported annualised
    (x annualize_days). beta measures how much of the strategy is just market
    exposure; alpha is the return NOT explained by that exposure.
    """
    import statsmodels.api as sm

    X = sm.add_constant(np.asarray(market, dtype=float))
    fit = sm.OLS(np.asarray(strategy, dtype=float), X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {"alpha_annual": float(fit.params[0] * annualize_days), "alpha_t": float(fit.tvalues[0]),
            "alpha_p": float(fit.pvalues[0]), "beta": float(fit.params[1])}


def performance_metrics(sim: pd.DataFrame, market_returns: np.ndarray, a: BacktestAssumptions) -> dict:
    """
    Standard performance statistics of a simulate() result. Sharpe and Sortino use
    returns in excess of cash_rate_annual (0 by default: US T-bill yields were near
    zero over 2010-2015 but not after, so a 0 rate slightly flatters every
    strategy's Sharpe equally, including buy-and-hold).
    """
    net = sim["net"].to_numpy()
    n, ann = len(net), a.annualize_days
    years = n / ann
    excess = net - a.cash_rate_annual / ann
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    equity = sim["equity"].to_numpy()
    total = float(equity[-1] - 1.0)
    cagr = float(equity[-1] ** (1 / years) - 1.0) if equity[-1] > 0 else -1.0
    mdd = max_drawdown(equity)
    pos = sim["position"].to_numpy()
    sd = excess.std()
    out = {
        "total_return": total,
        "cagr": cagr,
        "vol_annual": float(net.std() * np.sqrt(ann)),
        "sharpe": float(excess.mean() / sd * np.sqrt(ann)) if sd > 0 else 0.0,
        "sortino": float(excess.mean() / downside * np.sqrt(ann)) if downside > 0 else 0.0,
        "max_drawdown": mdd,
        "calmar": float(cagr / -mdd) if mdd < 0 else np.nan,
        "turnover_annual": float(sim["turnover"].sum() / years),
        "costs_annual": float(sim["cost"].sum() / years),
        "pct_invested": float(np.mean(pos != 0)),
        "pct_long": float(np.mean(pos > 0)),
        "pct_short": float(np.mean(pos < 0)),
        "avg_gross_exposure": float(np.mean(np.abs(pos))),
        "avg_net_exposure": float(np.mean(pos)),
    }
    out.update(alpha_beta(net, market_returns, ann))
    return out


def degenerate_flags(m: dict, buy_and_hold: dict) -> list[str]:
    """
    Research warnings, not software errors: patterns under which a backtest's
    returns say little about predictive skill.
    """
    flags = []
    if m["pct_invested"] > 0.95 and m["pct_short"] == 0 and m["turnover_annual"] < 2:
        flags.append("almost always long (~buy-and-hold)")
    if m["turnover_annual"] == 0 and m["pct_invested"] == 0:
        flags.append("never invested")
    if m["beta"] > 0.8 and m["alpha_p"] > 0.05:
        flags.append("returns explained by market beta")
    if m["alpha_p"] > 0.05:
        flags.append("alpha not significant")
    if m["sharpe"] < buy_and_hold["sharpe"]:
        flags.append("Sharpe below buy-and-hold")
    if m["turnover_annual"] > 50:
        flags.append("very high turnover")
    return flags
