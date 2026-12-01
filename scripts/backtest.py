#!/usr/bin/env python3
"""
Backtest saved walk-forward predictions (scripts/walk_forward.py output) against
trading benchmarks, under explicit execution and cost assumptions (backtest.py).
No model is retrained here.

Default view: next-open execution (executable), long/flat, 5 bps one-way costs,
clean walk-forward period (excludes the contaminated 2016-08 -> 2017-11 window).
Also reports Sharpe under every execution x position-mode combination and with
volatility targeting, so conclusions can be checked for sensitivity to assumptions.

Usage:
    uv run python scripts/backtest.py
    uv run python scripts/backtest.py --predictions results/WF1_relative_seed1_predictions.csv --cost-bps 2
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spy_return_prediction.backtest import (
    BacktestAssumptions,
    benchmark_signals,
    degenerate_flags,
    execution_returns,
    performance_metrics,
    positions_from_calls,
    simulate,
    size_by_volatility,
)
from spy_return_prediction.config import PipelineConfig
from spy_return_prediction.data import clean_spy_data, load_spy_data
from spy_return_prediction.features import engineer_features

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["Ridge", "LightGBM", "LSTM", "Logistic (balanced)", "LightGBM clf (balanced)", "LSTM clf (balanced)"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--predictions", default=str(ROOT / "results" / "WF1_relative_seed42_predictions.csv"))
    p.add_argument("--subset", choices=["clean", "all"], default="clean")
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--target-vol", type=float, default=0.10)
    args = p.parse_args()

    cfg = PipelineConfig()
    load = load_spy_data(cfg.synthetic, cfg.seed)
    if load.used_synthetic:
        print(f"ERROR: {load.source_note}", file=sys.stderr)
        return 1
    prices = clean_spy_data(load.df)  # full history: lookbacks and next-day fills need it
    trailing_vol = engineer_features(prices)[["Date", "rolling_vol_21"]]

    preds = pd.read_csv(args.predictions, parse_dates=["Date"])
    if args.subset == "clean":
        preds = preds[~preds["contaminated"]]
    bench_sig = benchmark_signals(prices)

    def build(execution: str) -> pd.DataFrame:
        frame = prices[["Date"]].copy()
        frame["fill_return"] = execution_returns(prices, execution)
        for name, sig in bench_sig.items():
            frame[f"call::{name}"] = sig
        frame = preds.merge(frame, on="Date", how="left", suffixes=("", "_bench"))
        frame = frame.merge(trailing_vol, on="Date", how="left")
        return frame[frame["fill_return"].notna()].reset_index(drop=True)

    results, base, daily = [], None, {}
    for execution in ("next_open", "close"):
        a = BacktestAssumptions(execution=execution, cost_bps=args.cost_bps)
        frame = build(execution)
        market = frame["fill_return"].to_numpy()
        names = list(bench_sig) + [m for m in MODELS if f"call::{m}" in frame]
        for mode in ("long_flat", "long_short", "voltarget_long_flat"):
            for name in names:
                if mode == "long_short" and name in ("Cash", "Buy-and-hold"):
                    continue
                calls = frame[f"call::{name}"].to_numpy(bool)
                if mode == "voltarget_long_flat":
                    pos = size_by_volatility(positions_from_calls(calls), frame["rolling_vol_21"].to_numpy(),
                                             args.target_vol, a.annualize_days, a.max_leverage)
                else:
                    pos = positions_from_calls(calls, mode)
                sim = simulate(pos, market, a)
                m = performance_metrics(sim, market, a)
                results.append({"execution": execution, "mode": mode, "strategy": name, **m})
                if execution == "next_open" and mode == "long_flat":
                    daily[f"net::{name}"] = sim["net"].to_numpy()
                    daily[f"position::{name}"] = sim["position"].to_numpy()
        if execution == "next_open":
            base = frame
    res = pd.DataFrame(results)
    out = ROOT / "results" / f"{Path(args.predictions).stem.replace('_predictions', '')}_backtest_{args.subset}.csv"
    res.to_csv(out, index=False)
    # Daily net returns and positions of the main view (next-open, long/flat), so
    # figures can be drawn from results/ without re-running anything.
    daily_out = out.with_name(out.stem + "_daily.csv")
    pd.concat([base[["Date", "fold"]], pd.DataFrame(daily)], axis=1).to_csv(daily_out, index=False)

    span = f"{base['Date'].min():%Y-%m-%d}..{base['Date'].max():%Y-%m-%d}"
    print(f"Predictions: {Path(args.predictions).name} | subset={args.subset} | {len(base)} trading days {span}")
    print(f"Costs {args.cost_bps:g} bps one-way per unit traded; short borrow 25 bps/yr; cash rate 0 "
          f"(Sharpe = raw return / vol). Prices appear dividend-adjusted.\n")

    main_view = res[(res.execution == "next_open") & (res["mode"] == "long_flat")]
    bh = main_view[main_view.strategy == "Buy-and-hold"].iloc[0].to_dict()
    print("NEXT-OPEN execution, LONG/FLAT (executable):")
    print(f"{'Strategy':26s} {'CAGR':>7s} {'Vol':>6s} {'Sharpe':>7s} {'Sortino':>8s} {'MaxDD':>7s} {'Calmar':>7s} "
          f"{'%In':>5s} {'Turn/yr':>8s} {'Cost/yr':>8s} {'Beta':>5s} {'Alpha/yr':>9s} {'t':>6s}  Flags")
    for _, r in main_view.iterrows():
        # Buy-and-hold is the reference itself (its "alpha" is just the one-off entry
        # cost regressed on its own returns), and Cash is trivially flat.
        flags = "(benchmark)" if r.strategy in ("Buy-and-hold", "Cash") else \
            "; ".join(degenerate_flags(r.to_dict(), bh))
        print(f"{r.strategy:26s} {r.cagr:7.2%} {r.vol_annual:6.1%} {r.sharpe:7.3f} {r.sortino:8.3f} "
              f"{r.max_drawdown:7.1%} {r.calmar:7.2f} {r.pct_invested:5.0%} {r.turnover_annual:8.1f} "
              f"{r.costs_annual:8.2%} {r.beta:5.2f} {r.alpha_annual:9.2%} {r.alpha_t:6.2f}  {flags}")

    print("\nSENSITIVITY -- Sharpe (alpha t-stat) by execution and position mode:")
    piv = res.assign(cell=res.apply(lambda r: f"{r.sharpe:6.3f} ({r.alpha_t:5.2f})", axis=1))
    table = piv.pivot_table(index="strategy", columns=["execution", "mode"], values="cell", aggfunc="first")
    order = [s for s in main_view.strategy if s in table.index]
    with pd.option_context("display.width", 220, "display.max_columns", 10):
        print(table.loc[order].fillna(""))
    print(f"\nSaved: {out.relative_to(ROOT)}, {daily_out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
