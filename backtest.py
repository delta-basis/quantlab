"""Vectorized single-asset backtest engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import _f, compute_metrics
from .strategies import BuyAndHold, Strategy


@dataclass
class BacktestResult:
    strategy: str
    equity: pd.Series
    returns: pd.Series
    positions: pd.Series
    metrics: dict
    benchmark: dict

    def summary(self) -> dict:
        return {"strategy": self.strategy, "metrics": self.metrics, "benchmark": self.benchmark}


def validate_prices(prices: pd.Series) -> pd.Series:
    if not isinstance(prices, pd.Series):
        prices = pd.Series(prices, dtype=float)
    prices = prices.astype(float)
    if len(prices) < 2:
        raise ValueError("need at least 2 prices")
    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("prices contain NaN or infinite values")
    if (prices <= 0).any():
        raise ValueError("prices must be positive")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("price index must be sorted in increasing order")
    return prices


def run_backtest(
    prices: pd.Series,
    strategy: Strategy,
    cost_bps: float = 5.0,
    initial_capital: float = 100_000.0,
    execution_lag: int = 1,
    periods_per_year: int = 252,
) -> BacktestResult:
    """Run a strategy over a price series.

    Timing: the strategy decides a target position at the close of bar t. With
    execution_lag=1 that position is entered at that same close and earns the
    return of bar t+1. Use execution_lag=2 to model trading a bar later, which
    is the safer assumption if you cannot trade the close you computed on.

    Costs: every unit of position change costs cost_bps basis points of
    notional. Flipping from long to short (turnover 2) costs twice as much.
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if execution_lag < 1:
        raise ValueError("execution_lag must be at least 1 (no lookahead allowed)")

    prices = validate_prices(prices)
    target = strategy.positions(prices).reindex(prices.index).fillna(0.0).clip(-1.0, 1.0)
    position = target.shift(execution_lag).fillna(0.0)

    asset_ret = prices.pct_change().fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    costs = turnover * cost_bps / 1e4
    strat_ret = position * asset_ret - costs

    equity = initial_capital * (1.0 + strat_ret).cumprod()
    metrics = compute_metrics(strat_ret, periods_per_year)

    active = position != 0
    metrics["exposure"] = _f(active.mean())
    metrics["trades"] = int((turnover > 0).sum())
    metrics["annual_turnover"] = _f(turnover.sum() / (len(prices) / periods_per_year))
    metrics["hit_rate"] = _f((strat_ret[active] > 0).mean()) if active.any() else 0.0
    metrics["final_equity"] = _f(equity.iloc[-1])

    bench = compute_metrics(BuyAndHold().positions(prices) * asset_ret, periods_per_year)

    return BacktestResult(
        strategy=strategy.name,
        equity=equity,
        returns=strat_ret,
        positions=position,
        metrics=metrics,
        benchmark=bench,
    )
