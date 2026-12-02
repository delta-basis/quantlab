"""Parameter search with an out-of-sample holdout.

Picking the best parameters on the same data you report results on is how
backtests lie. This module ranks parameter sets on the training window only and
then reports how the winner did on data it never saw.
"""

from __future__ import annotations

import itertools
import statistics

import pandas as pd

from .backtest import run_backtest, validate_prices
from .metrics import METRIC_NAMES, compute_metrics
from .strategies import build_strategy


def _period(idx: pd.Index) -> list[str]:
    def fmt(x):
        return x.strftime("%Y-%m-%d") if isinstance(x, pd.Timestamp) else str(x)

    return [fmt(idx[0]), fmt(idx[-1])]


def grid_search(
    prices: pd.Series,
    strategy: str,
    grid: dict[str, list],
    metric: str = "sharpe",
    train_frac: float = 0.7,
    cost_bps: float = 5.0,
    execution_lag: int = 1,
    top_n: int = 5,
    max_combinations: int = 500,
) -> dict:
    if metric not in METRIC_NAMES:
        raise ValueError(f"metric must be one of {list(METRIC_NAMES)}")
    if not 0.1 <= train_frac <= 0.9:
        raise ValueError("train_frac must be between 0.1 and 0.9")
    if not grid or any(len(v) == 0 for v in grid.values()):
        raise ValueError("grid needs at least one parameter and every parameter needs at least one value")

    prices = validate_prices(prices)
    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys)))
    if len(combos) > max_combinations:
        raise ValueError(f"grid has {len(combos)} combinations, limit is {max_combinations}")

    split = int(len(prices) * train_frac)
    if split < 2 or len(prices) - split < 2:
        raise ValueError("not enough data for a train/test split")

    rows, skipped = [], 0
    for combo in combos:
        params = dict(zip(keys, combo))
        try:
            strat = build_strategy(strategy, params)
        except ValueError:
            skipped += 1
            continue
        # Run on the full series so indicators are warm at the start of the test
        # window. Positions are causal, so this does not leak test data into training.
        res = run_backtest(prices, strat, cost_bps=cost_bps, execution_lag=execution_lag)
        rows.append(
            {
                "params": params,
                "train": compute_metrics(res.returns.iloc[:split]),
                "test": compute_metrics(res.returns.iloc[split:]),
            }
        )

    if not rows:
        raise ValueError("no valid parameter combinations in grid")

    rows.sort(key=lambda r: r["train"][metric], reverse=True)
    best = rows[0]
    return {
        "metric": metric,
        "train_period": _period(prices.index[:split]),
        "test_period": _period(prices.index[split:]),
        "evaluated": len(rows),
        "skipped_invalid": skipped,
        "best": best,
        "top": rows[:top_n],
        "overfit_gap": round(best["train"][metric] - best["test"][metric], 6),
        "median_test_score_all": round(statistics.median(r["test"][metric] for r in rows), 6),
    }
