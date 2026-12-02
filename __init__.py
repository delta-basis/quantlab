"""quantlab: a small, honest backtesting engine with a REST API."""

from .backtest import BacktestResult, run_backtest
from .metrics import compute_metrics
from .optimize import grid_search
from .strategies import build_strategy, describe_strategies

__all__ = [
    "BacktestResult",
    "run_backtest",
    "compute_metrics",
    "grid_search",
    "build_strategy",
    "describe_strategies",
]
__version__ = "0.1.0"
