"""Performance metrics computed from a series of periodic returns."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

METRIC_NAMES = (
    "total_return",
    "cagr",
    "annual_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
)


def _f(x: float) -> float:
    x = float(x)
    return round(x, 6) if math.isfinite(x) else 0.0


def compute_metrics(returns: pd.Series, periods_per_year: int = 252, risk_free: float = 0.0) -> dict:
    """All metrics are annualized where it makes sense. risk_free is an annual rate."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n == 0:
        return {k: 0.0 for k in METRIC_NAMES}

    growth = np.cumprod(1.0 + r)
    end = growth[-1]
    total = end - 1.0
    years = n / periods_per_year
    cagr = end ** (1.0 / years) - 1.0 if end > 0 else -1.0

    std = r.std(ddof=1) if n > 1 else 0.0
    vol = std * math.sqrt(periods_per_year)

    excess = r - risk_free / periods_per_year
    sharpe = excess.mean() / std * math.sqrt(periods_per_year) if std > 0 else 0.0

    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    sortino = excess.mean() / downside * math.sqrt(periods_per_year) if downside > 0 else 0.0

    curve = np.concatenate([[1.0], growth])
    max_dd = float(np.min(curve / np.maximum.accumulate(curve) - 1.0))
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    return {
        "total_return": _f(total),
        "cagr": _f(cagr),
        "annual_vol": _f(vol),
        "sharpe": _f(sharpe),
        "sortino": _f(sortino),
        "max_drawdown": _f(max_dd),
        "calmar": _f(calmar),
    }
