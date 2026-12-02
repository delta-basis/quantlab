"""Price data: synthetic generators and a CSV loader."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def generate_gbm(
    n_days: int = 756,
    mu: float = 0.08,
    sigma: float = 0.20,
    s0: float = 100.0,
    seed: int | None = None,
    start: str = "2020-01-01",
) -> pd.Series:
    """Geometric Brownian motion daily closes. mu and sigma are annualized."""
    if n_days < 2:
        raise ValueError("n_days must be at least 2")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    shocks = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), n_days)
    prices = s0 * np.exp(np.cumsum(shocks))
    idx = pd.bdate_range(start, periods=n_days)
    return pd.Series(prices, index=idx, name="close")


def generate_regimes(
    n_days: int = 756,
    s0: float = 100.0,
    seed: int | None = None,
    start: str = "2020-01-01",
    persistence: float = 0.99,
) -> pd.Series:
    """Two-state Markov regime model: calm bull market vs. volatile bear market.

    Trend-following has something to find here, unlike in plain GBM where the
    returns are independent and no signal can beat luck in expectation.
    """
    if n_days < 2:
        raise ValueError("n_days must be at least 2")
    if not 0.5 <= persistence < 1.0:
        raise ValueError("persistence must be in [0.5, 1)")
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    params = {0: (0.18, 0.12), 1: (-0.12, 0.30)}  # (mu, sigma) per regime
    state = 0
    rets = np.empty(n_days)
    for i in range(n_days):
        if rng.random() > persistence:
            state = 1 - state
        mu, sigma = params[state]
        rets[i] = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt))
    idx = pd.bdate_range(start, periods=n_days)
    return pd.Series(s0 * np.exp(np.cumsum(rets)), index=idx, name="close")


def load_csv(path: str, price_col: str = "close", date_col: str = "date") -> pd.Series:
    """Load a close-price series from a CSV with a date column and a price column."""
    df = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}
    d = cols.get(date_col.lower())
    p = cols.get(price_col.lower()) or cols.get("adj close")
    if d is None:
        raise ValueError(f"CSV has no '{date_col}' column. Columns: {list(df.columns)}")
    if p is None:
        raise ValueError(f"CSV has no '{price_col}' column. Columns: {list(df.columns)}")
    s = pd.Series(
        pd.to_numeric(df[p], errors="coerce").to_numpy(),
        index=pd.to_datetime(df[d], errors="coerce"),
        name="close",
    )
    s = s[s.index.notna()].dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if len(s) < 2:
        raise ValueError("CSV needs at least 2 valid rows")
    return s
