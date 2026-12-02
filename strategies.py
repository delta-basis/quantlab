"""Trading strategies.

A strategy turns a price series into a *target position* per bar in [-1, 1],
using only information available at that bar's close. The backtest engine is
responsible for delaying execution, so strategies cannot cheat by accident.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd


class Strategy:
    name = "base"
    description = ""

    def positions(self, prices: pd.Series) -> pd.Series:  # pragma: no cover
        raise NotImplementedError


@dataclass
class BuyAndHold(Strategy):
    name = "buy_and_hold"
    description = "Always fully long. The benchmark everything else has to beat."

    def positions(self, prices: pd.Series) -> pd.Series:
        return pd.Series(1.0, index=prices.index)


@dataclass
class SMACrossover(Strategy):
    fast: int = 20
    slow: int = 50
    long_short: bool = False

    name = "sma_crossover"
    description = "Long when the fast moving average is above the slow one, otherwise flat (or short)."

    def __post_init__(self) -> None:
        if self.fast < 1 or self.slow < 1:
            raise ValueError("fast and slow must be positive")
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")

    def positions(self, prices: pd.Series) -> pd.Series:
        fast = prices.rolling(self.fast).mean()
        slow = prices.rolling(self.slow).mean()
        off = -1.0 if self.long_short else 0.0
        pos = pd.Series(np.where(fast > slow, 1.0, off), index=prices.index)
        return pos.where(slow.notna(), 0.0)


@dataclass
class Momentum(Strategy):
    lookback: int = 60
    long_short: bool = False

    name = "momentum"
    description = "Time-series momentum: long if the trailing return is positive, otherwise flat (or short)."

    def __post_init__(self) -> None:
        if self.lookback < 1:
            raise ValueError("lookback must be positive")

    def positions(self, prices: pd.Series) -> pd.Series:
        ret = prices.pct_change(self.lookback)
        off = -1.0 if self.long_short else 0.0
        pos = pd.Series(np.where(ret > 0, 1.0, off), index=prices.index)
        return pos.where(ret.notna(), 0.0)


@dataclass
class MeanReversion(Strategy):
    window: int = 20
    entry_z: float = 2.0
    exit_z: float = 0.5
    long_short: bool = True

    name = "mean_reversion"
    description = "Fade z-score extremes: enter at +/- entry_z, exit once price is within exit_z of its rolling mean."

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError("window must be at least 2")
        if self.entry_z <= 0:
            raise ValueError("entry_z must be positive")
        if not 0 <= self.exit_z < self.entry_z:
            raise ValueError("exit_z must satisfy 0 <= exit_z < entry_z")

    def positions(self, prices: pd.Series) -> pd.Series:
        mean = prices.rolling(self.window).mean()
        std = prices.rolling(self.window).std().replace(0.0, np.nan)
        z = ((prices - mean) / std).to_numpy()
        out = np.zeros(len(z))
        state = 0.0
        for i, zi in enumerate(z):
            if np.isnan(zi):
                state = 0.0
            elif state == 0.0:
                if zi <= -self.entry_z:
                    state = 1.0
                elif zi >= self.entry_z and self.long_short:
                    state = -1.0
            elif state > 0 and zi >= -self.exit_z:
                state = 0.0
            elif state < 0 and zi <= self.exit_z:
                state = 0.0
            out[i] = state
        return pd.Series(out, index=prices.index)


STRATEGIES = {cls.name: cls for cls in (BuyAndHold, SMACrossover, Momentum, MeanReversion)}


def build_strategy(name: str, params: dict | None = None) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy '{name}'. Available: {sorted(STRATEGIES)}")
    try:
        return STRATEGIES[name](**(params or {}))
    except TypeError as e:
        raise ValueError(f"invalid params for '{name}': {e}") from e


def describe_strategies() -> list[dict]:
    out = []
    for name, cls in STRATEGIES.items():
        out.append(
            {
                "name": name,
                "description": cls.description,
                "params": {f.name: f.default for f in fields(cls)},
            }
        )
    return out
