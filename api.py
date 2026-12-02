"""REST API. Run with: uvicorn quantlab.api:app"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from . import __version__
from .backtest import run_backtest
from .data import generate_gbm, generate_regimes
from .optimize import grid_search
from .strategies import build_strategy, describe_strategies

app = FastAPI(
    title="quantlab",
    version=__version__,
    description="Backtest simple trading strategies and test parameters out of sample.",
)

MAX_WORK = 5_000_000  # prices x grid combinations, keeps /optimize responsive


class SyntheticSpec(BaseModel):
    kind: Literal["gbm", "regimes"] = "gbm"
    n_days: int = Field(756, ge=30, le=50_000)
    mu: float = Field(0.08, ge=-1.0, le=2.0)
    sigma: float = Field(0.20, gt=0.0, le=5.0)
    seed: int | None = 42


class PriceInput(BaseModel):
    prices: list[float] | None = Field(None, min_length=2, max_length=100_000)
    dates: list[str] | None = None
    synthetic: SyntheticSpec | None = None

    @model_validator(mode="after")
    def _one_source(self):
        if self.prices is not None and self.synthetic is not None:
            raise ValueError("provide either 'prices' or 'synthetic', not both")
        if self.prices is None and self.synthetic is None:
            self.synthetic = SyntheticSpec()
        if self.dates is not None and (self.prices is None or len(self.dates) != len(self.prices)):
            raise ValueError("'dates' must have the same length as 'prices'")
        return self

    def to_series(self) -> pd.Series:
        if self.prices is not None:
            idx = pd.to_datetime(self.dates) if self.dates else pd.RangeIndex(len(self.prices))
            return pd.Series(self.prices, index=idx, name="close")
        s = self.synthetic
        if s.kind == "regimes":
            return generate_regimes(s.n_days, seed=s.seed)
        return generate_gbm(s.n_days, mu=s.mu, sigma=s.sigma, seed=s.seed)


class BacktestRequest(PriceInput):
    strategy: str = "sma_crossover"
    params: dict = Field(default_factory=dict)
    cost_bps: float = Field(5.0, ge=0.0, le=1000.0)
    initial_capital: float = Field(100_000.0, gt=0.0)
    execution_lag: int = Field(1, ge=1, le=20)
    include_curve: bool = False


class OptimizeRequest(PriceInput):
    strategy: str = "sma_crossover"
    grid: dict[str, list]
    metric: str = "sharpe"
    train_frac: float = Field(0.7, ge=0.1, le=0.9)
    cost_bps: float = Field(5.0, ge=0.0, le=1000.0)
    execution_lag: int = Field(1, ge=1, le=20)
    top_n: int = Field(5, ge=1, le=50)
    max_combinations: int = Field(200, ge=1, le=500)


def _curve(equity: pd.Series, max_points: int = 500) -> list[dict]:
    step = max(1, len(equity) // max_points)
    sampled = equity.iloc[::step]
    if sampled.index[-1] != equity.index[-1]:
        sampled = pd.concat([sampled, equity.iloc[[-1]]])
    return [
        {"date": i.strftime("%Y-%m-%d") if isinstance(i, pd.Timestamp) else str(i), "equity": round(float(v), 2)}
        for i, v in sampled.items()
    ]


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/strategies")
def strategies():
    return describe_strategies()


@app.post("/backtest")
def backtest(req: BacktestRequest):
    prices = req.to_series()
    strat = build_strategy(req.strategy, req.params)
    res = run_backtest(
        prices,
        strat,
        cost_bps=req.cost_bps,
        initial_capital=req.initial_capital,
        execution_lag=req.execution_lag,
    )
    out = {**res.summary(), "params": req.params, "n_prices": len(prices)}
    if req.include_curve:
        out["equity_curve"] = _curve(res.equity)
    return out


@app.post("/optimize")
def optimize(req: OptimizeRequest):
    prices = req.to_series()
    combos = 1
    for v in req.grid.values():
        combos *= max(1, len(v))
    if len(prices) * combos > MAX_WORK:
        raise ValueError(f"request too large ({len(prices)} prices x {combos} combinations)")
    return grid_search(
        prices,
        req.strategy,
        req.grid,
        metric=req.metric,
        train_frac=req.train_frac,
        cost_bps=req.cost_bps,
        execution_lag=req.execution_lag,
        top_n=req.top_n,
        max_combinations=req.max_combinations,
    )
