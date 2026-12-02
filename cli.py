"""Command line interface: python -m quantlab <command>"""

from __future__ import annotations

import argparse
import json
import sys

from .backtest import run_backtest
from .data import generate_gbm, generate_regimes, load_csv
from .optimize import grid_search
from .strategies import build_strategy, describe_strategies


def _kv(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected key=value, got '{item}'")
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _prices(args):
    if args.csv:
        return load_csv(args.csv)
    if args.kind == "regimes":
        return generate_regimes(args.n_days, seed=args.seed)
    return generate_gbm(args.n_days, seed=args.seed)


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--csv", help="CSV with date and close columns. Default: synthetic data")
    p.add_argument("--kind", choices=["gbm", "regimes"], default="regimes", help="synthetic data model")
    p.add_argument("--n-days", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--lag", type=int, default=1, help="execution lag in bars (>= 1)")


def _row(label: str, m: dict) -> str:
    return (
        f"{label:<14}{m['total_return']:>10.1%}{m['cagr']:>9.1%}{m['annual_vol']:>9.1%}"
        f"{m['sharpe']:>8.2f}{m['sortino']:>9.2f}{m['max_drawdown']:>10.1%}{m['calmar']:>8.2f}"
    )


HEADER = f"{'':<14}{'total':>10}{'cagr':>9}{'vol':>9}{'sharpe':>8}{'sortino':>9}{'max dd':>10}{'calmar':>8}"


def cmd_backtest(args) -> None:
    strat = build_strategy(args.strategy, _kv(args.param))
    res = run_backtest(_prices(args), strat, cost_bps=args.cost_bps, execution_lag=args.lag)
    if args.json:
        print(json.dumps(res.summary(), indent=2))
        return
    print(HEADER)
    print(_row(args.strategy, res.metrics))
    print(_row("buy_and_hold", res.benchmark))
    m = res.metrics
    print(f"\ntrades={m['trades']}  exposure={m['exposure']:.0%}  hit_rate={m['hit_rate']:.0%}  final_equity={m['final_equity']:,.0f}")


def cmd_optimize(args) -> None:
    grid = {k: v if isinstance(v, list) else [v] for k, v in _kv(args.grid).items()}
    out = grid_search(
        _prices(args), args.strategy, grid, metric=args.metric,
        train_frac=args.train_frac, cost_bps=args.cost_bps, execution_lag=args.lag,
    )
    if args.json:
        print(json.dumps(out, indent=2))
        return
    print(f"train {out['train_period'][0]} to {out['train_period'][1]}   test {out['test_period'][0]} to {out['test_period'][1]}")
    print(f"evaluated={out['evaluated']} skipped={out['skipped_invalid']}  metric={out['metric']}\n")
    for r in out["top"]:
        print(f"{json.dumps(r['params']):<40} train={r['train'][args.metric]:>7.2f}  test={r['test'][args.metric]:>7.2f}")
    print(f"\nbest train vs test gap: {out['overfit_gap']:.2f}   median test score across all: {out['median_test_score_all']:.2f}")


def cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("quantlab.api:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quantlab", description="Backtest strategies and test parameters out of sample.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("strategies", help="list strategies and default params")

    b = sub.add_parser("backtest", help="run one backtest")
    b.add_argument("--strategy", default="sma_crossover")
    b.add_argument("--param", action="append", help="key=value, repeatable")
    b.add_argument("--json", action="store_true")
    _add_data_args(b)

    o = sub.add_parser("optimize", help="grid search with train/test split")
    o.add_argument("--strategy", default="sma_crossover")
    o.add_argument("--grid", action="append", required=True, help='key=[v1,v2,...], repeatable')
    o.add_argument("--metric", default="sharpe")
    o.add_argument("--train-frac", type=float, default=0.7)
    o.add_argument("--json", action="store_true")
    _add_data_args(o)

    s = sub.add_parser("serve", help="start the REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "strategies":
            print(json.dumps(describe_strategies(), indent=2))
        elif args.cmd == "backtest":
            cmd_backtest(args)
        elif args.cmd == "optimize":
            cmd_optimize(args)
        elif args.cmd == "serve":
            cmd_serve(args)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
