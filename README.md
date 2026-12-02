# quantlab

A small backtesting engine with a REST API, written in Python. No frontend.

You give it a price series (your own, a CSV, or synthetic) and a strategy. It simulates trading, charges transaction costs, and reports Sharpe, Sortino, max drawdown, Calmar and more next to a buy-and-hold benchmark. It can also search strategy parameters and tell you how the winner did on data it never saw.

The point of the project is not to find a money-printing strategy. It is to make backtests hard to fool yourself with.

## What makes it different from a tutorial backtester

- **No lookahead by construction.** Strategies only see data up to the close of bar `t`. The engine delays execution itself (`execution_lag >= 1`, enforced), so a strategy cannot peek at the bar it trades on. This is covered by tests.
- **Costs are on by default.** 5 bps per unit of position change. Flipping long to short costs double.
- **Out-of-sample parameter search.** `optimize` ranks parameters on a training window only, then reports the winner's score on a held-out test window, the gap between the two, and the median test score across all combinations so you can see if the "best" result is just luck.
- **Synthetic data with a regime-switching model**, because plain random walks have nothing for a trend strategy to find.


## Honest limitations

- Single asset, daily bars, one position at a time.
- Costs are a flat basis-point charge. No slippage model, market impact, borrow fees or financing cost on shorts.
- With `execution_lag=1` the engine assumes you can trade at the same close the signal was computed on. Use `--lag 2` for a stricter assumption.
- Default demo data is synthetic. On random data, most simple strategies do not beat buy-and-hold after costs, and that is the correct result. Do not read synthetic backtests as evidence a strategy works.
- Grid search over many parameters will still find lucky winners. Watch the gap and the median test score.

## License

MIT
