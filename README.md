# Kalshi Market Making Bot

Automated market maker for short-duration crypto Up/Down event contracts on
Kalshi. The bot posts resting limit bids on both sides of many concurrent
markets and earns from the aggregate distribution of outcomes rather than
from a guaranteed per-market spread. Currently focused on BTC across 5m,
15m, and 1h timeframes.

This started as a latency-arbitrage experiment against Polymarket's Up/Down
markets. Paper trading disproved the latency thesis, and the strategy
pivoted to market making on Kalshi. The market-making approach was
calibrated against a public reference bot's 3,425-trade history (mean
combined cost $0.996, 46.7% of markets with combined cost above $1.00) and
validated end-to-end in paper trading.

## What it demonstrates

- Async Python at scale: a single process running ~22 concurrent markets,
  multi-coroutine WebSocket consumers with reconnect, and a 500ms quoting
  loop.
- Decimal-only money handling. No floats anywhere in the price/PnL path.
- 11-check pre-trade risk pipeline plus a kill switch.
- Real exchange API integration with RSA-PSS request signing for Kalshi.
- Paper-trading harness with a fill simulator that runs the full
  production code path against live order books before any capital is at
  risk.
- Calibrated parameters backed by historical reference data, not guesses.

## Key features

- Multi-level grid quoting with configurable depth and spacing.
- Side-aware directional exposure caps (over-weight side gets blocked,
  under-weight side stays open so the book can self-correct).
- Per-market inventory and PnL tracking with price-dependent fees
  (triangular formula `2 * min(p, 1-p) * base_rate` per timeframe).
- Staggered market entry to prevent fill avalanches at startup.
- Dynamic grid level reduction on illiquid books to avoid wasted orders
  near the floor.
- Binance WebSocket reference price feed with primary plus fallback
  endpoint and exponential-backoff reconnect.
- Dry-run by default. Live mode requires an explicit `--live` flag.

## Tech stack

Python 3.13, `aiohttp`, `websockets`, `cryptography` (for RSA-PSS signing),
`pytest`. No frameworks, no ORM, no DB.

## Project structure

```
kalshi/
├── config/settings.py           Parameters (Decimal-based, never float)
├── src/
│   ├── auth/kalshi_auth.py      RSA-PSS request signing for Kalshi REST
│   ├── feeds/
│   │   ├── binance_feed.py      BTC reference price WebSocket
│   │   ├── kalshi_feed.py       Kalshi market discovery + book polling
│   │   ├── kalshi_ws.py         Kalshi WebSocket consumer
│   │   └── price_tracker.py     Bridges feeds, computes per-market returns
│   ├── engine/
│   │   ├── mm_engine.py         500ms quoting loop, the orchestrator
│   │   ├── spread.py            Grid pricing and fee math
│   │   ├── order_manager.py     Order lifecycle and dry-run client
│   │   ├── inventory.py         Per-market position and realized PnL
│   │   └── fill_monitor.py      Fill detection and market resolution
│   ├── execution/
│   │   ├── executor.py          MakerExecutor (places, updates, cancels)
│   │   ├── kalshi_client.py     REST client for Kalshi orders
│   │   └── position_tracker.py  Open/resolved positions and PnL
│   └── risk/
│       ├── risk_manager.py      11 pre-trade checks + kill switch
│       └── capital.py           Total/deployed/free capital
├── scripts/
│   ├── mm_paper_trade.py        Paper trader (full pipeline, simulated fills)
│   ├── mm_live_trade.py         Live trader (requires --live for real orders)
│   ├── observe.py               Logs live feed activity to disk
│   └── test_kalshi_auth.py      Auth smoke test
└── tests/                       Unit + integration tests
```

## Installation

Requires Python 3.13.

```bash
git clone <your-repo-url>
cd kalshi
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Environment variables

Copy `.env.example` to `.env` (or export the vars in your shell) and fill
in your Kalshi credentials:

| Variable | What it is |
|---|---|
| `KALSHI_API_KEY_ID` | Live API key UUID from your Kalshi account |
| `KALSHI_PRIVATE_KEY_PATH` | Absolute path to the live PEM private key |
| `KALSHI_DEMO_API_KEY_ID` | Demo API key UUID |
| `KALSHI_DEMO_PRIVATE_KEY_PATH` | Absolute path to the demo PEM private key |

Generate keys in your Kalshi account settings. Keep the PEM files outside
the repo. `.gitignore` excludes `*.pem` and `.env` as a backstop.

`config/settings.py` has a `KALSHI_USE_DEMO` flag that picks which key
set the bot loads at startup.

## Running locally

Run from the project root.

Tests:
```bash
python -m pytest tests/ -v
```

Paper trading (simulated fills, no Kalshi orders):
```bash
python -m scripts.mm_paper_trade --capital 5000 --duration 3600 \
       --assets btc --timeframes 5m,15m,1h
```

Auth smoke test (verifies your demo credentials and pulls account
balance):
```bash
python -m scripts.test_kalshi_auth
```

Live trading (real orders, real money):
```bash
python -m scripts.mm_live_trade --live --capital 500
```
The script refuses to start without an explicit `--live` or `--dry-run`
flag.

## Strategy notes

The original thesis was latency arbitrage: detect a price move on Binance,
take a Polymarket order before the market repriced. Paper trading showed
the available edge was eaten by fees, so the strategy was reworked into
market making.

The market-making thesis is that across hundreds of short-duration
markets, the aggregate distribution of outcomes covers the spread the bot
collects. Individual markets can have a combined two-sided cost above
$1.00 (a guaranteed loss in isolation) and the strategy can still print
positive aggregate PnL. The reference bot used to calibrate this had mean
combined cost $0.996 across 3,425 trades.

Fees on Kalshi are price-dependent (triangular, peaking at p=0.50) and
vary by timeframe. The bot applies the actual formula in both spread
calculation and realized-PnL bookkeeping.

## Paper trading results

The most extended clean run was 6.5 hours during US market hours
(2026-03-12, BTC-only, 5m+15m+1h, $5K capital). It closed at +$17,173 PnL
on 96 resolved markets (61.5% win rate, +343% ROI). Earlier evening-only
runs were flat or negative — confirming a strong time-of-day dependence
where mid-day volatility drives prices off $0.50 and creates the spread
the bot needs.

These are paper trading numbers. The fill simulator is optimistic
(immediate fill on bid >= best ask) and real execution will see queue
position effects, slippage, and partial fills. A reasonable expectation
for live performance is 20-30% of paper PnL. Live validation has not yet
been run at meaningful capital.

## What I learned

- **Decimal everywhere is non-negotiable** for monetary code. A single
  float multiplication in a fee path can produce a position size off by a
  rounding error that compounds across 10K+ orders.
- **WebSockets fail in interesting ways.** Survival of a 4-hour run
  required catching `WebSocketException` alongside `ConnectionError` /
  `OSError`, exponential backoff on reconnect, and a fallback endpoint.
- **Side-aware blocking matters.** Originally the directional-exposure
  check blocked both sides when the cap was hit, which made the bot
  unable to self-correct. Blocking only the over-weight side is the fix.
- **Startup is its own regime.** Onboarding 80 markets simultaneously
  caused a fill avalanche in the first 30 seconds. Staggered entry (2
  markets per cycle) flattened the curve.
- **The fill simulator is the strategy.** Most "alpha" turned out to live
  in how realistically you simulate queue position. Optimistic fills
  inflate paper PnL by 3-5x.
- **Calibrate against real data, not your own assumptions.** The
  combined-cost gate (block placement when up_bid + down_bid > $1.00)
  seemed obviously correct but cost real money in backtests. The
  reference bot ran without it.

## Future improvements

- Live execution validation at small capital across multiple market
  sessions.
- Multi-asset support (ETH, SOL, XRP). Discovery and feeds already
  generalize; just needs validation.
- Inventory-skew driven by live fill rate rather than running averages.
- Automated parameter recalibration from rolling fill data.
- Minimal CI pipeline (run pytest on push).

## License

MIT.
