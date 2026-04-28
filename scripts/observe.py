"""
Observation script — runs all three feeds and logs snapshots to CSV.

Ties together BinanceFeed + PolymarketFeed + PriceTracker, periodically
syncs markets, and writes one row per market per snapshot interval.

Usage:
    cd kalshi
    python -m scripts.observe            # default 5s interval, output to data/
    python -m scripts.observe --interval 2 --duration 300 --out observations.csv
"""

import argparse
import asyncio
import csv
import logging
import os
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

# Allow running from the project root or src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from config.settings import LOG_FORMAT, LOG_DATE_FORMAT, GAMMA_POLL_INTERVAL_S
from src.feeds.binance_feed import BinanceFeed
from src.feeds.polymarket_feed import PolymarketFeed
from src.feeds.price_tracker import PriceTracker

logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "timestamp_utc",
    "btc_price",
    "btc_feed_healthy",
    "condition_id",
    "strike_price",
    "open_price",
    "current_return_pct",
    "btc_above_strike",
    "time_elapsed_pct",
    "market_end_time",
    "yes_best_bid",
    "yes_best_ask",
    "yes_best_bid_size",
    "yes_best_ask_size",
    "no_best_bid",
    "no_best_ask",
    "no_best_bid_size",
    "no_best_ask_size",
]


def _dec(v) -> str:
    """Format a Decimal or None for CSV."""
    if v is None:
        return ""
    return str(v)


async def run_observer(interval_s: float, duration_s: float, csv_path: str):
    tracker = PriceTracker()
    binance = BinanceFeed(on_price=tracker.on_price)
    poly = PolymarketFeed()

    # Start feeds
    binance_task = asyncio.create_task(binance.start())
    poly_task = asyncio.create_task(poly.start())

    # Wait for initial data
    logger.info("Waiting for feeds to connect...")
    await asyncio.sleep(5)
    tracker.sync_markets(poly.markets)

    # Open CSV
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0

    csvfile = open(csv_path, "a", newline="")
    writer = csv.DictWriter(csvfile, fieldnames=CSV_COLUMNS)
    if not file_exists:
        writer.writeheader()

    rows_written = 0
    start = time.time()
    sync_counter = 0
    sync_every = max(1, int(GAMMA_POLL_INTERVAL_S / interval_s))

    logger.info(
        "Observing — interval=%.1fs, duration=%.0fs, csv=%s",
        interval_s, duration_s, csv_path,
    )

    try:
        while time.time() - start < duration_s:
            sync_counter += 1
            if sync_counter % sync_every == 0:
                tracker.sync_markets(poly.markets)

            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            btc_price = tracker.current_price
            healthy = binance.is_healthy

            snapshots = tracker.snapshots
            poly_markets = poly.markets

            if not snapshots:
                # Still log a heartbeat row even with no markets
                writer.writerow({
                    "timestamp_utc": now_utc,
                    "btc_price": _dec(btc_price),
                    "btc_feed_healthy": healthy,
                    "condition_id": "",
                    "strike_price": "",
                    "open_price": "",
                    "current_return_pct": "",
                    "btc_above_strike": "",
                    "time_elapsed_pct": "",
                    "market_end_time": "",
                    "yes_best_bid": "",
                    "yes_best_ask": "",
                    "yes_best_bid_size": "",
                    "yes_best_ask_size": "",
                    "no_best_bid": "",
                    "no_best_ask": "",
                    "no_best_bid_size": "",
                    "no_best_ask_size": "",
                })
                rows_written += 1
            else:
                for cid, snap in snapshots.items():
                    mkt = poly_markets.get(cid)
                    yes_book = mkt.yes_book if mkt else None
                    no_book = mkt.no_book if mkt else None

                    writer.writerow({
                        "timestamp_utc": now_utc,
                        "btc_price": _dec(btc_price),
                        "btc_feed_healthy": healthy,
                        "condition_id": cid,
                        "strike_price": _dec(snap.strike_price),
                        "open_price": _dec(snap.open_price),
                        "current_return_pct": _dec(
                            (snap.current_return * 100).quantize(Decimal("0.0001"))
                        ) if snap.current_return else "0",
                        "btc_above_strike": snap.btc_above_strike,
                        "time_elapsed_pct": _dec(snap.time_elapsed_pct),
                        "market_end_time": snap.market_end_time.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "yes_best_bid": _dec(yes_book.best_bid) if yes_book else "",
                        "yes_best_ask": _dec(yes_book.best_ask) if yes_book else "",
                        "yes_best_bid_size": _dec(yes_book.best_bid_size) if yes_book else "",
                        "yes_best_ask_size": _dec(yes_book.best_ask_size) if yes_book else "",
                        "no_best_bid": _dec(no_book.best_bid) if no_book else "",
                        "no_best_ask": _dec(no_book.best_ask) if no_book else "",
                        "no_best_bid_size": _dec(no_book.best_bid_size) if no_book else "",
                        "no_best_ask_size": _dec(no_book.best_ask_size) if no_book else "",
                    })
                    rows_written += 1

            csvfile.flush()
            elapsed = time.time() - start
            remaining = duration_s - elapsed
            if rows_written % 20 == 0:
                logger.info(
                    "%d rows written | %d markets | BTC=$%s | %.0fs remaining",
                    rows_written, len(snapshots), btc_price, remaining,
                )

            await asyncio.sleep(interval_s)

    except asyncio.CancelledError:
        logger.info("Observer cancelled")
    finally:
        csvfile.close()
        logger.info("CSV closed — %d total rows written to %s", rows_written, csv_path)
        await binance.stop()
        await poly.stop()
        await asyncio.gather(binance_task, poly_task, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description="Observe feeds and log to CSV")
    parser.add_argument(
        "--interval", type=float, default=5.0,
        help="Seconds between snapshots (default: 5)",
    )
    parser.add_argument(
        "--duration", type=float, default=600.0,
        help="Total observation duration in seconds (default: 600)",
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Output CSV path (default: data/observe_YYYYMMDD_HHMMSS.csv)",
    )
    args = parser.parse_args()

    if args.out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out = os.path.join(
            os.path.dirname(__file__), "..", "data", f"observe_{ts}.csv"
        )

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    asyncio.run(run_observer(args.interval, args.duration, args.out))


if __name__ == "__main__":
    main()
