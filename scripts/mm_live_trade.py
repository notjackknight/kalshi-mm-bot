"""
Market Making Live Trader — real order placement on Kalshi.

Uses KalshiClient for real orders + FillMonitor for fill detection.
Supports --dry-run mode (DryRunOrderClient) for testing without real orders.

Usage:
    # Dry-run (no real orders, tests wiring):
    python -m scripts.mm_live_trade --dry-run --capital 500 --assets btc --timeframes 15m

    # Live trading (requires --live flag + funded account):
    python -m scripts.mm_live_trade --live --capital 500 --duration 28800 --assets btc --timeframes 15m
"""

import argparse
import asyncio
import csv
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import (
    INITIAL_CAPITAL,
    SCANNER_ASSETS,
    SCANNER_TIMEFRAMES,
)
from src.auth.kalshi_auth import load_from_env
from src.engine.fill_monitor import FillMonitor
from src.engine.inventory import InventoryTracker
from src.engine.mm_engine import MarketMakingEngine
from src.engine.order_manager import DryRunOrderClient, OrderManager
from src.execution.executor import MakerExecutor
from src.execution.kalshi_client import KalshiClient
from src.execution.position_tracker import PositionTracker
from src.feeds.binance_feed import BinanceFeed
from src.feeds.kalshi_feed import KalshiFeed
from src.feeds.price_tracker import PriceTracker
from src.risk.capital import CapitalTracker
from src.risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "output"
SUMMARY_INTERVAL_S = 300  # 5 minutes


# ---------------------------------------------------------------------------
# Main Live Trader
# ---------------------------------------------------------------------------

class MMLiveTrader:
    """
    Live market making trader for Kalshi.

    Uses KalshiClient for real order placement (or DryRunOrderClient in dry-run mode).
    FillMonitor detects fills via API polling and handles market resolutions.
    """

    def __init__(
        self,
        initial_capital: Decimal,
        assets: list[str],
        timeframes: list[str],
        duration_s: Optional[int] = None,
        csv_path: Optional[str] = None,
        live: bool = False,
    ):
        self._initial_capital = initial_capital
        self._assets = assets
        self._timeframes = timeframes
        self._duration_s = duration_s
        self._live = live
        self._start_time: Optional[float] = None

        # CSV setup
        if csv_path is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            prefix = "mm_live" if live else "mm_dryrun"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = str(OUTPUT_DIR / f"{prefix}_{ts}.csv")
        self._csv_path = csv_path
        self._csv_file = None
        self._csv_writer = None
        self._cumulative_pnl = Decimal("0")

        # Components (initialized in _build)
        self._capital: Optional[CapitalTracker] = None
        self._inventory: Optional[InventoryTracker] = None
        self._positions: Optional[PositionTracker] = None
        self._risk: Optional[RiskManager] = None
        self._order_client = None  # KalshiClient or DryRunOrderClient
        self._order_mgr: Optional[OrderManager] = None
        self._executor: Optional[MakerExecutor] = None
        self._price_tracker: Optional[PriceTracker] = None
        self._binance: Optional[BinanceFeed] = None
        self._kalshi_feed: Optional[KalshiFeed] = None
        self._engine: Optional[MarketMakingEngine] = None
        self._fill_monitor: Optional[FillMonitor] = None
        self._tasks: list[asyncio.Task] = []
        self._stopping = False

    # ------------------------------------------------------------------
    # CSV logging callbacks
    # ------------------------------------------------------------------

    def _on_fill(self, market_id: str, side: str, qty: Decimal, price: Decimal):
        """Called by FillMonitor when a fill is detected."""
        self._log_csv_event(
            market_id=market_id,
            event_type="fill",
            side=side,
            price=price,
            quantity=qty,
            pnl=Decimal("0"),
        )

    def _on_resolution(self, market_id: str, winning_side: str, pnl: Decimal):
        """Called by FillMonitor when a market resolves."""
        self._cumulative_pnl += pnl
        self._log_csv_event(
            market_id=market_id,
            event_type="resolution",
            side=winning_side,
            price=Decimal("1") if pnl > 0 else Decimal("0"),
            quantity=Decimal("0"),
            pnl=pnl,
        )

    def _log_csv_event(
        self,
        market_id: str,
        event_type: str,
        side: str,
        price: Decimal,
        quantity: Decimal,
        pnl: Decimal,
    ):
        """Write a row to the CSV log."""
        if self._csv_writer is None:
            return

        # Look up asset/timeframe from feed
        asset = "btc"
        timeframe = "15m"
        markets = self._kalshi_feed.markets if self._kalshi_feed else {}
        mkt = markets.get(market_id)
        if mkt:
            asset = mkt.asset
            timeframe = mkt.timeframe

        self._csv_writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market_id": market_id,
            "asset": asset,
            "timeframe": timeframe,
            "event_type": event_type,
            "side": side,
            "price": str(price),
            "quantity": str(quantity),
            "pnl": str(pnl),
            "cumulative_pnl": str(self._cumulative_pnl),
        })
        # Flush after each event for real-time CSV viewing
        if self._csv_file:
            self._csv_file.flush()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build(self):
        """Wire all components together."""
        # Open CSV
        self._csv_file = open(self._csv_path, "w", newline="")
        fieldnames = [
            "timestamp", "market_id", "asset", "timeframe", "event_type",
            "side", "price", "quantity", "pnl", "cumulative_pnl",
        ]
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=fieldnames)
        self._csv_writer.writeheader()

        # Core components
        self._capital = CapitalTracker(initial=self._initial_capital)
        self._inventory = InventoryTracker()
        self._positions = PositionTracker(self._capital)
        self._risk = RiskManager(
            self._capital, self._positions, inventory=self._inventory,
        )

        # Kalshi auth — credentials loaded from environment
        from config.settings import KALSHI_USE_DEMO
        from src.auth.kalshi_auth import load_from_env
        kalshi_auth = load_from_env(use_demo=KALSHI_USE_DEMO)
        logger.info("Kalshi auth loaded (key=%s...)", kalshi_auth.api_key_id[:8])

        # Order client: real or dry-run
        from config.settings import KALSHI_DEMO_URL, KALSHI_BASE_URL
        kalshi_url = KALSHI_DEMO_URL if KALSHI_USE_DEMO else KALSHI_BASE_URL
        if self._live:
            self._order_client = KalshiClient(auth=kalshi_auth, base_url=kalshi_url)
            logger.info("LIVE MODE — using KalshiClient for real orders")
        else:
            self._order_client = DryRunOrderClient()
            logger.info("DRY-RUN MODE — using DryRunOrderClient (no real orders)")

        self._order_mgr = OrderManager(self._order_client)
        self._executor = MakerExecutor(self._order_mgr, self._inventory)

        # Feeds
        self._price_tracker = PriceTracker()
        self._binance = BinanceFeed(on_price=self._price_tracker.on_price)

        self._kalshi_feed = KalshiFeed(
            auth=kalshi_auth,
            assets=self._assets,
            timeframes=self._timeframes,
        )

        # MM Engine — disable internal _sync_fills (FillMonitor handles it)
        self._engine = MarketMakingEngine(
            polymarket_feed=self._kalshi_feed,
            executor=self._executor,
            inventory_tracker=self._inventory,
            risk_manager=self._risk,
            capital_tracker=self._capital,
        )
        self._engine._sync_fills = _noop_coroutine

        # FillMonitor — detects fills via API polling + handles resolutions
        # Pass kalshi_client so it uses /portfolio/fills (catches all fills,
        # even orders filled and removed between poll cycles).
        self._fill_monitor = FillMonitor(
            order_manager=self._order_mgr,
            executor=self._executor,
            mm_engine=self._engine,
            inventory=self._inventory,
            price_source=self._price_tracker,
            on_fill=self._on_fill,
            on_resolution=self._on_resolution,
            kalshi_client=self._order_client if self._live else None,
            capital_tracker=self._capital,
        )

        mode = "LIVE" if self._live else "DRY-RUN"
        logger.info(
            "MM %s Trader built: capital=%s, assets=%s, timeframes=%s",
            mode, self._initial_capital, self._assets, self._timeframes,
        )

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    async def run(self):
        """Run the trading session."""
        self._build()
        self._start_time = time.time()

        mode = "LIVE" if self._live else "DRY-RUN"
        logger.info("=" * 60)
        logger.info("MM %s TRADER STARTING", mode)
        logger.info("  Capital: $%s", self._initial_capital)
        logger.info("  Assets: %s", ", ".join(self._assets))
        logger.info("  Timeframes: %s", ", ".join(self._timeframes))
        logger.info("  Duration: %s", f"{self._duration_s}s" if self._duration_s else "until Ctrl+C")
        logger.info("  CSV: %s", self._csv_path)
        logger.info("=" * 60)

        # Start all concurrent tasks
        self._tasks = [
            asyncio.create_task(self._binance.start(), name="binance"),
            asyncio.create_task(self._kalshi_feed.start(), name="kalshi_feed"),
            asyncio.create_task(self._wait_for_feeds_then_start(), name="engine_starter"),
        ]

        if self._duration_s:
            self._tasks.append(
                asyncio.create_task(self._duration_timer(), name="duration_timer"),
            )

        self._tasks.append(
            asyncio.create_task(self._summary_loop(), name="summary"),
        )

        try:
            done, _pending = await asyncio.wait(
                self._tasks, return_when=asyncio.FIRST_EXCEPTION,
            )
            for task in done:
                if task.exception() and not isinstance(task.exception(), asyncio.CancelledError):
                    logger.error("Task %s failed: %s", task.get_name(), task.exception())
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    async def _wait_for_feeds_then_start(self):
        """Wait for Binance price + Kalshi discovery before starting engine."""
        logger.info("Waiting for feeds to initialize...")

        # Wait for Binance price
        for _ in range(60):
            if self._binance.last_price is not None:
                break
            await asyncio.sleep(1)
        else:
            logger.error("Binance feed did not produce a price in 60s")
            return

        logger.info("Binance price: $%s", self._binance.last_price)

        # Wait for Kalshi markets
        for _ in range(60):
            if self._kalshi_feed.active_market_count > 0:
                break
            await asyncio.sleep(1)
        else:
            logger.warning("No Kalshi markets found after 60s — continuing anyway")

        # Wait for book data
        for _ in range(30):
            markets = self._kalshi_feed.markets
            has_book_data = any(
                m.up_book.best_ask is not None or m.up_book.best_bid is not None
                for m in markets.values()
            )
            if has_book_data:
                break
            await asyncio.sleep(1)
        else:
            logger.warning("No book data received in 30s — starting engine with empty books")

        logger.info("Kalshi markets: %d", self._kalshi_feed.active_market_count)

        # Sync price tracker with discovered markets
        self._price_tracker.sync_markets(self._kalshi_feed.markets)

        # Start engine + fill monitor + market sync loop
        engine_tasks = [
            asyncio.create_task(self._engine.run(), name="mm_engine"),
            asyncio.create_task(self._fill_monitor.run(), name="fill_monitor"),
            asyncio.create_task(self._market_sync_loop(), name="market_sync"),
        ]
        self._tasks.extend(engine_tasks)

        mode = "LIVE" if self._live else "DRY-RUN"
        logger.info("All components running — %s trading active", mode)

        await asyncio.gather(*engine_tasks, return_exceptions=True)

    async def _market_sync_loop(self):
        """Periodically sync PriceTracker with KalshiFeed discoveries."""
        while not self._stopping:
            try:
                self._price_tracker.sync_markets(self._kalshi_feed.markets)
            except Exception:
                logger.exception("Market sync error")
            await asyncio.sleep(30)

    async def _duration_timer(self):
        """Stop after the specified duration."""
        await asyncio.sleep(self._duration_s)
        logger.info("Duration limit reached (%ds) — shutting down", self._duration_s)
        await self.stop()

    async def _summary_loop(self):
        """Print periodic summaries every 5 minutes."""
        while True:
            await asyncio.sleep(SUMMARY_INTERVAL_S)
            self._print_summary()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def _print_summary(self):
        """Print current state summary."""
        elapsed = time.time() - (self._start_time or time.time())
        minutes = elapsed / 60

        metrics = self._engine.metrics if self._engine else None
        exposure = self._inventory.get_total_exposure() if self._inventory else None

        logger.info("-" * 60)
        logger.info("SUMMARY (%.1f min elapsed)", minutes)
        if metrics:
            logger.info("  Markets active: %d", metrics.markets_active)
            logger.info("  Orders open: %d", metrics.orders_open)
            logger.info("  Engine cycles: %d", metrics.cycles_run)
        if self._fill_monitor:
            logger.info("  Fills detected: %d", self._fill_monitor.fills_detected)
            logger.info("  Resolutions: %d", self._fill_monitor.resolutions_detected)
        if exposure:
            logger.info("  Deployed capital: $%s", exposure.total_deployed)
            logger.info("  Directional exposure: $%s", exposure.total_directional_exposure)
        if self._capital:
            logger.info("  Capital: total=$%s free=$%s", self._capital.total, self._capital.free)
        logger.info("  Cumulative P&L: $%s", self._cumulative_pnl)
        logger.info("-" * 60)

    def _print_final_summary(self):
        """Print comprehensive final summary on shutdown."""
        elapsed = time.time() - (self._start_time or time.time())

        logger.info("=" * 60)
        logger.info("FINAL SUMMARY")
        logger.info("=" * 60)
        logger.info("  Runtime: %.1f minutes", elapsed / 60)
        logger.info("  Mode: %s", "LIVE" if self._live else "DRY-RUN")
        logger.info("  Starting capital: $%s", self._initial_capital)
        if self._capital:
            logger.info("  Ending capital: $%s", self._capital.total)

        if self._fill_monitor:
            logger.info("  Total fills: %d", self._fill_monitor.fills_detected)
            logger.info("  Total resolutions: %d", self._fill_monitor.resolutions_detected)

        logger.info("  Cumulative P&L: $%s", self._cumulative_pnl)

        if self._inventory:
            active = self._inventory.get_all_positions()
            if active:
                logger.info("  Unresolved positions: %d", len(active))

        if self._engine:
            m = self._engine.metrics
            logger.info("  Engine cycles: %d", m.cycles_run)
            logger.info("  Spreads placed: %d", m.spreads_placed)
            logger.info("  Spreads updated: %d", m.spreads_updated)
            logger.info("  Spreads cancelled: %d", m.spreads_cancelled)

        logger.info("  CSV log: %s", self._csv_path)
        logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def stop(self):
        """Graceful shutdown: cancel orders, print summary, close connections."""
        if getattr(self, "_stopping", False):
            return
        self._stopping = True
        logger.info("Shutting down MM Trader...")

        # Stop engine first (no new orders)
        if self._engine:
            await self._engine.stop()

        # Stop fill monitor
        if self._fill_monitor:
            await self._fill_monitor.stop()

        # Cancel all open orders
        if self._executor:
            cancelled = await self._executor.cancel_all()
            logger.info("Cancelled %d open orders", cancelled)

        # Stop feeds
        if self._binance:
            await self._binance.stop()
        if self._kalshi_feed:
            await self._kalshi_feed.stop()

        # Close KalshiClient session
        if self._live and hasattr(self._order_client, 'close'):
            await self._order_client.close()

        # Cancel remaining tasks
        engine_task_names = {"mm_engine", "fill_monitor", "market_sync", "kalshi_feed"}
        for task in self._tasks:
            if not task.done() and task.get_name() not in engine_task_names:
                task.cancel()

        if self._tasks:
            try:
                await asyncio.wait(self._tasks, timeout=5.0)
            except Exception:
                pass

        # Final summary
        self._print_final_summary()

        # Close CSV
        if self._csv_file:
            self._csv_file.flush()
            self._csv_file.close()
            logger.info("CSV saved to %s", self._csv_path)


async def _noop_coroutine():
    """No-op coroutine to replace engine's _sync_fills."""
    pass


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Market Making Trader — real or dry-run order placement on Kalshi",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live", action="store_true",
        help="LIVE MODE: place real orders on Kalshi (requires funded account)",
    )
    mode.add_argument(
        "--dry-run", action="store_true",
        help="DRY-RUN MODE: test wiring without placing real orders",
    )
    parser.add_argument(
        "--capital", type=int, default=500,
        help="Starting capital in USDC (default: 500)",
    )
    parser.add_argument(
        "--duration", type=int, default=None,
        help="Run time in seconds (default: run until Ctrl+C)",
    )
    parser.add_argument(
        "--assets", type=str, default=None,
        help="Comma-separated assets (default: from settings)",
    )
    parser.add_argument(
        "--timeframes", type=str, default=None,
        help="Comma-separated timeframes (default: from settings)",
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path for output CSV",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("aiohttp").setLevel(logging.WARNING)

    assets = args.assets.split(",") if args.assets else list(SCANNER_ASSETS)
    timeframes = args.timeframes.split(",") if args.timeframes else list(SCANNER_TIMEFRAMES)

    is_live = args.live

    if is_live:
        logger.warning("=" * 60)
        logger.warning("  LIVE TRADING MODE — REAL MONEY WILL BE USED")
        logger.warning("=" * 60)

    trader = MMLiveTrader(
        initial_capital=Decimal(str(args.capital)),
        assets=assets,
        timeframes=timeframes,
        duration_s=args.duration,
        csv_path=args.csv,
        live=is_live,
    )

    loop = asyncio.new_event_loop()

    def shutdown_handler():
        logger.info("Ctrl+C received — shutting down gracefully...")
        loop.create_task(trader.stop())

    try:
        loop.add_signal_handler(signal.SIGINT, shutdown_handler)
    except NotImplementedError:
        pass

    try:
        loop.run_until_complete(trader.run())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down...")
        loop.run_until_complete(trader.stop())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
