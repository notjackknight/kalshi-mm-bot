"""
Market Making Paper Trader — end-to-end simulation of the MM strategy.

Wires together all MM components with simulated order fills:
- BinanceFeed (real WebSocket price data)
- PolymarketFeed (real market discovery)
- PriceTracker (opening prices per window)
- SpreadCalculator (via MarketMakingEngine)
- OrderManager + DryRunOrderClient
- MakerExecutor
- InventoryTracker
- MarketMakingEngine
- FillMonitor
- RiskManager + CapitalTracker

Fill simulation: every 2s, for each open order, if our bid >= best_ask
on that side, simulate a full fill. This overestimates fills (optimistic)
but is a conservative test — if the strategy doesn't profit here, it
won't work live.

Usage:
    python -m scripts.mm_paper_trade --capital 5000 --duration 3600 --assets btc --timeframes 15m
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
    MM_MIN_BOOK_SIZE,
    SCANNER_ASSETS,
    SCANNER_TIMEFRAMES,
)
from src.auth.kalshi_auth import load_from_env
from src.engine.fill_monitor import FillMonitor
from src.engine.inventory import InventoryTracker
from src.engine.mm_engine import MarketMakingEngine
from src.engine.order_manager import DryRunOrderClient, OrderManager, OrderStatus
from src.execution.executor import MakerExecutor
from src.execution.position_tracker import PositionTracker
from src.feeds.binance_feed import BinanceFeed
from src.feeds.kalshi_feed import KalshiFeed
from src.feeds.price_tracker import PriceTracker
from src.risk.capital import CapitalTracker
from src.risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)

# CSV output directory
OUTPUT_DIR = Path(__file__).parent.parent / "output"

# Summary interval
SUMMARY_INTERVAL_S = 300  # 5 minutes


# ---------------------------------------------------------------------------
# Fill Simulator — the key piece that makes paper trading work
# ---------------------------------------------------------------------------

class FillSimulator:
    """
    Simulates limit order fills by comparing our bid prices against the
    current order book. If our bid >= best_ask on that side, we simulate
    a full fill (someone is willing to sell at or below our bid).

    This is optimistic — in reality we'd need active selling into our bid.
    But it's a conservative test: if profit doesn't show even with optimistic
    fills, the strategy definitely won't work live.
    """

    def __init__(
        self,
        order_manager: OrderManager,
        dry_client: DryRunOrderClient,
        kalshi_feed: KalshiFeed,
        inventory: InventoryTracker,
        capital: CapitalTracker,
        csv_writer,
        *,
        poll_interval_s: float = 2.0,
    ):
        self._om = order_manager
        self._client = dry_client
        self._feed = kalshi_feed
        self._inventory = inventory
        self._capital = capital
        self._csv_writer = csv_writer
        self._poll_interval = poll_interval_s
        self._running = False
        self.fills_simulated = 0
        self._cumulative_pnl = Decimal("0")

    async def run(self):
        """Main fill simulation loop."""
        self._running = True
        logger.info("FillSimulator started (poll=%.1fs)", self._poll_interval)

        while self._running:
            try:
                await self._check_fills()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("FillSimulator cycle error")
            await asyncio.sleep(self._poll_interval)

        logger.info("FillSimulator stopped (fills_simulated=%d)", self.fills_simulated)

    async def stop(self):
        self._running = False

    async def _check_fills(self):
        """Check each open order against current books and simulate fills.

        Enforces two capital constraints:
        1. Global: fill_cost <= free capital
        2. Per-market: total deployed in this market <= MAX_CAPITAL_PER_MARKET

        Only fills ONE order per side per market per cycle to prevent
        the fill avalanche that occurs when all 3 grid levels fill
        simultaneously every 2 seconds.
        """
        live_orders = self._om.get_open_orders()
        if not live_orders:
            return

        markets = self._feed.markets  # dict[ticker -> KalshiMarket]

        # Track which market+side combos we've already filled this cycle
        filled_this_cycle: set[tuple[str, str]] = set()

        for order in live_orders:
            market = markets.get(order.market_id)
            if market is None:
                continue

            # Determine which book side this order is on using the order's side
            side = order.side
            if side in ("yes", "Up"):
                book = market.up_book
                side_label = "yes"
            elif side in ("no", "Down"):
                book = market.down_book
                side_label = "no"
            else:
                continue

            # Only fill ONE order per side per market per cycle
            fill_key = (order.market_id, side_label)
            if fill_key in filled_this_cycle:
                continue

            # Fill condition: our bid >= best_ask means someone is willing
            # to sell at or below our price
            if book.best_ask is not None and order.price >= book.best_ask:
                fill_qty = order.remaining_qty
                if fill_qty <= 0:
                    continue

                fill_cost = order.price * fill_qty

                # Capital check 1: global free capital
                if self._capital and fill_cost > self._capital.free:
                    logger.debug(
                        "Skipping fill %s: cost %s > free %s",
                        order.order_id[:8], fill_cost, self._capital.free,
                    )
                    continue

                # Capital check 2: per-market limit
                position = self._inventory.get_position(order.market_id)
                market_deployed = position.total_cost if position else Decimal("0")
                max_per_market = Decimal("200")  # MAX_CAPITAL_PER_MARKET
                if market_deployed + fill_cost > max_per_market:
                    logger.debug(
                        "Skipping fill %s: market capital %s + %s > %s",
                        order.order_id[:8], market_deployed, fill_cost, max_per_market,
                    )
                    continue

                # Simulate the fill in DryRunOrderClient
                success = self._client.simulate_fill(
                    order.order_id, fill_qty, order.price,
                )
                if not success:
                    continue

                # Deploy capital for this fill
                if self._capital and fill_cost > 0:
                    self._capital.deploy(fill_cost)

                # Sync OrderManager to pick up the fill
                await self._om.sync_order_status(order.order_id)

                # Record in inventory
                self._inventory.record_fill(
                    market_id=order.market_id,
                    side=side_label,
                    quantity=fill_qty,
                    price=order.price,
                    timeframe=market.timeframe,
                )

                self.fills_simulated += 1
                filled_this_cycle.add(fill_key)
                logger.info(
                    "FILL SIMULATED: %s %s %s qty=%s @ %s (ask was %s) [mkt_cap=%s]",
                    order.market_id[:12], side_label, order.order_id[:8],
                    fill_qty, order.price, book.best_ask, market_deployed + fill_cost,
                )

                # Log to CSV
                self._log_event(
                    market_id=order.market_id,
                    asset=market.asset,
                    timeframe=market.timeframe,
                    event_type="fill",
                    side=side_label,
                    price=order.price,
                    quantity=fill_qty,
                    pnl=Decimal("0"),  # P&L realized on resolution, not fill
                )

    def log_resolution(
        self,
        market_id: str,
        asset: str,
        timeframe: str,
        winning_side: str,
        pnl: Decimal,
    ):
        """Log a market resolution event to CSV."""
        self._cumulative_pnl += pnl
        self._log_event(
            market_id=market_id,
            asset=asset,
            timeframe=timeframe,
            event_type="resolution",
            side=winning_side,
            price=Decimal("1") if pnl > 0 else Decimal("0"),
            quantity=Decimal("0"),
            pnl=pnl,
        )

    def _log_event(
        self,
        market_id: str,
        asset: str,
        timeframe: str,
        event_type: str,
        side: str,
        price: Decimal,
        quantity: Decimal,
        pnl: Decimal,
    ):
        """Write a row to the CSV log."""
        if self._csv_writer is None:
            return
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


# ---------------------------------------------------------------------------
# Resolution Monitor — wraps FillMonitor resolution + CSV logging
# ---------------------------------------------------------------------------

class ResolutionMonitor:
    """
    Monitors for expired markets and resolves them. Uses the PriceTracker
    to determine if the asset went up or down over the market window.

    Runs alongside FillSimulator — this handles the resolution side while
    FillSimulator handles the fill side.
    """

    def __init__(
        self,
        mm_engine: MarketMakingEngine,
        kalshi_feed: KalshiFeed,
        inventory: InventoryTracker,
        price_tracker: PriceTracker,
        capital: CapitalTracker,
        fill_simulator: FillSimulator,
        *,
        poll_interval_s: float = 10.0,
    ):
        self._engine = mm_engine
        self._feed = kalshi_feed
        self._inventory = inventory
        self._tracker = price_tracker
        self._capital = capital
        self._fill_sim = fill_simulator
        self._poll_interval = poll_interval_s
        self._running = False
        self._resolved: set[str] = set()
        self.resolutions = 0
        self.wins = 0
        self.losses = 0
        self.total_pnl = Decimal("0")
        self.largest_win = Decimal("0")
        self.largest_loss = Decimal("0")

    async def run(self):
        self._running = True
        logger.info("ResolutionMonitor started (poll=%.1fs)", self._poll_interval)

        while self._running:
            try:
                await self._check_resolutions()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("ResolutionMonitor cycle error")
            await asyncio.sleep(self._poll_interval)

    async def stop(self):
        self._running = False

    async def _check_resolutions(self):
        """Check for expired markets and resolve them."""
        now = datetime.now(timezone.utc)
        markets = self._feed.markets

        for condition_id, market in list(markets.items()):
            if condition_id in self._resolved:
                continue

            time_remaining = (market.end_time - now).total_seconds()
            if time_remaining > 0:
                continue

            position = self._inventory.get_position(condition_id)
            if position is None or not position.has_position:
                self._resolved.add(condition_id)
                continue

            # Determine winner from PriceTracker
            winning_side = self._determine_winner(market)
            if winning_side is None:
                logger.warning(
                    "Cannot determine winner for %s — no price data",
                    condition_id[:12],
                )
                self._resolved.add(condition_id)
                continue

            # Resolve in inventory
            result = self._inventory.record_resolution(condition_id, winning_side)
            pnl = result.realized_pnl

            # Release capital
            if self._capital:
                self._capital.release(result.total_cost)
                self._capital.add_pnl(pnl)

            # Cancel lingering orders and clear inventory for this market
            await self._engine._executor.cancel_market_orders(condition_id)
            self._inventory.clear_resolved(condition_id)

            # Tell engine this market is resolved
            self._resolved.add(condition_id)

            # Track stats
            self.resolutions += 1
            self.total_pnl += pnl
            if pnl >= 0:
                self.wins += 1
                self.largest_win = max(self.largest_win, pnl)
            else:
                self.losses += 1
                self.largest_loss = min(self.largest_loss, pnl)

            # Log to CSV
            self._fill_sim.log_resolution(
                market_id=condition_id,
                asset=market.asset,
                timeframe=market.timeframe,
                winning_side=winning_side,
                pnl=pnl,
            )

            logger.info(
                "RESOLVED: %s %s %s winner=%s pnl=%s (up=%s down=%s cost=%s)",
                market.asset, market.timeframe, condition_id[:12],
                winning_side, pnl,
                result.up_tokens, result.down_tokens, result.total_cost,
            )

    def _determine_winner(self, market) -> Optional[str]:
        """Determine winning side by comparing current price to open price."""
        snapshots = self._tracker.snapshots
        snap = snapshots.get(market.condition_id)

        if snap is not None:
            current = self._tracker.current_price
            if current is not None and snap.open_price > 0:
                return "yes" if current >= snap.open_price else "no"

        # Fallback: check if market has price info on tokens
        if market.up_token.price > Decimal("0.5"):
            return "yes"
        elif market.down_token.price > Decimal("0.5"):
            return "no"

        return None


# ---------------------------------------------------------------------------
# Main Paper Trader
# ---------------------------------------------------------------------------

class MMPaperTrader:
    """
    End-to-end market making paper trader.

    Wires all components, runs them concurrently, simulates fills,
    tracks P&L, and logs everything.
    """

    def __init__(
        self,
        initial_capital: Decimal,
        assets: list[str],
        timeframes: list[str],
        duration_s: Optional[int] = None,
        csv_path: Optional[str] = None,
    ):
        self._initial_capital = initial_capital
        self._assets = assets
        self._timeframes = timeframes
        self._duration_s = duration_s
        self._start_time: Optional[float] = None

        # CSV setup
        if csv_path is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = str(OUTPUT_DIR / f"mm_paper_{ts}.csv")
        self._csv_path = csv_path
        self._csv_file = None
        self._csv_writer = None

        # Components (initialized in _build)
        self._capital: Optional[CapitalTracker] = None
        self._inventory: Optional[InventoryTracker] = None
        self._positions: Optional[PositionTracker] = None
        self._risk: Optional[RiskManager] = None
        self._dry_client: Optional[DryRunOrderClient] = None
        self._order_mgr: Optional[OrderManager] = None
        self._executor: Optional[MakerExecutor] = None
        self._price_tracker: Optional[PriceTracker] = None
        self._binance: Optional[BinanceFeed] = None
        self._kalshi_feed: Optional[KalshiFeed] = None
        self._engine: Optional[MarketMakingEngine] = None
        self._fill_sim: Optional[FillSimulator] = None
        self._resolution_mon: Optional[ResolutionMonitor] = None
        self._tasks: list[asyncio.Task] = []
        self._stopping = False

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

        # Write metadata row so starting capital is always recoverable
        self._csv_writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market_id": "META",
            "asset": "",
            "timeframe": "",
            "event_type": "start",
            "side": "",
            "price": "0",
            "quantity": "0",
            "pnl": "0",
            "cumulative_pnl": str(self._initial_capital),
        })

        # Core components
        self._capital = CapitalTracker(initial=self._initial_capital)
        self._inventory = InventoryTracker()
        self._positions = PositionTracker(self._capital)
        self._risk = RiskManager(
            self._capital, self._positions, inventory=self._inventory,
        )

        # Order pipeline
        self._dry_client = DryRunOrderClient()
        self._order_mgr = OrderManager(self._dry_client)
        self._executor = MakerExecutor(self._order_mgr, self._inventory)

        # Feeds
        self._price_tracker = PriceTracker()
        self._binance = BinanceFeed(on_price=self._price_tracker.on_price)

        # Kalshi auth — credentials loaded from environment
        from config.settings import KALSHI_USE_DEMO
        from src.auth.kalshi_auth import load_from_env
        kalshi_auth = load_from_env(use_demo=KALSHI_USE_DEMO)
        logger.info("Kalshi auth loaded (key=%s...)", kalshi_auth.api_key_id[:8])

        self._kalshi_feed = KalshiFeed(
            auth=kalshi_auth,
            assets=self._assets,
            timeframes=self._timeframes,
        )

        # MM Engine — disable internal _sync_fills since FillSimulator handles it
        self._engine = MarketMakingEngine(
            polymarket_feed=self._kalshi_feed,
            executor=self._executor,
            inventory_tracker=self._inventory,
            risk_manager=self._risk,
            capital_tracker=self._capital,
        )
        # Monkey-patch to disable engine's _sync_fills (FillSimulator does this)
        self._engine._sync_fills = _noop_coroutine

        # Fill simulator (our custom paper-trading fill logic)
        self._fill_sim = FillSimulator(
            order_manager=self._order_mgr,
            dry_client=self._dry_client,
            kalshi_feed=self._kalshi_feed,
            inventory=self._inventory,
            capital=self._capital,
            csv_writer=self._csv_writer,
        )

        # Resolution monitor
        self._resolution_mon = ResolutionMonitor(
            mm_engine=self._engine,
            kalshi_feed=self._kalshi_feed,
            inventory=self._inventory,
            price_tracker=self._price_tracker,
            capital=self._capital,
            fill_simulator=self._fill_sim,
        )

        logger.info(
            "MM Paper Trader built: capital=%s, assets=%s, timeframes=%s",
            self._initial_capital, self._assets, self._timeframes,
        )

    async def run(self):
        """Run the full paper trading simulation."""
        self._build()
        self._start_time = time.time()

        logger.info("=" * 60)
        logger.info("MM PAPER TRADER STARTING")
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

        # Duration timer
        if self._duration_s:
            self._tasks.append(
                asyncio.create_task(self._duration_timer(), name="duration_timer"),
            )

        # Summary loop
        self._tasks.append(
            asyncio.create_task(self._summary_loop(), name="summary"),
        )

        try:
            # Wait for any task to complete (or error)
            done, _pending = await asyncio.wait(
                self._tasks, return_when=asyncio.FIRST_EXCEPTION,
            )
            # Re-raise exceptions
            for task in done:
                if task.exception() and not isinstance(task.exception(), asyncio.CancelledError):
                    logger.error("Task %s failed: %s", task.get_name(), task.exception())
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    async def _wait_for_feeds_then_start(self):
        """Wait for Binance price + Polymarket discovery before starting engine."""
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

        # Wait for at least one market's order book to have real data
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

        # Start engine + fill sim + resolution monitor + market sync loop
        engine_tasks = [
            asyncio.create_task(self._engine.run(), name="mm_engine"),
            asyncio.create_task(self._fill_sim.run(), name="fill_sim"),
            asyncio.create_task(self._resolution_mon.run(), name="resolution_mon"),
            asyncio.create_task(self._market_sync_loop(), name="market_sync"),
        ]
        self._tasks.extend(engine_tasks)

        logger.info("All components running — paper trading active")

        # Wait for engine tasks to complete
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

    def _print_summary(self):
        """Print current state summary."""
        elapsed = time.time() - (self._start_time or time.time())
        minutes = elapsed / 60

        metrics = self._engine.metrics if self._engine else None
        exposure = self._inventory.get_total_exposure() if self._inventory else None
        res = self._resolution_mon

        logger.info("-" * 60)
        logger.info("SUMMARY (%.1f min elapsed)", minutes)
        if metrics:
            logger.info("  Markets active: %d", metrics.markets_active)
            logger.info("  Orders open: %d", metrics.orders_open)
            logger.info("  Engine cycles: %d", metrics.cycles_run)
        if self._fill_sim:
            logger.info("  Fills simulated: %d", self._fill_sim.fills_simulated)
        if res:
            logger.info("  Resolutions: %d (W:%d L:%d)", res.resolutions, res.wins, res.losses)
            logger.info("  Cumulative P&L: $%s", res.total_pnl)
        if exposure:
            logger.info("  Deployed capital: $%s", exposure.total_deployed)
            logger.info("  Directional exposure: $%s", exposure.total_directional_exposure)
            logger.info("  Worst-case P&L: $%s", exposure.worst_case_pnl)
            logger.info("  Best-case P&L: $%s", exposure.best_case_pnl)
        if self._capital:
            logger.info("  Capital: total=$%s free=$%s", self._capital.total, self._capital.free)
        logger.info("-" * 60)

    def _print_final_summary(self):
        """Print comprehensive final summary on shutdown."""
        elapsed = time.time() - (self._start_time or time.time())
        res = self._resolution_mon

        logger.info("=" * 60)
        logger.info("FINAL SUMMARY")
        logger.info("=" * 60)
        logger.info("  Runtime: %.1f minutes", elapsed / 60)
        logger.info("  Starting capital: $%s", self._initial_capital)
        if self._capital:
            logger.info("  Ending capital: $%s", self._capital.total)

        if self._fill_sim:
            logger.info("  Total fills: %d", self._fill_sim.fills_simulated)

        if res:
            logger.info("  Total resolutions: %d", res.resolutions)
            logger.info("  Wins: %d", res.wins)
            logger.info("  Losses: %d", res.losses)
            if res.resolutions > 0:
                win_rate = res.wins / res.resolutions * 100
                avg_pnl = res.total_pnl / res.resolutions
                logger.info("  Win rate: %.1f%%", win_rate)
                logger.info("  Average P&L per market: $%s", avg_pnl)
            logger.info("  Total P&L: $%s", res.total_pnl)
            logger.info("  Largest win: $%s", res.largest_win)
            logger.info("  Largest loss: $%s", res.largest_loss)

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

    async def stop(self):
        """Graceful shutdown: cancel orders, print summary, close CSV."""
        if getattr(self, "_stopping", False):
            return  # guard against double-stop
        self._stopping = True
        logger.info("Shutting down MM Paper Trader...")

        # Stop engine first (no new orders)
        if self._engine:
            await self._engine.stop()

        # Stop fill simulator and resolution monitor
        if self._fill_sim:
            await self._fill_sim.stop()
        if self._resolution_mon:
            await self._resolution_mon.stop()

        # Cancel all open orders
        if self._executor:
            cancelled = await self._executor.cancel_all()
            logger.info("Cancelled %d open orders", cancelled)

        # Stop feeds
        if self._binance:
            await self._binance.stop()
        if self._kalshi_feed:
            await self._kalshi_feed.stop()

        # Cancel remaining tasks.  Components are already stopped above so
        # most tasks will finish naturally.  Only cancel tasks that are NOT
        # children of the engine_starter gather to avoid Python 3.13's
        # recursive cancel chain in nested gathers.
        engine_task_names = {"mm_engine", "fill_sim", "resolution_mon", "market_sync", "kalshi_feed"}
        for task in self._tasks:
            if not task.done() and task.get_name() not in engine_task_names:
                task.cancel()

        # Give tasks a moment to wind down after component stops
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
        description="Market Making Paper Trader — simulates the full MM strategy",
    )
    parser.add_argument(
        "--capital", type=int, default=5000,
        help="Starting capital in USDC (default: 5000)",
    )
    parser.add_argument(
        "--duration", type=int, default=None,
        help="Run time in seconds (default: run until Ctrl+C)",
    )
    parser.add_argument(
        "--assets", type=str, default=None,
        help="Comma-separated assets (default: btc,eth,sol,xrp)",
    )
    parser.add_argument(
        "--timeframes", type=str, default=None,
        help="Comma-separated timeframes (default: 5m,15m,1h)",
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path for output CSV (default: output/mm_paper_YYYYMMDD_HHMMSS.csv)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Reduce noise from libraries
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("aiohttp").setLevel(logging.WARNING)

    assets = args.assets.split(",") if args.assets else list(SCANNER_ASSETS)
    timeframes = args.timeframes.split(",") if args.timeframes else list(SCANNER_TIMEFRAMES)

    trader = MMPaperTrader(
        initial_capital=Decimal(str(args.capital)),
        assets=assets,
        timeframes=timeframes,
        duration_s=args.duration,
        csv_path=args.csv,
    )

    # Handle Ctrl+C gracefully
    loop = asyncio.new_event_loop()

    def shutdown_handler():
        logger.info("Ctrl+C received — shutting down gracefully...")
        loop.create_task(trader.stop())

    try:
        loop.add_signal_handler(signal.SIGINT, shutdown_handler)
    except NotImplementedError:
        # Windows doesn't support add_signal_handler — use KeyboardInterrupt
        pass

    try:
        loop.run_until_complete(trader.run())
    except KeyboardInterrupt:
        logger.info("Ctrl+C received — shutting down gracefully...")
        loop.run_until_complete(trader.stop())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
