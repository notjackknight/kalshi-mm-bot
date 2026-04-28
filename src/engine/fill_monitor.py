"""
Fill Monitor — detects order fills and market resolutions.

Two responsibilities:
1. Order fill detection: polls OrderManager sync (or receives WebSocket
   fill events on Kalshi), detects new fills, notifies InventoryTracker.
2. Market resolution detection: checks for expired markets, determines
   winning side, triggers resolution via MarketMakingEngine.

Runs as an independent async loop alongside the MM engine.

Side mapping: "yes" = Up, "no" = Down.
"""

import asyncio
import logging
import time
from decimal import Decimal
from typing import Callable, Dict, Optional, Set

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.engine.order_manager import OrderManager, OrderStatus
from src.engine.inventory import InventoryTracker
from src.execution.executor import MakerExecutor

logger = logging.getLogger(__name__)

ZERO = Decimal("0")

# Default poll interval for fill checking (seconds)
DEFAULT_FILL_POLL_INTERVAL_S = 2.0


class FillMonitor:
    """Monitors order fills and market resolutions.

    Constructor args:
        order_manager: OrderManager for syncing order states.
        executor: MakerExecutor for fill notifications.
        mm_engine: MarketMakingEngine for market resolution.
        inventory: InventoryTracker for checking positions.
        price_source: Object with a `last_price` property (e.g. BinanceFeed)
            returning Optional[Decimal]. Used for paper trading resolution.
        poll_interval_s: Seconds between fill poll cycles (default 2.0).
        clock: Optional callable returning current time as float (time.time).
    """

    def __init__(
        self,
        order_manager: OrderManager,
        executor: MakerExecutor,
        mm_engine,  # MarketMakingEngine (not imported to avoid circular)
        inventory: InventoryTracker,
        price_source=None,
        *,
        poll_interval_s: float = DEFAULT_FILL_POLL_INTERVAL_S,
        clock: Callable[[], float] = None,
        on_fill: Callable = None,
        on_resolution: Callable = None,
        kalshi_client=None,
        capital_tracker=None,
    ):
        self._om = order_manager
        self._executor = executor
        self._engine = mm_engine
        self._inventory = inventory
        self._price_source = price_source
        self._poll_interval = poll_interval_s
        self._clock = clock or time.time
        self._on_fill = on_fill          # callback(market_id, side, qty, price)
        self._on_resolution = on_resolution  # callback(market_id, winning_side, pnl)
        self._kalshi_client = kalshi_client  # KalshiClient for /portfolio/fills polling
        self._capital = capital_tracker      # CapitalTracker for deploying capital on fills

        self._running = False

        # Track processed fills: order_id -> total filled_qty we've already notified
        self._notified_fill_qty: Dict[str, Decimal] = {}

        # Track processed fills from /portfolio/fills API (by fill_id)
        self._processed_fill_ids: Set[str] = set()

        # Startup timestamp — only process fills created after this time
        self._start_iso: Optional[str] = None

        # Track resolved markets to avoid double resolution
        self._resolved_markets: Set[str] = set()

        # Metrics
        self._fills_detected = 0
        self._resolutions_detected = 0
        self._sync_errors = 0
        self._cycles_run = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._running

    @property
    def fills_detected(self) -> int:
        return self._fills_detected

    @property
    def resolutions_detected(self) -> int:
        return self._resolutions_detected

    @property
    def sync_errors(self) -> int:
        return self._sync_errors

    @property
    def cycles_run(self) -> int:
        return self._cycles_run

    @property
    def resolved_markets(self) -> Set[str]:
        return set(self._resolved_markets)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def reconcile_positions(self):
        """Reconcile internal state with Kalshi's real positions and balance.

        Call this before starting the main loop so the bot knows about
        positions from prior sessions. Syncs:
        1. Capital tracker with real Kalshi balance
        2. Inventory tracker with real open positions
        """
        if self._kalshi_client is None:
            logger.info("reconcile_positions: no Kalshi client, skipping")
            return

        from datetime import datetime, timezone

        # 1. Sync capital with real balance
        if self._capital:
            try:
                real_balance = await self._kalshi_client.get_balance()
                positions = await self._kalshi_client.get_positions()

                # Compute deployed capital from open positions
                deployed = Decimal("0")
                for pos in positions:
                    # Each position has quantity and avg cost
                    qty = Decimal(str(pos.get("total_traded", pos.get("position", 0))))
                    avg_price = Decimal(str(pos.get("average_price_paid", "0")))
                    if avg_price > 1:  # cents -> dollars
                        avg_price = avg_price / Decimal("100")
                    cost = abs(qty) * avg_price
                    deployed += cost

                self._capital.sync_balance(real_balance, deployed)
                logger.info(
                    "reconcile_positions: balance=%s deployed=%s positions=%d",
                    real_balance, deployed, len(positions),
                )
            except Exception:
                logger.exception("reconcile_positions: failed to sync capital")

        # 2. Sync inventory with real positions
        try:
            positions = await self._kalshi_client.get_positions()
            reconciled = 0
            for pos in positions:
                ticker = pos.get("ticker", pos.get("market_ticker", ""))
                if not ticker:
                    continue

                # Determine side and quantity
                yes_qty = Decimal(str(pos.get("yes_number_of_contracts", 0)))
                no_qty = Decimal(str(pos.get("no_number_of_contracts", 0)))

                if yes_qty > 0:
                    existing = self._inventory.get_position(ticker)
                    if existing is None or existing.yes_contracts == 0:
                        avg_price = Decimal(str(pos.get("average_yes_price", "0.50")))
                        if avg_price > 1:
                            avg_price = avg_price / Decimal("100")
                        self._inventory.record_fill(
                            market_id=ticker, side="yes",
                            quantity=yes_qty, price=avg_price,
                        )
                        reconciled += 1

                if no_qty > 0:
                    existing = self._inventory.get_position(ticker)
                    if existing is None or existing.no_contracts == 0:
                        avg_price = Decimal(str(pos.get("average_no_price", "0.50")))
                        if avg_price > 1:
                            avg_price = avg_price / Decimal("100")
                        self._inventory.record_fill(
                            market_id=ticker, side="no",
                            quantity=no_qty, price=avg_price,
                        )
                        reconciled += 1

            logger.info("reconcile_positions: reconciled %d position entries", reconciled)
        except Exception:
            logger.exception("reconcile_positions: failed to sync inventory")

    async def run(self):
        """Run the fill monitor loop until stop() is called."""
        self._running = True

        # Reconcile positions from prior sessions before starting
        await self.reconcile_positions()

        # Record start time — only process fills created after this
        from datetime import datetime, timezone
        self._start_iso = datetime.now(timezone.utc).isoformat()
        logger.info(
            "FillMonitor starting (poll_interval=%.1fs, ignoring fills before %s)",
            self._poll_interval, self._start_iso,
        )

        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("FillMonitor cycle error")
                self._sync_errors += 1

            await asyncio.sleep(self._poll_interval)

        logger.info(
            "FillMonitor stopped (cycles=%d fills=%d resolutions=%d)",
            self._cycles_run, self._fills_detected, self._resolutions_detected,
        )

    async def stop(self):
        """Stop the monitor gracefully."""
        self._running = False
        logger.info("FillMonitor stop requested")

    # ------------------------------------------------------------------
    # Single cycle
    # ------------------------------------------------------------------

    async def _run_cycle(self):
        """One poll cycle: check fills, then check resolutions."""
        self._cycles_run += 1
        await self._check_fills()
        await self._check_resolutions()

    # ------------------------------------------------------------------
    # Fill detection
    # ------------------------------------------------------------------

    async def _check_fills(self):
        """Detect fills using Kalshi /portfolio/fills API (if available),
        falling back to order-by-order polling.

        The /portfolio/fills approach catches ALL fills including orders
        that were fully filled and removed from the open orders list
        between poll cycles.
        """
        if self._kalshi_client is not None:
            await self._check_fills_via_api()
        else:
            await self._check_fills_via_orders()

    async def _check_fills_via_api(self):
        """Poll /portfolio/fills for new fills. Catches fills even if
        the order was already removed from OrderManager."""
        try:
            fills = await self._kalshi_client.get_fills(limit=100)
        except Exception:
            logger.exception("FillMonitor: /portfolio/fills request failed")
            self._sync_errors += 1
            return

        for fill in fills:
            fill_id = fill.get("fill_id", fill.get("trade_id", ""))
            if not fill_id or fill_id in self._processed_fill_ids:
                continue

            # Skip fills from before this session started
            created_time = fill.get("created_time", "")
            if self._start_iso and created_time and created_time < self._start_iso:
                self._processed_fill_ids.add(fill_id)  # mark seen so we don't re-check
                continue

            self._processed_fill_ids.add(fill_id)

            market_id = fill.get("ticker", fill.get("market_ticker", ""))
            side = fill.get("side", "")  # "yes" or "no"
            count_str = fill.get("count_fp", fill.get("count", "0"))
            qty = Decimal(str(count_str))

            # Get price from the correct side
            if side == "yes":
                price_str = fill.get("yes_price_dollars", fill.get("yes_price_fixed", "0"))
            else:
                price_str = fill.get("no_price_dollars", fill.get("no_price_fixed", "0"))
            price = Decimal(str(price_str))

            if qty <= ZERO or not market_id:
                continue

            # Deploy capital for this fill
            fill_cost = qty * price
            if self._capital:
                try:
                    self._capital.deploy(fill_cost)
                except ValueError:
                    logger.warning(
                        "FillMonitor: insufficient capital for fill %s "
                        "(cost=%s, free=%s) — recording anyway",
                        fill_id, fill_cost, self._capital.free,
                    )

            # Record in inventory
            self._inventory.record_fill(
                market_id=market_id,
                side=side,
                quantity=qty,
                price=price,
            )

            # Update OrderManager state so it knows this order is filled.
            # Match fill to an open order on this market+side.
            order_id = fill.get("order_id", "")
            if order_id:
                self._om.record_fill(order_id, qty, price)
            else:
                # No order_id in fill — find matching open order by market+side
                market_orders = self._om.get_market_orders(market_id)
                side_orders = market_orders.get(side, [])
                for order in side_orders:
                    if order.status in (OrderStatus.LIVE, OrderStatus.PARTIALLY_FILLED):
                        self._om.record_fill(order.order_id, qty, price)
                        break

            self._fills_detected += 1

            logger.info(
                "fill_monitor: fill detected fill_id=%s qty=%s "
                "price=%s market=%s side=%s cost=%s",
                fill_id[:12], qty, price, market_id, side, fill_cost,
            )

            if self._on_fill:
                try:
                    self._on_fill(market_id, side, qty, price)
                except Exception:
                    logger.exception("on_fill callback error")

    async def _check_fills_via_orders(self):
        """Legacy: sync open orders and detect new fills.

        Important: sync_order_status already updates OrderRecord.filled_qty
        via _apply_sync_response. We must NOT call executor.notify_fill()
        (which calls om.record_fill and re-applies the fill to OrderRecord).
        Instead, we detect the delta from sync and forward directly to the
        inventory tracker.
        """
        live_orders = self._om.get_open_orders()

        for order in live_orders:
            # Snapshot filled qty before sync
            previously_notified = self._notified_fill_qty.get(
                order.order_id, ZERO,
            )

            old_filled = order.filled_qty
            try:
                resp = await self._om._client.get_order(order.order_id)
            except Exception:
                logger.exception(
                    "FillMonitor: sync failed for order %s", order.order_id,
                )
                self._sync_errors += 1
                continue

            # Apply the sync response (same as sync_order_status does)
            self._om._apply_sync_response(order, resp)

            # Detect new fill quantity vs what we've already notified
            current_filled = order.filled_qty
            new_fill_qty = current_filled - previously_notified

            if new_fill_qty > ZERO:
                self._inventory.record_fill(
                    market_id=order.market_id,
                    side=order.side,
                    quantity=new_fill_qty,
                    price=order.avg_fill_price,
                )
                self._notified_fill_qty[order.order_id] = current_filled
                self._fills_detected += 1

                logger.info(
                    "fill_monitor: fill detected order=%s new_qty=%s "
                    "total_filled=%s price=%s market=%s side=%s",
                    order.order_id, new_fill_qty, current_filled,
                    order.avg_fill_price, order.market_id, order.side,
                )

                if self._on_fill:
                    try:
                        self._on_fill(
                            order.market_id, order.side,
                            new_fill_qty, order.avg_fill_price,
                        )
                    except Exception:
                        logger.exception("on_fill callback error")

    # ------------------------------------------------------------------
    # Resolution detection
    # ------------------------------------------------------------------

    async def _check_resolutions(self):
        """Check for expired markets and resolve them."""
        if not self._inventory:
            return

        positions = self._inventory.get_all_positions()
        if not positions:
            return

        now = self._clock()

        for market_id, position in list(positions.items()):
            if market_id in self._resolved_markets:
                continue

            if not position.has_position:
                continue

            # Check if market has expired by querying the engine's feed
            market = self._get_market(market_id)
            if market is None:
                continue

            # Check expiry
            end_timestamp = market.end_time.timestamp()
            if now < end_timestamp:
                continue

            # Market has expired — cancel any lingering orders first
            try:
                await self._executor.cancel_market_orders(market_id)
            except Exception:
                logger.exception(
                    "FillMonitor: failed to cancel orders for expired market %s",
                    market_id,
                )

            # Determine winning side
            winning_side = self._determine_winner(market)
            if winning_side is None:
                logger.warning(
                    "FillMonitor: cannot determine winner for %s (no price data)",
                    market_id[:12],
                )
                continue

            # Resolve via engine
            result = self._engine.resolve_market(market_id, winning_side)
            self._resolved_markets.add(market_id)
            self._resolutions_detected += 1

            if self._on_resolution:
                try:
                    pnl = result.realized_pnl if result else ZERO
                    self._on_resolution(market_id, winning_side, pnl)
                except Exception:
                    logger.exception("on_resolution callback error")

            logger.info(
                "fill_monitor: market resolved id=%s winner=%s",
                market_id[:12], winning_side,
            )

    def _get_market(self, market_id: str):
        """Get market data from the engine's feed."""
        try:
            markets = self._engine._feed.markets
            return markets.get(market_id)
        except AttributeError:
            return None

    def _determine_winner(self, market) -> Optional[str]:
        """Determine the winning side of an expired market.

        Resolution priority:
        1. If Kalshi has already resolved (market.result is set), use that.
        2. Use floor_strike from the market (the actual Kalshi strike price)
           compared against current BTC price.
        3. Fall back to PriceTracker snapshot (paper trading only).

        Args:
            market: KalshiMarket/CryptoMarket with floor_strike and result.

        Returns:
            "yes" or "no", or None if resolution data unavailable.
        """
        # 1. Check if Kalshi already resolved this market
        result = getattr(market, 'result', None)
        if result in ("yes", "no"):
            return result

        # 2. Use floor_strike (the actual market strike price) if available
        floor_strike = getattr(market, 'floor_strike', None)
        if isinstance(floor_strike, Decimal) and self._price_source is not None:
            current_price = self._get_current_price()
            if current_price is not None:
                # "Will BTC be above $X?" — YES wins if current >= strike
                if current_price >= floor_strike:
                    return "yes"
                return "no"

        # 3. Fall back to PriceTracker snapshot (paper trading only)
        if self._price_source is None:
            return None

        current_price = self._get_current_price()
        if current_price is None:
            return None

        open_price = self._get_open_price(market)
        if open_price is None:
            return None

        if current_price >= open_price:
            return "yes"
        return "no"

    def _get_current_price(self) -> Optional[Decimal]:
        """Get the current BTC price from the price source."""
        for attr in ('current_price', 'last_price'):
            val = getattr(self._price_source, attr, None)
            if isinstance(val, Decimal):
                return val
        return None

    def _get_open_price(self, market) -> Optional[Decimal]:
        """Get the opening price for a market (paper trading fallback).

        Checks the price_source for a get_open_price method or
        snapshot data. Falls back to None.
        """
        # If price source has a snapshots dict (like PriceTracker)
        if hasattr(self._price_source, 'snapshots'):
            snapshot = self._price_source.snapshots.get(market.condition_id)
            if snapshot is not None and snapshot.open_price > ZERO:
                return snapshot.open_price

        # If price source has a get_open_price method
        if hasattr(self._price_source, 'get_open_price'):
            return self._price_source.get_open_price(market.condition_id)

        # If the market itself stores an opening price reference
        if hasattr(market, 'open_price') and market.open_price is not None:
            return market.open_price

        return None
