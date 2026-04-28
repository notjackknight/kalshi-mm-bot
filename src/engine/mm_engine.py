"""
Market Making Engine — spread-driven orchestrator for the MM strategy.

Every cycle (~500ms), for each active market from KalshiFeed:

1. Skip if too close to expiry (< MM_MIN_TIME_REMAINING_S)
2. Risk check (kill switch, daily loss, etc.)
3. Capital check (enough free capital for new positions?)
4. Get order books and compute spread via SpreadCalculator
5. Place / update / cancel orders based on spread quote
6. Sync fills via OrderManager
7. Resolve expired markets via InventoryTracker

Side mapping: YES = "yes" (Up), NO = "no" (Down).
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Callable, Dict, List, Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config.settings import (
    MM_MIN_TIME_REMAINING_S, MM_NUM_LEVELS, MM_LEVEL_SPACING,
    KALSHI_FEE_MULTIPLIER, KALSHI_MAKER_FEE_FRACTION,
    INVENTORY_SKEW_MAX_CENTS, INVENTORY_SKEW_SENSITIVITY, INVENTORY_IMBALANCE_HARD_LIMIT,
)
from src.engine.spread import BookSide, SpreadQuote, compute_spread_quote
from src.engine.order_manager import OrderManager, OrderStatus
from src.engine.inventory import InventoryTracker
from src.execution.executor import MakerExecutor
from src.risk.risk_manager import RiskManager
from src.risk.capital import CapitalTracker

# Import KalshiFeed as the primary feed, with backward-compat alias
try:
    from src.feeds.kalshi_feed import KalshiFeed, KalshiMarket, TokenBook
    PolymarketFeed = KalshiFeed
    CryptoMarket = KalshiMarket
except ImportError:
    from src.feeds.polymarket_feed import PolymarketFeed, CryptoMarket, TokenBook

logger = logging.getLogger(__name__)

ZERO = Decimal("0")

# Defaults
DEFAULT_CYCLE_INTERVAL_S = 0.5
DEFAULT_MAX_CAPITAL_PER_MARKET = Decimal("200")
DEFAULT_PRICE_UPDATE_THRESHOLD = Decimal("0.02")


@dataclass
class CycleMetrics:
    """Metrics tracked across engine cycles."""
    markets_active: int = 0
    orders_open: int = 0
    spreads_placed: int = 0
    spreads_updated: int = 0
    spreads_cancelled: int = 0
    fills_detected: int = 0
    markets_resolved: int = 0
    cumulative_pnl: Decimal = ZERO
    cycles_run: int = 0


def _token_book_to_book_side(tb: TokenBook) -> BookSide:
    """Convert a PolymarketFeed TokenBook to a SpreadCalculator BookSide."""
    return BookSide(
        best_bid=tb.best_bid,
        best_bid_size=tb.best_bid_size,
        best_ask=tb.best_ask,
        best_ask_size=tb.best_ask_size,
    )


class MarketMakingEngine:
    """Spread-driven orchestrator for the market-making strategy.

    Main loop evaluates all active markets every cycle, deciding whether
    to place, update, or cancel limit orders on both sides.

    Constructor args:
        polymarket_feed: Discovers markets and provides order books.
        executor: MakerExecutor for order placement/cancellation.
        spread_calculator: The compute_spread_quote function.
        inventory_tracker: Tracks per-market token positions and P&L.
        risk_manager: Pre-trade gating and kill switch.
        capital_tracker: Tracks free/deployed capital.
        cycle_interval_s: Seconds between cycles (default 0.5).
        max_capital_per_market: Max USDC allocated per market (default $200).
        price_update_threshold: Min price change to trigger order update (default $0.02).
        clock: Optional callable returning current UTC datetime (for testing).
    """

    def __init__(
        self,
        polymarket_feed: PolymarketFeed,
        executor: MakerExecutor,
        spread_calculator: Callable = compute_spread_quote,
        inventory_tracker: InventoryTracker = None,
        risk_manager: RiskManager = None,
        capital_tracker: CapitalTracker = None,
        *,
        cycle_interval_s: float = DEFAULT_CYCLE_INTERVAL_S,
        max_capital_per_market: Decimal = DEFAULT_MAX_CAPITAL_PER_MARKET,
        price_update_threshold: Decimal = DEFAULT_PRICE_UPDATE_THRESHOLD,
        num_levels: int = MM_NUM_LEVELS,
        level_spacing: Decimal = MM_LEVEL_SPACING,
        clock: Optional[Callable[[], datetime]] = None,
    ):
        self._feed = polymarket_feed
        self._executor = executor
        self._spread_calc = spread_calculator
        self._inventory = inventory_tracker
        self._risk = risk_manager
        self._capital = capital_tracker
        self._cycle_interval = cycle_interval_s
        self._max_capital_per_market = max_capital_per_market
        self._price_update_threshold = price_update_threshold
        self._num_levels = num_levels
        self._level_spacing = level_spacing
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._running = False
        self._metrics = CycleMetrics()
        # Track which markets we've already resolved to avoid double-resolution
        self._resolved_markets: set[str] = set()
        # Staggered market entry: only onboard N new markets per cycle
        self._onboarded: set[str] = set()
        self._markets_per_cycle: int = 2

    @property
    def metrics(self) -> CycleMetrics:
        return self._metrics

    @property
    def running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self):
        """Run the market-making loop until stop() is called."""
        self._running = True
        logger.info("MarketMakingEngine starting (cycle=%.1fs)", self._cycle_interval)

        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("MM engine cycle error")

            await asyncio.sleep(self._cycle_interval)

        logger.info("MarketMakingEngine stopped (cycles=%d)", self._metrics.cycles_run)

    async def stop(self):
        """Stop the engine gracefully."""
        self._running = False
        logger.info("MarketMakingEngine stop requested")

    # ------------------------------------------------------------------
    # Single cycle
    # ------------------------------------------------------------------

    async def _run_cycle(self):
        """Execute one full cycle: evaluate all markets, sync fills, resolve."""
        now = self._clock()
        markets = self._feed.markets  # dict[condition_id -> CryptoMarket]

        self._metrics.markets_active = len(markets)
        self._metrics.cycles_run += 1

        # Step 1: Check risk — if kill switch active, cancel everything and bail
        if self._risk and self._risk.kill_switch_active:
            cancelled = await self._executor.cancel_all()
            if cancelled > 0:
                logger.warning("Kill switch active — cancelled %d orders", cancelled)
            return

        # Step 2: Evaluate markets (staggered onboarding)
        # Already-onboarded markets are always evaluated; new markets are
        # admitted up to _markets_per_cycle per cycle to prevent fill avalanche.
        new_this_cycle = 0
        for condition_id, market in list(markets.items()):
            if condition_id not in self._onboarded:
                if new_this_cycle >= self._markets_per_cycle:
                    continue  # defer to next cycle
                self._onboarded.add(condition_id)
                new_this_cycle += 1
                logger.info(
                    "Onboarding market %s (%d total)",
                    condition_id[:12], len(self._onboarded),
                )
            try:
                await self._evaluate_market(now, condition_id, market)
            except Exception:
                logger.exception("Error evaluating market %s", condition_id[:12])

        # Prune resolved/expired markets from onboarded set
        self._onboarded &= set(markets.keys())

        # Step 3: Sync fills
        fills_before = self._count_filled_orders()
        await self._sync_fills()
        fills_after = self._count_filled_orders()
        new_fills = fills_after - fills_before
        if new_fills > 0:
            self._metrics.fills_detected += new_fills

        # Step 4: Resolve expired markets
        await self._resolve_expired_markets(now, markets)

        # Step 5: Update metrics
        self._metrics.orders_open = self._executor._om.live_order_count
        if self._inventory:
            exposure = self._inventory.get_total_exposure()
            # cumulative_pnl = sum of resolved results
            resolved = self._inventory.get_resolved()
            if resolved:
                self._metrics.cumulative_pnl = sum(
                    r.realized_pnl for r in resolved
                )

        self._log_cycle(now)

    # ------------------------------------------------------------------
    # Per-market evaluation
    # ------------------------------------------------------------------

    async def _evaluate_market(
        self,
        now: datetime,
        condition_id: str,
        market: CryptoMarket,
    ):
        """Evaluate a single market and decide action."""
        time_remaining_s = Decimal(
            str(max(0, (market.end_time - now).total_seconds()))
        )

        existing_orders = self._executor._om.get_market_orders(condition_id)
        yes_live = existing_orders.get("yes", [])
        no_live = existing_orders.get("no", [])
        has_orders = len(yes_live) > 0 or len(no_live) > 0

        # 1. Time check — cancel if too close to expiry
        if time_remaining_s < MM_MIN_TIME_REMAINING_S:
            if has_orders:
                cancelled = await self._executor.cancel_market_orders(condition_id)
                if cancelled > 0:
                    self._metrics.spreads_cancelled += 1
                    self._log_decision(
                        condition_id, time_remaining_s, "cancel_near_expiry",
                    )
            return

        # 2. Per-side risk check — directional exposure blocks only the
        #    overweight side, allowing the underweight side to rebalance.
        yes_allowed = True
        no_allowed = True
        if self._risk:
            yes_decision = self._risk.check(Decimal("1"), "yes")
            no_decision = self._risk.check(Decimal("1"), "no")
            yes_allowed = yes_decision.approved
            no_allowed = no_decision.approved

            if not yes_allowed and not no_allowed:
                if has_orders:
                    await self._executor.cancel_market_orders(condition_id)
                    self._metrics.spreads_cancelled += 1
                self._log_decision(
                    condition_id, time_remaining_s,
                    f"risk_rejected_both: {yes_decision.reason}",
                )
                return

        # 3. Capital check — skip new placements if no free capital
        #    Also check per-market deployed capital from inventory
        has_free_capital = True
        if self._capital:
            capital_per_side = self._max_capital_per_market / 2
            has_free_capital = self._capital.free >= capital_per_side

        # Per-market capital limit: don't place NEW orders if market is full.
        # This check applies even when orders already exist — otherwise filled
        # orders get immediately replaced, creating a runaway accumulation loop.
        market_at_cap = False
        yes_at_cap = False
        no_at_cap = False
        if self._inventory:
            position = self._inventory.get_position(condition_id)
            if position:
                cap_per_side = self._max_capital_per_market / 2
                if position.total_cost >= self._max_capital_per_market:
                    market_at_cap = True
                if position.yes_cost_basis >= cap_per_side:
                    yes_at_cap = True
                if position.no_cost_basis >= cap_per_side:
                    no_at_cap = True

        if not has_free_capital or market_at_cap:
            if has_orders and market_at_cap:
                # Market is at cap but has open orders — don't cancel them,
                # just don't place any new ones. Log and skip placement.
                self._log_decision(
                    condition_id, time_remaining_s, "hold_market_at_cap",
                )
                return
            if not has_orders:
                self._log_decision(
                    condition_id, time_remaining_s,
                    "skip_no_capital" if not has_free_capital else "skip_market_at_cap",
                )
                return

        # 4. Get order book and compute spread
        # KalshiFeed provides up_book/down_book (YES/NO mapped to Up/Down)
        yes_book = _token_book_to_book_side(market.up_book)
        no_book = _token_book_to_book_side(market.down_book)

        # Dynamic grid levels based on book depth
        effective_levels = self._num_levels
        yes_best = yes_book.best_bid
        no_best = no_book.best_bid
        depth_threshold_low = Decimal("0.10")
        depth_threshold_high = Decimal("0.20")
        if (yes_best is None or yes_best < depth_threshold_low) and \
           (no_best is None or no_best < depth_threshold_low):
            effective_levels = 1
        elif (yes_best is None or yes_best < depth_threshold_high) and \
             (no_best is None or no_best < depth_threshold_high):
            effective_levels = min(2, self._num_levels)

        # Get fee multiplier from market (Kalshi) or use default
        fee_mult = getattr(market, 'fee_multiplier', KALSHI_FEE_MULTIPLIER)

        quote = self._spread_calc(
            yes_book, no_book, time_remaining_s,
            timeframe=getattr(market, 'timeframe', '15m'),
            fee_multiplier=fee_mult,
            num_levels=effective_levels,
            level_spacing=self._level_spacing,
        )

        # 5. Log immediate arb if detected
        if quote.immediate_arb:
            logger.info(
                "IMMEDIATE ARB detected: market=%s profit=%s",
                condition_id[:12], quote.immediate_arb_profit,
            )

        # 6. Inventory skew — adjust bid prices based on position imbalance
        #    to attract fills on the underweight side and repel fills on the
        #    overweight side. Also hard-block the overweight side if imbalance
        #    is too large.
        yes_imbalance_blocked = False
        no_imbalance_blocked = False
        if self._inventory:
            position = self._inventory.get_position(condition_id)
            if position and position.has_position:
                delta = position.yes_contracts - position.no_contracts
                # Hard cutoff: block overweight side entirely
                if delta > INVENTORY_IMBALANCE_HARD_LIMIT:
                    yes_imbalance_blocked = True
                    logger.info(
                        "inventory_skew: market=%s YES blocked (delta=%s > %s)",
                        condition_id[:12], delta, INVENTORY_IMBALANCE_HARD_LIMIT,
                    )
                elif delta < -INVENTORY_IMBALANCE_HARD_LIMIT:
                    no_imbalance_blocked = True
                    logger.info(
                        "inventory_skew: market=%s NO blocked (delta=%s < -%s)",
                        condition_id[:12], delta, INVENTORY_IMBALANCE_HARD_LIMIT,
                    )

                # Continuous skew: shift prices
                quote = self._apply_inventory_skew(quote, delta, yes_book, no_book)

        # Block NEW placement on sides that have hit their per-side capital cap
        # or are blocked by inventory imbalance hard limit.
        yes_placement_allowed = yes_allowed and not yes_at_cap and not yes_imbalance_blocked
        no_placement_allowed = no_allowed and not no_at_cap and not no_imbalance_blocked

        if not has_orders:
            await self._place_new_spread(
                condition_id, market, quote, time_remaining_s,
                up_allowed=yes_placement_allowed, down_allowed=no_placement_allowed,
            )
        else:
            await self._maybe_update_spread(
                condition_id, market, quote, existing_orders, time_remaining_s,
                up_allowed=yes_allowed and not yes_imbalance_blocked,
                down_allowed=no_allowed and not no_imbalance_blocked,
                up_placement_allowed=yes_placement_allowed,
                down_placement_allowed=no_placement_allowed,
            )

    # ------------------------------------------------------------------
    # Order placement / update
    # ------------------------------------------------------------------

    async def _place_new_spread(
        self,
        condition_id: str,
        market: CryptoMarket,
        quote: SpreadQuote,
        time_remaining_s: Decimal,
        *,
        up_allowed: bool = True,
        down_allowed: bool = True,
    ):
        """Place a new multi-level two-sided spread on a market."""
        yes_prices = list(quote.up_levels) if quote.up_levels else [quote.up_bid_price]
        no_prices = list(quote.down_levels) if quote.down_levels else [quote.down_bid_price]
        num_levels = len(yes_prices)

        # Zero out blocked sides
        if not up_allowed:
            yes_prices = []
        if not down_allowed:
            no_prices = []

        if not yes_prices and not no_prices:
            return

        yes_sizes = [self._compute_side_size(p, num_levels) for p in yes_prices]
        no_sizes = [self._compute_side_size(p, num_levels) for p in no_prices]

        timeframe = getattr(market, 'timeframe', '15m')
        # On Kalshi, up_token and down_token both use the same ticker
        ticker = market.up_token.token_id
        result = await self._executor.place_spread(
            market_id=condition_id,
            up_token=ticker,
            down_token=ticker,
            up_prices=yes_prices,
            up_sizes=yes_sizes,
            down_prices=no_prices,
            down_sizes=no_sizes,
            timeframe=timeframe,
        )

        if result.any_success:
            self._metrics.spreads_placed += 1

        yes_ok = sum(1 for r in result.up_results if r.success)
        no_ok = sum(1 for r in result.down_results if r.success)
        blocked = []
        if not up_allowed:
            blocked.append("yes_blocked")
        if not down_allowed:
            blocked.append("no_blocked")
        block_info = f" [{','.join(blocked)}]" if blocked else ""
        self._log_decision(
            condition_id, time_remaining_s,
            f"placed_spread levels={num_levels} (yes={yes_ok}/{len(yes_prices) if yes_prices else 0}, "
            f"no={no_ok}/{len(no_prices) if no_prices else 0}){block_info}",
            quote=quote,
        )

    async def _maybe_update_spread(
        self,
        condition_id: str,
        market: CryptoMarket,
        quote: SpreadQuote,
        existing_orders: Dict,
        time_remaining_s: Decimal,
        *,
        up_allowed: bool = True,
        down_allowed: bool = True,
        up_placement_allowed: bool = True,
        down_placement_allowed: bool = True,
    ):
        """Update existing orders if prices have moved beyond threshold.

        Args:
            up_allowed/down_allowed: If False, CANCEL existing orders on that
                side (risk block — directional exposure).
            up_placement_allowed/down_placement_allowed: If False, don't place
                NEW orders on that side but keep existing resting orders
                (capital cap — side has already deployed enough).
        """
        updated = False
        target_yes = list(quote.up_levels) if quote.up_levels else [quote.up_bid_price]
        target_no = list(quote.down_levels) if quote.down_levels else [quote.down_bid_price]
        timeframe = getattr(market, 'timeframe', '15m')
        ticker = market.up_token.token_id  # same ticker for both sides on Kalshi

        for side_key, side_name, target_prices, allowed, placement_allowed in [
            ("yes", "yes", target_yes, up_allowed, up_placement_allowed),
            ("no", "no", target_no, down_allowed, down_placement_allowed),
        ]:
            # Cancel orders on risk-blocked sides
            if not allowed:
                for existing_order in existing_orders.get(side_key, []):
                    await self._executor.cancel_order(existing_order.order_id)
                continue
            existing = existing_orders.get(side_key, [])
            num_levels = len(target_prices)

            # Update existing orders that have drifted
            for existing_order in existing:
                if not target_prices:
                    continue
                nearest_target = min(target_prices, key=lambda t: abs(t - existing_order.price))
                price_diff = abs(nearest_target - existing_order.price)

                if price_diff >= self._price_update_threshold:
                    new_size = self._compute_side_size(nearest_target, num_levels)
                    result = await self._executor.update_bid(
                        existing_order.order_id, nearest_target, new_size,
                    )
                    if result.success:
                        updated = True

            # Place missing levels — only if side is not at capital cap
            if placement_allowed and len(existing) < num_levels:
                covered_targets = set()
                for ex in existing:
                    if target_prices:
                        nearest = min(target_prices, key=lambda t: abs(t - ex.price))
                        covered_targets.add(nearest)

                for target_price in target_prices:
                    if target_price not in covered_targets:
                        size = self._compute_side_size(target_price, num_levels)
                        r = await self._executor.place_maker_bid(
                            condition_id, side_name, ticker,
                            target_price, size, timeframe=timeframe,
                        )
                        if r.success:
                            updated = True

        if updated:
            self._metrics.spreads_updated += 1
            self._log_decision(
                condition_id, time_remaining_s, "updated_spread", quote=quote,
            )
        else:
            self._log_decision(
                condition_id, time_remaining_s, "hold", quote=quote,
            )

    def _compute_side_size(self, bid_price: Decimal, num_levels: int = 1) -> Decimal:
        """Compute order size for one level, splitting capital across levels.

        Includes maker fee in cost-per-contract so we don't over-order
        contracts we can't afford.
        """
        capital_per_side = self._max_capital_per_market / 2
        capital_per_level = capital_per_side / max(1, num_levels)
        if bid_price <= ZERO:
            return Decimal("1")  # Kalshi minimum = 1 contract
        # True cost per contract = price + maker_fee
        # maker_fee = fee_multiplier * 0.25 * price * (1 - price)
        ONE = Decimal("1")
        maker_fee_per_contract = KALSHI_FEE_MULTIPLIER * KALSHI_MAKER_FEE_FRACTION * bid_price * (ONE - bid_price)
        cost_per_contract = bid_price + maker_fee_per_contract
        size = capital_per_level / cost_per_contract
        # Round down to integer contracts and clamp to minimum
        size = size.to_integral_value()
        return max(size, Decimal("1"))

    def _apply_inventory_skew(
        self,
        quote: SpreadQuote,
        position_delta: Decimal,
        yes_book: BookSide,
        no_book: BookSide,
    ) -> SpreadQuote:
        """Adjust bid prices based on inventory imbalance.

        When the bot holds more YES than NO contracts (positive delta),
        reduce YES bids (repel fills) and increase NO bids (attract fills),
        and vice versa.

        This is the core adverse-selection defense: instead of blindly
        bidding at best_bid + offset on both sides, we skew prices toward
        the underweight side.

        Args:
            quote: Original SpreadQuote from the spread calculator.
            position_delta: yes_contracts - no_contracts (positive = YES-heavy).
            yes_book: YES side order book (for ask-crossing guard).
            no_book: NO side order book (for ask-crossing guard).

        Returns:
            New SpreadQuote with skewed price levels.
        """
        if INVENTORY_SKEW_SENSITIVITY <= ZERO:
            return quote

        # Compute skew ratio: [-1, 1]
        skew_ratio = position_delta / INVENTORY_SKEW_SENSITIVITY
        skew_ratio = max(Decimal("-1"), min(Decimal("1"), skew_ratio))

        if abs(skew_ratio) < Decimal("0.05"):
            return quote  # negligible skew, don't bother

        skew_amount = skew_ratio * INVENTORY_SKEW_MAX_CENTS

        # Apply skew: when YES-heavy (positive skew), lower YES bids, raise NO bids
        from src.engine.spread import _round_to_tick, _clamp, MM_MIN_BID_PRICE, MM_MAX_BID_PRICE

        def _skew_levels(levels: tuple, adjustment: Decimal, book: BookSide) -> tuple:
            """Adjust a tuple of price levels by the given amount."""
            if not levels:
                return levels
            result = []
            for price in levels:
                new_price = _round_to_tick(_clamp(
                    price + adjustment, MM_MIN_BID_PRICE, MM_MAX_BID_PRICE,
                ))
                # Guard: don't let skewed bid cross the ask
                if book.best_ask is not None and new_price >= book.best_ask:
                    new_price = _round_to_tick(book.best_ask - Decimal("0.01"))
                    new_price = _clamp(new_price, MM_MIN_BID_PRICE, MM_MAX_BID_PRICE)
                result.append(new_price)
            return tuple(result)

        # YES gets reduced when YES-heavy (skew_amount > 0)
        yes_levels = _skew_levels(quote.up_levels, -skew_amount, yes_book)
        # NO gets increased when YES-heavy (skew_amount > 0)
        no_levels = _skew_levels(quote.down_levels, skew_amount, no_book)

        yes_bid = yes_levels[0] if yes_levels else quote.up_bid_price
        no_bid = no_levels[0] if no_levels else quote.down_bid_price

        logger.debug(
            "inventory_skew: delta=%s ratio=%.2f skew=$%s "
            "yes_bid %s->%s no_bid %s->%s",
            position_delta, skew_ratio, skew_amount,
            quote.up_bid_price, yes_bid,
            quote.down_bid_price, no_bid,
        )

        # Return a new SpreadQuote with adjusted prices
        return SpreadQuote(
            up_bid_price=yes_bid,
            down_bid_price=no_bid,
            combined_cost=yes_bid + no_bid,
            guaranteed_profit=quote.guaranteed_profit,
            profit_with_rebates=quote.profit_with_rebates,
            actionable=quote.actionable,
            immediate_arb=quote.immediate_arb,
            immediate_arb_profit=quote.immediate_arb_profit,
            reason=quote.reason,
            up_levels=yes_levels,
            down_levels=no_levels,
        )

    # ------------------------------------------------------------------
    # Fill sync
    # ------------------------------------------------------------------

    async def _sync_fills(self):
        """Sync all open orders with CLOB to detect fills."""
        om = self._executor._om

        # Get all live orders before sync
        live_orders = om.get_open_orders()
        for order in live_orders:
            old_filled = order.filled_qty
            await om.sync_order_status(order.order_id)

            # Check if new fills occurred during sync
            updated = om.get_order(order.order_id)
            if updated and updated.filled_qty > old_filled:
                new_fill_qty = updated.filled_qty - old_filled
                # Notify executor (which updates inventory)
                self._executor.notify_fill(
                    order.order_id, new_fill_qty, updated.avg_fill_price,
                )

    def _count_filled_orders(self) -> int:
        """Count total filled orders for fill detection metrics."""
        return len(self._executor._om.get_orders_by_status(OrderStatus.FILLED))

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    async def _resolve_expired_markets(
        self,
        now: datetime,
        markets: Dict[str, CryptoMarket],
    ):
        """Resolve markets that have expired and have inventory positions."""
        if not self._inventory:
            return

        for condition_id, market in list(markets.items()):
            if condition_id in self._resolved_markets:
                continue

            time_remaining = (market.end_time - now).total_seconds()
            if time_remaining > 0:
                continue

            # Market has expired — check if we have a position
            position = self._inventory.get_position(condition_id)
            if position is None or not position.has_position:
                self._resolved_markets.add(condition_id)
                continue

            # Cancel any lingering orders
            await self._executor.cancel_market_orders(condition_id)

            # Determine winning side
            # For now, we need external resolution data. Use a placeholder
            # that the paper trader or fill monitor will override.
            # The engine itself doesn't know the outcome — it just marks
            # the market as needing resolution.
            # In practice, resolution is driven by the paper trader or
            # an external callback.
            self._resolved_markets.add(condition_id)
            self._metrics.markets_resolved += 1

            logger.info(
                "Market expired: %s — awaiting resolution",
                condition_id[:12],
            )

    def resolve_market(self, condition_id: str, winning_side: str):
        """Externally trigger market resolution.

        Called by the paper trader or fill monitor when the outcome is known.

        Args:
            condition_id: Market ticker.
            winning_side: "yes"/"no" (or "Up"/"Down" for legacy).
        """
        if not self._inventory:
            return

        result = self._inventory.record_resolution(condition_id, winning_side)
        self._resolved_markets.add(condition_id)
        self._metrics.markets_resolved += 1
        self._metrics.cumulative_pnl += result.realized_pnl

        # Release capital
        if self._capital and result.total_cost > ZERO:
            self._capital.release(result.total_cost)
            self._capital.add_pnl(result.realized_pnl)

        # Clean up inventory
        self._inventory.clear_resolved(condition_id)

        logger.info(
            "Market resolved: %s winner=%s pnl=%s payout=%s cost=%s",
            condition_id[:12], winning_side, result.realized_pnl,
            result.total_payout, result.total_cost,
        )
        return result

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_cycle(self, now: datetime):
        """Log summary of this cycle."""
        m = self._metrics
        logger.debug(
            "mm_cycle #%d: active=%d open_orders=%d placed=%d updated=%d "
            "cancelled=%d fills=%d resolved=%d pnl=%s",
            m.cycles_run, m.markets_active, m.orders_open,
            m.spreads_placed, m.spreads_updated, m.spreads_cancelled,
            m.fills_detected, m.markets_resolved, m.cumulative_pnl,
        )

    def _log_decision(
        self,
        condition_id: str,
        time_remaining_s: Decimal,
        action: str,
        quote: Optional[SpreadQuote] = None,
    ):
        """Log a per-market decision."""
        entry = {
            "ts": self._clock().isoformat(),
            "event": "mm_decision",
            "market_id": condition_id[:12],
            "time_remaining_s": str(time_remaining_s),
            "action": action,
        }
        if quote:
            entry.update({
                "up_bid": str(quote.up_bid_price),
                "down_bid": str(quote.down_bid_price),
                "combined_cost": str(quote.combined_cost),
                "guaranteed_profit": str(quote.guaranteed_profit),
                "actionable": quote.actionable,
                "immediate_arb": quote.immediate_arb,
            })

        # Add inventory info if available
        if self._inventory:
            pos = self._inventory.get_position(condition_id)
            if pos and pos.has_position:
                entry["inventory"] = {
                    "yes_contracts": str(pos.yes_contracts),
                    "no_contracts": str(pos.no_contracts),
                    "net_cost": str(pos.net_cost),
                }

        logger.info("mm_engine %s", json.dumps(entry, default=str))
