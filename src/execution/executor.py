"""
MakerExecutor — limit maker order execution for the market-making strategy.

Bridges the MM engine and the OrderManager. Translates high-level
instructions (place spread, update bid, cancel market) into OrderManager
calls and forwards fill notifications to the InventoryTracker.

Side terminology: "yes"/"no" (Kalshi). "Up"/"Down" accepted for compat.
"""

import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config.settings import (
    MM_MIN_BID_PRICE,
    MM_MAX_BID_PRICE,
    MM_MIN_BOOK_SIZE,
)

logger = logging.getLogger(__name__)

MIN_ORDER_SIZE = MM_MIN_BOOK_SIZE


# ---------------------------------------------------------------------------
# MakerExecutor result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MakerOrderResult:
    """Outcome of a maker order placement or update."""
    success: bool
    order_id: str = ""
    market_id: str = ""
    side: str = ""
    price: Optional[Decimal] = None
    size: Optional[Decimal] = None
    reason: str = ""


@dataclass(frozen=True)
class SpreadPlacementResult:
    """Outcome of placing a multi-level two-sided spread."""
    up_results: List[MakerOrderResult]
    down_results: List[MakerOrderResult]

    @property
    def up_result(self) -> MakerOrderResult:
        """Backward compat: first Up level result."""
        if self.up_results:
            return self.up_results[0]
        return MakerOrderResult(success=False, reason="no_levels")

    @property
    def down_result(self) -> MakerOrderResult:
        """Backward compat: first Down level result."""
        if self.down_results:
            return self.down_results[0]
        return MakerOrderResult(success=False, reason="no_levels")

    @property
    def both_success(self) -> bool:
        return (all(r.success for r in self.up_results)
                and all(r.success for r in self.down_results))

    @property
    def any_success(self) -> bool:
        return (any(r.success for r in self.up_results)
                or any(r.success for r in self.down_results))


# ---------------------------------------------------------------------------
# MakerExecutor — limit order execution for market-making
# ---------------------------------------------------------------------------

class MakerExecutor:
    """Execution layer for market-making limit orders.

    Bridges the decision engine and the OrderManager. Translates
    high-level instructions (place spread, update bid, cancel market)
    into OrderManager calls. Forwards fill notifications to the
    InventoryTracker.

    Does NOT make trading decisions — purely an execution layer.

    Usage:
        from src.engine.order_manager import OrderManager, DryRunOrderClient
        from src.engine.inventory import InventoryTracker

        client = DryRunOrderClient()
        order_mgr = OrderManager(client)
        inventory = InventoryTracker()
        executor = MakerExecutor(order_mgr, inventory)

        result = await executor.place_spread(
            market_id="0xabc", up_token="tok1", down_token="tok2",
            up_price=Decimal("0.47"), up_size=Decimal("100"),
            down_price=Decimal("0.48"), down_size=Decimal("100"),
        )
    """

    def __init__(
        self,
        order_manager,  # OrderManager (not imported here to avoid circular)
        inventory_tracker,  # InventoryTracker
        *,
        min_price: Decimal = MM_MIN_BID_PRICE,
        max_price: Decimal = MM_MAX_BID_PRICE,
        min_size: Decimal = MIN_ORDER_SIZE,
    ):
        self._om = order_manager
        self._inventory = inventory_tracker
        self._min_price = min_price
        self._max_price = max_price
        self._min_size = min_size
        self._placement_count = 0

    @property
    def placement_count(self) -> int:
        return self._placement_count

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    def _validate_price(self, price: Decimal, label: str) -> Optional[str]:
        """Returns error string if invalid, None if ok."""
        if price < self._min_price:
            return f"{label} price {price} below minimum {self._min_price}"
        if price > self._max_price:
            return f"{label} price {price} above maximum {self._max_price}"
        return None

    def _validate_size(self, size: Decimal, label: str) -> Optional[str]:
        if size < self._min_size:
            return f"{label} size {size} below minimum {self._min_size}"
        return None

    # ------------------------------------------------------------------
    # Place single order
    # ------------------------------------------------------------------

    async def place_maker_bid(
        self,
        market_id: str,
        side: str,
        token_id: str,
        price: Decimal,
        size: Decimal,
        timeframe: str = "15m",
    ) -> MakerOrderResult:
        """Place a limit buy order for one side of a market.

        Args:
            market_id: Market ticker (Kalshi) or condition_id (Polymarket).
            side: "yes"/"no" (Kalshi) or "Up"/"Down" (legacy).
            token_id: Market ticker (Kalshi) or token_id (Polymarket).
            price: Bid price.
            size: Number of contracts.
            timeframe: Market timeframe for fee calculation.
        """
        # Validate
        err = self._validate_price(price, side)
        if err:
            self._log_maker("rejected", market_id, side, price, size, reason=err)
            return MakerOrderResult(
                success=False, market_id=market_id, side=side,
                price=price, size=size, reason=err,
            )

        err = self._validate_size(size, side)
        if err:
            self._log_maker("rejected", market_id, side, price, size, reason=err)
            return MakerOrderResult(
                success=False, market_id=market_id, side=side,
                price=price, size=size, reason=err,
            )

        if side not in ("yes", "no", "Up", "Down"):
            reason = f"invalid side: {side}"
            return MakerOrderResult(
                success=False, market_id=market_id, side=side,
                price=price, size=size, reason=reason,
            )

        # Place via order manager
        try:
            record = await self._om.place_order(
                market_id=market_id,
                side=side,
                token_id=token_id,
                price=price,
                size=size,
                timeframe=timeframe,
            )
        except ValueError as e:
            reason = str(e)
            self._log_maker("failed", market_id, side, price, size, reason=reason)
            return MakerOrderResult(
                success=False, market_id=market_id, side=side,
                price=price, size=size, reason=reason,
            )

        from src.engine.order_manager import OrderStatus
        if record.status == OrderStatus.FAILED:
            self._log_maker("failed", market_id, side, price, size, reason="order_failed")
            return MakerOrderResult(
                success=False, order_id=record.order_id,
                market_id=market_id, side=side,
                price=price, size=size, reason="order_failed",
            )

        self._placement_count += 1
        self._log_maker("placed", market_id, side, price, size, order_id=record.order_id)
        return MakerOrderResult(
            success=True, order_id=record.order_id,
            market_id=market_id, side=side,
            price=price, size=size, reason="placed",
        )

    # ------------------------------------------------------------------
    # Update existing order
    # ------------------------------------------------------------------

    async def update_bid(
        self,
        order_id: str,
        new_price: Decimal,
        new_size: Decimal,
    ) -> MakerOrderResult:
        """Cancel and replace an existing order at a new price/size.

        Validates the new price/size before forwarding to OrderManager.
        """
        # Look up existing order for context
        existing = self._om.get_order(order_id)
        if existing is None:
            return MakerOrderResult(
                success=False, order_id=order_id,
                reason="unknown order_id",
            )

        err = self._validate_price(new_price, existing.side)
        if err:
            return MakerOrderResult(
                success=False, order_id=order_id,
                market_id=existing.market_id, side=existing.side,
                price=new_price, size=new_size, reason=err,
            )

        err = self._validate_size(new_size, existing.side)
        if err:
            return MakerOrderResult(
                success=False, order_id=order_id,
                market_id=existing.market_id, side=existing.side,
                price=new_price, size=new_size, reason=err,
            )

        new_record = await self._om.update_order(order_id, new_price, new_size)
        if new_record is None:
            self._log_maker(
                "update_failed", existing.market_id, existing.side,
                new_price, new_size, order_id=order_id,
            )
            return MakerOrderResult(
                success=False, order_id=order_id,
                market_id=existing.market_id, side=existing.side,
                price=new_price, size=new_size, reason="update_failed",
            )

        self._log_maker(
            "updated", existing.market_id, existing.side,
            new_price, new_size, order_id=new_record.order_id,
            replaced=order_id,
        )
        return MakerOrderResult(
            success=True, order_id=new_record.order_id,
            market_id=existing.market_id, side=existing.side,
            price=new_price, size=new_size, reason="updated",
        )

    # ------------------------------------------------------------------
    # Cancel
    # ------------------------------------------------------------------

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a single order by ID. Returns True if cancelled."""
        return await self._om.cancel_order(order_id)

    async def cancel_market_orders(self, market_id: str) -> int:
        """Cancel both sides for a market. Returns count cancelled."""
        cancelled = await self._om.cancel_all_for_market(market_id)
        self._log_maker("cancel_market", market_id, "", None, None, count=cancelled)
        return cancelled

    async def cancel_all(self) -> int:
        """Kill switch: cancel all open orders across all markets."""
        cancelled = await self._om.cancel_all()
        self._log_maker("cancel_all", "", "", None, None, count=cancelled)
        return cancelled

    # ------------------------------------------------------------------
    # Place spread (both sides)
    # ------------------------------------------------------------------

    async def place_spread(
        self,
        market_id: str,
        up_token: str,
        down_token: str,
        up_prices: Optional[List[Decimal]] = None,
        up_sizes: Optional[List[Decimal]] = None,
        down_prices: Optional[List[Decimal]] = None,
        down_sizes: Optional[List[Decimal]] = None,
        timeframe: str = "15m",
        # Legacy single-level params for backward compat
        up_price: Optional[Decimal] = None,
        up_size: Optional[Decimal] = None,
        down_price: Optional[Decimal] = None,
        down_size: Optional[Decimal] = None,
    ) -> SpreadPlacementResult:
        """Place limit buy orders on both sides of a market.

        Supports multi-level grid: pass lists of prices/sizes per side.
        Uses "yes" for up_token side and "no" for down_token side.
        """
        # Backward compat: wrap single values into lists
        if up_prices is None and up_price is not None:
            up_prices = [up_price]
            up_sizes = [up_size]
        if down_prices is None and down_price is not None:
            down_prices = [down_price]
            down_sizes = [down_size]

        up_prices = up_prices or []
        up_sizes = up_sizes or []
        down_prices = down_prices or []
        down_sizes = down_sizes or []

        up_results = []
        for price, size in zip(up_prices, up_sizes):
            r = await self.place_maker_bid(
                market_id=market_id, side="yes", token_id=up_token,
                price=price, size=size, timeframe=timeframe,
            )
            up_results.append(r)

        down_results = []
        for price, size in zip(down_prices, down_sizes):
            r = await self.place_maker_bid(
                market_id=market_id, side="no", token_id=down_token,
                price=price, size=size, timeframe=timeframe,
            )
            down_results.append(r)

        return SpreadPlacementResult(up_results=up_results, down_results=down_results)

    # ------------------------------------------------------------------
    # Fill notification bridge
    # ------------------------------------------------------------------

    def notify_fill(
        self,
        order_id: str,
        fill_qty: Decimal,
        fill_price: Decimal,
    ) -> None:
        """Called when a fill is detected (by fill monitor or sync).

        Updates the OrderManager's fill tracking, then forwards the
        fill to the InventoryTracker.
        """
        # Update order manager
        record = self._om.record_fill(order_id, fill_qty, fill_price)
        if record is None:
            logger.warning("notify_fill: unknown order %s", order_id)
            return

        # Forward to inventory tracker
        self._inventory.record_fill(
            market_id=record.market_id,
            side=record.side,
            quantity=fill_qty,
            price=fill_price,
            timeframe=record.timeframe,
        )

        self._log_maker(
            "fill_recorded", record.market_id, record.side,
            fill_price, fill_qty, order_id=order_id,
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_maker(
        self,
        event: str,
        market_id: str,
        side: str,
        price: Optional[Decimal],
        size: Optional[Decimal],
        **extra,
    ) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": f"maker_{event}",
            "market_id": market_id,
            "side": side,
            "price": str(price) if price is not None else None,
            "size": str(size) if size is not None else None,
        }
        entry.update({k: str(v) for k, v in extra.items()})
        logger.info("maker_executor %s", json.dumps(entry, default=str))
