"""
Order Manager — manages the lifecycle of limit orders across all active markets.

For each market, up to MM_NUM_LEVELS orders per side (yes/no) may exist,
supporting multi-level grid placement. The order manager places, tracks,
updates, and cancels orders as instructed by the decision engine.

Defines a ClobOrderClient protocol for swapping between DryRunOrderClient
(paper trading) and the real Kalshi client.

Side mapping: "yes" = Up (price went up), "no" = Down (price went down).
"""

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Dict, List, Optional, Protocol


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Order status state machine
# ---------------------------------------------------------------------------
class OrderStatus(str, Enum):
    """Order lifecycle states.

    Transitions:
        PENDING -> OPEN | FAILED
        OPEN -> PARTIALLY_FILLED | FILLED | CANCELLED | EXPIRED
        PARTIALLY_FILLED -> FILLED | CANCELLED
    """
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"


# Valid transitions from each status
_VALID_TRANSITIONS: Dict[OrderStatus, set] = {
    OrderStatus.PENDING: {OrderStatus.OPEN, OrderStatus.FAILED, OrderStatus.CANCELLED},
    OrderStatus.OPEN: {
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
        OrderStatus.EXPIRED,
    },
    OrderStatus.PARTIALLY_FILLED: {
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
    },
    # Terminal states — no transitions out
    OrderStatus.FILLED: set(),
    OrderStatus.CANCELLED: set(),
    OrderStatus.EXPIRED: set(),
    OrderStatus.FAILED: set(),
}

TERMINAL_STATUSES = {
    OrderStatus.FILLED,
    OrderStatus.CANCELLED,
    OrderStatus.EXPIRED,
    OrderStatus.FAILED,
}

LIVE_STATUSES = {
    OrderStatus.PENDING,
    OrderStatus.OPEN,
    OrderStatus.PARTIALLY_FILLED,
}


# ---------------------------------------------------------------------------
# OrderRecord — local state for a single order
# ---------------------------------------------------------------------------
@dataclass
class OrderRecord:
    """Tracks the full state of a single limit order."""
    order_id: str
    market_id: str          # ticker (Kalshi) or condition_id (Polymarket)
    side: str               # "yes" or "no" (Kalshi); "Up"/"Down" accepted for compat
    token_id: str           # ticker (same as market_id on Kalshi)
    price: Decimal          # bid price
    size: Decimal           # requested number of contracts
    status: OrderStatus = OrderStatus.PENDING
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    filled_qty: Decimal = Decimal("0")
    avg_fill_price: Decimal = Decimal("0")
    timeframe: str = "15m"  # market timeframe for fee calculation

    @property
    def remaining_qty(self) -> Decimal:
        return self.size - self.filled_qty

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def is_live(self) -> bool:
        return self.status in LIVE_STATUSES

    def transition_to(self, new_status: OrderStatus) -> bool:
        """Attempt a state transition. Returns True if valid, False otherwise."""
        if new_status in _VALID_TRANSITIONS.get(self.status, set()):
            self.status = new_status
            self.updated_at = time.time()
            return True
        return False

    def apply_fill(self, fill_qty: Decimal, fill_price: Decimal) -> None:
        """Update fill tracking. Caller must also transition status."""
        if fill_qty <= Decimal("0"):
            return
        # Weighted average fill price
        total_value = self.avg_fill_price * self.filled_qty + fill_price * fill_qty
        self.filled_qty += fill_qty
        if self.filled_qty > Decimal("0"):
            self.avg_fill_price = total_value / self.filled_qty
        self.updated_at = time.time()


# ---------------------------------------------------------------------------
# ClobOrderClient protocol — abstraction over real CLOB
# ---------------------------------------------------------------------------
class ClobOrderClient(Protocol):
    """Protocol for placing/cancelling limit orders on Kalshi (or Polymarket CLOB)."""

    async def place_limit_order(
        self,
        ticker: str,
        side: str,
        price: Decimal,
        size: Decimal,
    ) -> dict:
        """Place a GTC limit BUY order.

        Args:
            ticker: Market ticker (Kalshi) or token_id (Polymarket).
            side: "yes"/"no" (Kalshi) or "BUY" (Polymarket).
            price: Bid price.
            size: Number of contracts/tokens.

        Returns dict with at minimum:
            - "orderID": str
            - "status": "LIVE" | "MATCHED" | "REJECTED" | ...
        """
        ...

    async def cancel_order(self, order_id: str) -> dict:
        """Cancel an open order.

        Returns dict with at minimum:
            - "orderID": str
            - "status": "CANCELLED" | ...
        """
        ...

    async def get_order(self, order_id: str) -> dict:
        """Get current order state.

        Returns dict with at minimum:
            - "orderID": str
            - "status": str
            - "filledSize": str (decimal)
            - "remainingSize": str (decimal)
        """
        ...


# ---------------------------------------------------------------------------
# DryRunOrderClient — simulates CLOB responses for paper trading
# ---------------------------------------------------------------------------
class DryRunOrderClient:
    """Simulates limit order placement without hitting Kalshi or Polymarket."""

    _counter: int = 0

    def __init__(self):
        # Track simulated order states so get_order works
        self._orders: Dict[str, dict] = {}

    async def place_limit_order(
        self,
        ticker: str,
        side: str,
        price: Decimal,
        size: Decimal,
    ) -> dict:
        DryRunOrderClient._counter += 1
        order_id = f"DRYRUN-{DryRunOrderClient._counter:06d}"
        record = {
            "orderID": order_id,
            "status": "LIVE",
            "price": str(price),
            "size": str(size),
            "filledSize": "0",
            "remainingSize": str(size),
            "ticker": ticker,
            "side": side,
        }
        self._orders[order_id] = record
        logger.info(
            "DRY RUN limit order: %s %s %s contracts @ %s (order=%s)",
            side, ticker, size, price, order_id,
        )
        return record

    async def cancel_order(self, order_id: str) -> dict:
        record = self._orders.get(order_id)
        if record is None:
            return {"orderID": order_id, "status": "NOT_FOUND"}
        record["status"] = "CANCELLED"
        logger.info("DRY RUN cancel: %s", order_id)
        return {"orderID": order_id, "status": "CANCELLED"}

    async def get_order(self, order_id: str) -> dict:
        record = self._orders.get(order_id)
        if record is None:
            return {"orderID": order_id, "status": "NOT_FOUND"}
        return dict(record)

    def simulate_fill(self, order_id: str, fill_qty: Decimal, fill_price: Decimal) -> bool:
        """Externally simulate a fill on a dry-run order. Returns False if order not found."""
        record = self._orders.get(order_id)
        if record is None:
            return False
        old_filled = Decimal(record["filledSize"])
        new_filled = old_filled + fill_qty
        size = Decimal(record["size"])
        new_filled = min(new_filled, size)
        record["filledSize"] = str(new_filled)
        record["remainingSize"] = str(size - new_filled)
        if new_filled >= size:
            record["status"] = "MATCHED"
        else:
            record["status"] = "LIVE"  # partially filled still shows LIVE
        return True


# ---------------------------------------------------------------------------
# OrderManager — core order lifecycle manager
# ---------------------------------------------------------------------------
class OrderManager:
    """Manages limit order lifecycle across all active markets.

    Responsibilities:
        - Place, cancel, update (cancel+replace) limit orders
        - Maintain local OrderRecord state per order
        - Sync local state with CLOB via polling
        - Provide query methods for open/filtered orders
        - Log all order mutations

    Does NOT decide prices or timing — the decision engine and spread
    calculator handle that. This class just executes instructions.
    """

    def __init__(self, client: ClobOrderClient):
        self._client = client
        # order_id -> OrderRecord
        self._orders: Dict[str, OrderRecord] = {}
        # market_id -> {"up": [order_id, ...], "down": [order_id, ...]}
        self._market_orders: Dict[str, Dict[str, List[str]]] = {}

    @property
    def order_count(self) -> int:
        return len(self._orders)

    @property
    def live_order_count(self) -> int:
        return sum(1 for o in self._orders.values() if o.is_live)

    # ------------------------------------------------------------------
    # Place
    # ------------------------------------------------------------------
    async def place_order(
        self,
        market_id: str,
        side: str,
        token_id: str,
        price: Decimal,
        size: Decimal,
        timeframe: str = "15m",
    ) -> OrderRecord:
        """Place a new limit BUY order for one side of a market.

        Args:
            market_id: Market ticker (Kalshi) or condition_id (Polymarket).
            side: "yes"/"no" (Kalshi) or "Up"/"Down" (legacy Polymarket).
            token_id: Market ticker (Kalshi) or token_id (Polymarket).
            price: Bid price.
            size: Number of contracts to buy.
            timeframe: Market timeframe for fee calculation.

        Returns:
            OrderRecord with current status (OPEN on success, FAILED on error).
        """
        if side not in ("yes", "no", "Up", "Down"):
            raise ValueError(f"side must be 'yes'/'no' (or 'Up'/'Down'), got '{side}'")

        # Check if max levels reached for this market+side
        from config.settings import MM_NUM_LEVELS
        live_ids = self._get_live_order_ids(market_id, side)
        if len(live_ids) >= MM_NUM_LEVELS:
            raise ValueError(
                f"Max {MM_NUM_LEVELS} live orders for {market_id} {side}: "
                f"already have {len(live_ids)}"
            )

        # Create local record in PENDING state
        record = OrderRecord(
            order_id="",  # will be filled by API response
            market_id=market_id,
            side=side,
            token_id=token_id,
            price=price,
            size=size,
            timeframe=timeframe,
        )

        # Call exchange API
        try:
            resp = await self._client.place_limit_order(
                ticker=token_id,
                side=side,
                price=price,
                size=size,
            )
        except Exception as e:
            record.order_id = ""
            record.transition_to(OrderStatus.FAILED)
            self._log_order_event("place_failed", record, error=str(e))
            return record

        order_id = resp.get("orderID", "")
        status_str = resp.get("status", "")
        record.order_id = order_id

        if status_str in ("REJECTED", "NOT_FOUND"):
            record.transition_to(OrderStatus.FAILED)
            self._log_order_event("place_rejected", record, api_status=status_str)
            return record

        # Successfully placed
        record.transition_to(OrderStatus.OPEN)
        self._orders[order_id] = record
        self._register_market_order(market_id, side, order_id)
        self._log_order_event("placed", record)
        return record

    # ------------------------------------------------------------------
    # Cancel
    # ------------------------------------------------------------------
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a single order by ID. Returns True if cancelled."""
        record = self._orders.get(order_id)
        if record is None:
            logger.warning("cancel_order: unknown order_id=%s", order_id)
            return False

        if record.is_terminal:
            logger.debug("cancel_order: order %s already terminal (%s)", order_id, record.status.value)
            return False

        try:
            resp = await self._client.cancel_order(order_id)
        except Exception as e:
            self._log_order_event("cancel_failed", record, error=str(e))
            return False

        resp_status = resp.get("status", "")
        if resp_status == "CANCELLED" or resp_status == "NOT_FOUND":
            record.transition_to(OrderStatus.CANCELLED)
            self._unregister_market_order(record.market_id, record.side, order_id)
            self._log_order_event("cancelled", record)
            return True

        self._log_order_event("cancel_unexpected", record, api_status=resp_status)
        return False

    async def cancel_all_for_market(self, market_id: str) -> int:
        """Cancel all live orders for a market. Returns count cancelled."""
        cancelled = 0
        slots = self._market_orders.get(market_id, {})
        for side in ("yes", "no", "up", "down"):
            for oid in list(slots.get(side, [])):
                record = self._orders.get(oid)
                if record is not None and record.is_live:
                    if await self.cancel_order(oid):
                        cancelled += 1
        return cancelled

    async def cancel_all(self) -> int:
        """Emergency kill switch: cancel ALL live orders. Returns count cancelled."""
        cancelled = 0
        live_ids = [oid for oid, rec in self._orders.items() if rec.is_live]
        for oid in live_ids:
            if await self.cancel_order(oid):
                cancelled += 1
        self._log_order_event("cancel_all", None, count=cancelled)
        return cancelled

    # ------------------------------------------------------------------
    # Update (cancel + replace)
    # ------------------------------------------------------------------
    async def update_order(
        self,
        order_id: str,
        new_price: Decimal,
        new_size: Decimal,
    ) -> Optional[OrderRecord]:
        """Cancel existing order and place a replacement at new price/size.

        Returns the new OrderRecord, or None if cancel failed.
        """
        old_record = self._orders.get(order_id)
        if old_record is None:
            logger.warning("update_order: unknown order_id=%s", order_id)
            return None

        if old_record.is_terminal:
            logger.warning(
                "update_order: order %s is terminal (%s), cannot update",
                order_id, old_record.status.value,
            )
            return None

        # Cancel the old order
        cancelled = await self.cancel_order(order_id)
        if not cancelled:
            logger.warning("update_order: failed to cancel %s", order_id)
            return None

        # Place replacement (preserve timeframe for correct fee calculations)
        new_record = await self.place_order(
            market_id=old_record.market_id,
            side=old_record.side,
            token_id=old_record.token_id,
            price=new_price,
            size=new_size,
            timeframe=old_record.timeframe,
        )
        self._log_order_event("updated", new_record, replaced=order_id)
        return new_record

    # ------------------------------------------------------------------
    # Sync with CLOB
    # ------------------------------------------------------------------
    async def sync_order_status(self, order_id: str) -> Optional[OrderRecord]:
        """Poll CLOB for current state of one order, update local record."""
        record = self._orders.get(order_id)
        if record is None:
            return None

        if record.is_terminal:
            return record

        try:
            resp = await self._client.get_order(order_id)
        except Exception as e:
            self._log_order_event("sync_failed", record, error=str(e))
            return record

        self._apply_sync_response(record, resp)
        return record

    async def sync_all_open_orders(self) -> int:
        """Sync all live orders with CLOB. Returns count synced."""
        synced = 0
        live_ids = [oid for oid, rec in self._orders.items() if rec.is_live]
        for oid in live_ids:
            await self.sync_order_status(oid)
            synced += 1
        return synced

    def _apply_sync_response(self, record: OrderRecord, resp: dict) -> None:
        """Reconcile local record with CLOB API response."""
        api_status = resp.get("status", "")
        filled_size = Decimal(resp.get("filledSize", "0"))
        remaining = Decimal(resp.get("remainingSize", str(record.size)))

        # Update fill tracking
        if filled_size > record.filled_qty:
            new_fill = filled_size - record.filled_qty
            # Use order price as fill price for sync (exact price unknown)
            record.apply_fill(new_fill, record.price)

        # Map API status to our enum
        if api_status == "MATCHED":
            record.transition_to(OrderStatus.FILLED)
            self._unregister_market_order(record.market_id, record.side, record.order_id)
            self._log_order_event("synced_filled", record)
        elif api_status == "CANCELLED":
            record.transition_to(OrderStatus.CANCELLED)
            self._unregister_market_order(record.market_id, record.side, record.order_id)
            self._log_order_event("synced_cancelled", record)
        elif api_status == "LIVE" and filled_size > Decimal("0"):
            record.transition_to(OrderStatus.PARTIALLY_FILLED)
            self._log_order_event("synced_partial", record)
        elif api_status == "NOT_FOUND":
            record.transition_to(OrderStatus.EXPIRED)
            self._unregister_market_order(record.market_id, record.side, record.order_id)
            self._log_order_event("synced_expired", record)

    # ------------------------------------------------------------------
    # Fill notification (called externally, e.g. by fill monitor)
    # ------------------------------------------------------------------
    def record_fill(self, order_id: str, fill_qty: Decimal, fill_price: Decimal) -> Optional[OrderRecord]:
        """Record a fill on an order. Returns updated record or None."""
        record = self._orders.get(order_id)
        if record is None:
            logger.warning("record_fill: unknown order_id=%s", order_id)
            return None

        record.apply_fill(fill_qty, fill_price)

        if record.filled_qty >= record.size:
            record.transition_to(OrderStatus.FILLED)
            self._unregister_market_order(record.market_id, record.side, record.order_id)
            self._log_order_event("filled", record)
        elif record.filled_qty > Decimal("0"):
            record.transition_to(OrderStatus.PARTIALLY_FILLED)
            self._log_order_event("partial_fill", record)

        return record

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------
    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        return self._orders.get(order_id)

    def get_open_orders(self, market_id: Optional[str] = None) -> List[OrderRecord]:
        """Get all live orders, optionally filtered by market."""
        orders = [o for o in self._orders.values() if o.is_live]
        if market_id is not None:
            orders = [o for o in orders if o.market_id == market_id]
        return orders

    def get_orders_by_status(self, status: OrderStatus) -> List[OrderRecord]:
        return [o for o in self._orders.values() if o.status == status]

    def get_market_orders(self, market_id: str) -> Dict[str, List[OrderRecord]]:
        """Returns {"yes": [...], "no": [...]} (or {"up": [...], "down": [...]}) for live orders."""
        slots = self._market_orders.get(market_id, {})
        result: Dict[str, List[OrderRecord]] = {"yes": [], "no": [], "up": [], "down": []}
        for side_key in ("yes", "no", "up", "down"):
            for oid in slots.get(side_key, []):
                record = self._orders.get(oid)
                if record is not None and record.is_live:
                    result[side_key].append(record)
        return result

    def get_all_orders(self) -> List[OrderRecord]:
        """Return all orders (including terminal)."""
        return list(self._orders.values())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_live_order_ids(self, market_id: str, side: str) -> List[str]:
        """Get all live order IDs for a market+side."""
        side_key = side.lower()
        slots = self._market_orders.get(market_id, {})
        ids = slots.get(side_key, [])
        return [oid for oid in ids if oid in self._orders and self._orders[oid].is_live]

    def _get_live_order_id(self, market_id: str, side: str) -> Optional[str]:
        """Backward-compat: get first live order ID for market+side."""
        ids = self._get_live_order_ids(market_id, side)
        return ids[0] if ids else None

    def _register_market_order(self, market_id: str, side: str, order_id: str) -> None:
        side_key = side.lower()
        if market_id not in self._market_orders:
            self._market_orders[market_id] = {}
        slots = self._market_orders[market_id]
        if side_key not in slots:
            slots[side_key] = []
        slots[side_key].append(order_id)

    def _unregister_market_order(self, market_id: str, side: str, order_id: str) -> None:
        side_key = side.lower()
        slots = self._market_orders.get(market_id, {})
        ids = slots.get(side_key, [])
        if order_id in ids:
            ids.remove(order_id)

    def _log_order_event(self, event: str, record: Optional[OrderRecord], **extra) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
        }
        if record is not None:
            entry.update({
                "order_id": record.order_id,
                "market_id": record.market_id,
                "side": record.side,
                "price": str(record.price),
                "size": str(record.size),
                "status": record.status.value,
                "filled_qty": str(record.filled_qty),
                "avg_fill_price": str(record.avg_fill_price),
            })
        entry.update({k: str(v) for k, v in extra.items()})
        logger.info("order_event %s", json.dumps(entry, default=str))
