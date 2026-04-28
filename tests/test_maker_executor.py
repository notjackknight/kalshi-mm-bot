"""
Tests for MakerExecutor — limit order execution for market-making.

Covers:
- Placing single-side maker bids (success, validation failures)
- Placing two-sided spreads
- Updating existing orders (price/size changes)
- Cancelling by market and kill switch cancel_all
- Input validation (price bounds, minimum size, invalid side)
- Fill notification flow: order manager → executor → inventory tracker
- Duplicate order rejection passthrough
- API error handling passthrough
"""

import asyncio
import sys
import os
import pytest
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.execution.executor import (
    MakerExecutor,
    MakerOrderResult,
    SpreadPlacementResult,
)
from src.engine.order_manager import OrderManager, DryRunOrderClient, OrderStatus
from src.engine.inventory import InventoryTracker


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MKT_A = "0xaaa"
MKT_B = "0xbbb"
TOKEN_UP = "tok-up"
TOKEN_DOWN = "tok-down"
PRICE = Decimal("0.45")
SIZE = Decimal("100")

# Default bounds from settings
MIN_PRICE = Decimal("0.05")
MAX_PRICE = Decimal("0.95")
MIN_SIZE = Decimal("1")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    return DryRunOrderClient()


@pytest.fixture
def order_mgr(client):
    return OrderManager(client)


@pytest.fixture
def inventory():
    return InventoryTracker()


@pytest.fixture
def executor(order_mgr, inventory):
    return MakerExecutor(order_mgr, inventory)


# ---------------------------------------------------------------------------
# Place maker bid — success
# ---------------------------------------------------------------------------

class TestPlaceMakerBid:
    @pytest.mark.asyncio
    async def test_place_single_up_bid(self, executor, order_mgr):
        result = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        assert result.success is True
        assert result.order_id != ""
        assert result.market_id == MKT_A
        assert result.side == "Up"
        assert result.price == PRICE
        assert result.size == SIZE
        assert result.reason == "placed"
        assert executor.placement_count == 1

    @pytest.mark.asyncio
    async def test_place_single_down_bid(self, executor):
        result = await executor.place_maker_bid(MKT_A, "Down", TOKEN_DOWN, PRICE, SIZE)
        assert result.success is True
        assert result.side == "Down"

    @pytest.mark.asyncio
    async def test_place_both_sides(self, executor, order_mgr):
        up = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.47"), SIZE)
        down = await executor.place_maker_bid(MKT_A, "Down", TOKEN_DOWN, Decimal("0.48"), SIZE)
        assert up.success is True
        assert down.success is True
        assert order_mgr.live_order_count == 2
        assert executor.placement_count == 2

    @pytest.mark.asyncio
    async def test_place_across_markets(self, executor, order_mgr):
        await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        await executor.place_maker_bid(MKT_B, "Up", "tok-b-up", PRICE, SIZE)
        assert order_mgr.live_order_count == 2


# ---------------------------------------------------------------------------
# Place maker bid — validation failures
# ---------------------------------------------------------------------------

class TestPlaceValidation:
    @pytest.mark.asyncio
    async def test_price_below_minimum(self, executor):
        result = await executor.place_maker_bid(
            MKT_A, "Up", TOKEN_UP, Decimal("0.005"), SIZE
        )
        assert result.success is False
        assert "below minimum" in result.reason

    @pytest.mark.asyncio
    async def test_price_above_maximum(self, executor):
        result = await executor.place_maker_bid(
            MKT_A, "Up", TOKEN_UP, Decimal("0.96"), SIZE
        )
        assert result.success is False
        assert "above maximum" in result.reason

    @pytest.mark.asyncio
    async def test_price_at_minimum_ok(self, executor):
        result = await executor.place_maker_bid(
            MKT_A, "Up", TOKEN_UP, Decimal("0.05"), SIZE
        )
        assert result.success is True

    @pytest.mark.asyncio
    async def test_price_at_maximum_ok(self, executor):
        result = await executor.place_maker_bid(
            MKT_A, "Up", TOKEN_UP, Decimal("0.95"), SIZE
        )
        assert result.success is True

    @pytest.mark.asyncio
    async def test_size_below_minimum(self, executor):
        result = await executor.place_maker_bid(
            MKT_A, "Up", TOKEN_UP, PRICE, Decimal("0")
        )
        assert result.success is False
        assert "below minimum" in result.reason

    @pytest.mark.asyncio
    async def test_size_at_minimum_ok(self, executor):
        result = await executor.place_maker_bid(
            MKT_A, "Up", TOKEN_UP, PRICE, Decimal("1")
        )
        assert result.success is True

    @pytest.mark.asyncio
    async def test_invalid_side(self, executor):
        result = await executor.place_maker_bid(
            MKT_A, "Yes", TOKEN_UP, PRICE, SIZE
        )
        assert result.success is False
        assert "invalid side" in result.reason

    @pytest.mark.asyncio
    async def test_duplicate_side_rejected(self, executor):
        """Up to MM_NUM_LEVELS (3) orders per side allowed; 4th raises Max 3 live orders."""
        await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.45"), SIZE)
        await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.44"), SIZE)
        await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.43"), SIZE)
        result = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.42"), SIZE)
        assert result.success is False
        assert "Max 3 live orders" in result.reason

    @pytest.mark.asyncio
    async def test_custom_bounds(self, order_mgr, inventory):
        """Custom price/size bounds override defaults."""
        exe = MakerExecutor(
            order_mgr, inventory,
            min_price=Decimal("0.10"),
            max_price=Decimal("0.80"),
            min_size=Decimal("50"),
        )
        # Price 0.05 rejected with custom min
        result = await exe.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.05"), Decimal("100"))
        assert result.success is False
        # Size 20 rejected with custom min
        result = await exe.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.50"), Decimal("20"))
        assert result.success is False
        # Valid with custom bounds
        result = await exe.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.50"), Decimal("100"))
        assert result.success is True


# ---------------------------------------------------------------------------
# Place spread (both sides)
# ---------------------------------------------------------------------------

class TestPlaceSpread:
    @pytest.mark.asyncio
    async def test_place_spread_both_success(self, executor, order_mgr):
        result = await executor.place_spread(
            market_id=MKT_A,
            up_token=TOKEN_UP,
            down_token=TOKEN_DOWN,
            up_price=Decimal("0.47"),
            up_size=SIZE,
            down_price=Decimal("0.48"),
            down_size=SIZE,
        )
        assert result.both_success is True
        assert result.any_success is True
        assert result.up_result.side == "yes"
        assert result.down_result.side == "no"
        assert order_mgr.live_order_count == 2

    @pytest.mark.asyncio
    async def test_place_spread_one_side_fails_validation(self, executor):
        result = await executor.place_spread(
            market_id=MKT_A,
            up_token=TOKEN_UP,
            down_token=TOKEN_DOWN,
            up_price=Decimal("0.47"),
            up_size=SIZE,
            down_price=Decimal("0.005"),  # below min
            down_size=SIZE,
        )
        assert result.both_success is False
        assert result.any_success is True
        assert result.up_result.success is True
        assert result.down_result.success is False

    @pytest.mark.asyncio
    async def test_place_spread_both_fail_validation(self, executor):
        result = await executor.place_spread(
            market_id=MKT_A,
            up_token=TOKEN_UP,
            down_token=TOKEN_DOWN,
            up_price=Decimal("0.005"),  # below min
            up_size=SIZE,
            down_price=Decimal("0.96"),  # above max
            down_size=SIZE,
        )
        assert result.both_success is False
        assert result.any_success is False

    @pytest.mark.asyncio
    async def test_place_spread_different_sizes(self, executor, order_mgr):
        result = await executor.place_spread(
            market_id=MKT_A,
            up_token=TOKEN_UP,
            down_token=TOKEN_DOWN,
            up_price=Decimal("0.47"),
            up_size=Decimal("150"),
            down_price=Decimal("0.48"),
            down_size=Decimal("80"),
        )
        assert result.both_success is True
        orders = order_mgr.get_market_orders(MKT_A)
        assert orders["yes"][0].size == Decimal("150")
        assert orders["no"][0].size == Decimal("80")


# ---------------------------------------------------------------------------
# Update bid
# ---------------------------------------------------------------------------

class TestUpdateBid:
    @pytest.mark.asyncio
    async def test_update_success(self, executor, order_mgr):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        old_id = place.order_id

        result = await executor.update_bid(old_id, Decimal("0.50"), Decimal("200"))
        assert result.success is True
        assert result.order_id != old_id
        assert result.price == Decimal("0.50")
        assert result.size == Decimal("200")
        assert result.reason == "updated"

        # Old order cancelled, new one open
        assert order_mgr.get_order(old_id).status == OrderStatus.CANCELLED
        assert order_mgr.live_order_count == 1

    @pytest.mark.asyncio
    async def test_update_unknown_order(self, executor):
        result = await executor.update_bid("nonexistent", PRICE, SIZE)
        assert result.success is False
        assert "unknown order_id" in result.reason

    @pytest.mark.asyncio
    async def test_update_validates_new_price(self, executor):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        result = await executor.update_bid(place.order_id, Decimal("0.96"), SIZE)
        assert result.success is False
        assert "above maximum" in result.reason
        # Original order should still be live
        assert executor._om.get_order(place.order_id).status == OrderStatus.OPEN

    @pytest.mark.asyncio
    async def test_update_validates_new_size(self, executor):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        result = await executor.update_bid(place.order_id, PRICE, Decimal("0"))
        assert result.success is False
        assert "below minimum" in result.reason

    @pytest.mark.asyncio
    async def test_update_terminal_order_fails(self, executor, order_mgr):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        await order_mgr.cancel_order(place.order_id)
        result = await executor.update_bid(place.order_id, Decimal("0.50"), SIZE)
        assert result.success is False
        assert "update_failed" in result.reason


# ---------------------------------------------------------------------------
# Cancel
# ---------------------------------------------------------------------------

class TestCancel:
    @pytest.mark.asyncio
    async def test_cancel_market_orders(self, executor, order_mgr):
        await executor.place_spread(
            MKT_A, TOKEN_UP, TOKEN_DOWN,
            up_price=Decimal("0.47"), up_size=SIZE,
            down_price=Decimal("0.48"), down_size=SIZE,
        )
        cancelled = await executor.cancel_market_orders(MKT_A)
        assert cancelled == 2
        assert order_mgr.live_order_count == 0

    @pytest.mark.asyncio
    async def test_cancel_market_leaves_other(self, executor, order_mgr):
        await executor.place_spread(
            MKT_A, TOKEN_UP, TOKEN_DOWN,
            up_price=Decimal("0.47"), up_size=SIZE,
            down_price=Decimal("0.48"), down_size=SIZE,
        )
        await executor.place_maker_bid(MKT_B, "Up", "tok-b", PRICE, SIZE)
        cancelled = await executor.cancel_market_orders(MKT_A)
        assert cancelled == 2
        assert order_mgr.live_order_count == 1

    @pytest.mark.asyncio
    async def test_cancel_empty_market(self, executor):
        cancelled = await executor.cancel_market_orders(MKT_A)
        assert cancelled == 0

    @pytest.mark.asyncio
    async def test_cancel_all_kill_switch(self, executor, order_mgr):
        await executor.place_spread(
            MKT_A, TOKEN_UP, TOKEN_DOWN,
            up_price=Decimal("0.47"), up_size=SIZE,
            down_price=Decimal("0.48"), down_size=SIZE,
        )
        await executor.place_maker_bid(MKT_B, "Up", "tok-b", PRICE, SIZE)
        cancelled = await executor.cancel_all()
        assert cancelled == 3
        assert order_mgr.live_order_count == 0

    @pytest.mark.asyncio
    async def test_cancel_all_empty(self, executor):
        cancelled = await executor.cancel_all()
        assert cancelled == 0


# ---------------------------------------------------------------------------
# Fill notification flow
# ---------------------------------------------------------------------------

class TestFillNotification:
    @pytest.mark.asyncio
    async def test_fill_updates_inventory(self, executor, inventory):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        executor.notify_fill(place.order_id, Decimal("50"), Decimal("0.45"))

        pos = inventory.get_position(MKT_A)
        assert pos is not None
        assert pos.up_tokens == Decimal("50")
        assert pos.up_cost_basis == Decimal("22.50")

    @pytest.mark.asyncio
    async def test_fill_updates_order_manager(self, executor, order_mgr):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        executor.notify_fill(place.order_id, SIZE, PRICE)

        record = order_mgr.get_order(place.order_id)
        assert record.status == OrderStatus.FILLED
        assert record.filled_qty == SIZE

    @pytest.mark.asyncio
    async def test_partial_fill_then_full(self, executor, inventory, order_mgr):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)

        executor.notify_fill(place.order_id, Decimal("30"), Decimal("0.44"))
        record = order_mgr.get_order(place.order_id)
        assert record.status == OrderStatus.PARTIALLY_FILLED

        executor.notify_fill(place.order_id, Decimal("70"), Decimal("0.46"))
        record = order_mgr.get_order(place.order_id)
        assert record.status == OrderStatus.FILLED

        pos = inventory.get_position(MKT_A)
        assert pos.up_tokens == Decimal("100")
        expected_cost = Decimal("30") * Decimal("0.44") + Decimal("70") * Decimal("0.46")
        assert pos.up_cost_basis == expected_cost

    @pytest.mark.asyncio
    async def test_fill_both_sides(self, executor, inventory):
        await executor.place_spread(
            MKT_A, TOKEN_UP, TOKEN_DOWN,
            up_price=Decimal("0.47"), up_size=SIZE,
            down_price=Decimal("0.48"), down_size=SIZE,
        )
        orders = executor._om.get_market_orders(MKT_A)
        executor.notify_fill(orders["yes"][0].order_id, SIZE, Decimal("0.47"))
        executor.notify_fill(orders["no"][0].order_id, SIZE, Decimal("0.48"))

        pos = inventory.get_position(MKT_A)
        assert pos.up_tokens == SIZE
        assert pos.down_tokens == SIZE
        assert pos.matched_tokens == SIZE
        assert pos.total_cost == Decimal("95")

    @pytest.mark.asyncio
    async def test_fill_unknown_order(self, executor, inventory):
        """Fill for unknown order is a no-op (logged warning)."""
        executor.notify_fill("nonexistent", Decimal("10"), PRICE)
        assert inventory.active_market_count == 0

    @pytest.mark.asyncio
    async def test_fill_across_markets(self, executor, inventory):
        up_a = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.47"), SIZE)
        up_b = await executor.place_maker_bid(MKT_B, "Up", "tok-b-up", Decimal("0.50"), SIZE)

        executor.notify_fill(up_a.order_id, SIZE, Decimal("0.47"))
        executor.notify_fill(up_b.order_id, SIZE, Decimal("0.50"))

        pos_a = inventory.get_position(MKT_A)
        pos_b = inventory.get_position(MKT_B)
        assert pos_a.up_tokens == SIZE
        assert pos_b.up_tokens == SIZE
        assert pos_a.up_cost_basis == Decimal("47")
        assert pos_b.up_cost_basis == Decimal("50")


# ---------------------------------------------------------------------------
# End-to-end: place → fill → check inventory
# ---------------------------------------------------------------------------

class TestEndToEnd:
    @pytest.mark.asyncio
    async def test_spread_fill_and_resolve(self, executor, inventory):
        """Full lifecycle: place spread → fill both sides → verify P&L."""
        result = await executor.place_spread(
            MKT_A, TOKEN_UP, TOKEN_DOWN,
            up_price=Decimal("0.47"), up_size=SIZE,
            down_price=Decimal("0.48"), down_size=SIZE,
        )
        assert result.both_success

        # Fill both sides
        executor.notify_fill(result.up_result.order_id, SIZE, Decimal("0.47"))
        executor.notify_fill(result.down_result.order_id, SIZE, Decimal("0.48"))

        pos = inventory.get_position(MKT_A)
        assert pos.matched_tokens == SIZE
        # With KALSHI_FEE_MULTIPLIER=1.0, maker fees are substantial:
        # fee = 1.0 * 0.25 * price * (1-price) * qty per side
        # Up fee = 0.25 * 0.47 * 0.53 * 100 = 6.2275
        # Down fee = 0.25 * 0.48 * 0.52 * 100 = 6.24
        # Total fees = 12.4675, guaranteed profit = 100 - 47 - 48 - 12.4675 = -7.4675
        assert pos.guaranteed_profit < Decimal("0")
        assert pos.guaranteed_profit > Decimal("-15")

        # Resolve
        resolution = inventory.record_resolution(MKT_A, "yes")
        # Payout: 100 * $1 = $100, cost: $95
        # Fees are not subtracted (Kalshi deducts at fill time)
        assert resolution.realized_pnl == Decimal("5")

    @pytest.mark.asyncio
    async def test_partial_spread_one_side_only(self, executor, inventory):
        """Only Up side fills — directional exposure."""
        result = await executor.place_spread(
            MKT_A, TOKEN_UP, TOKEN_DOWN,
            up_price=Decimal("0.47"), up_size=SIZE,
            down_price=Decimal("0.48"), down_size=SIZE,
        )
        # Only fill Up side
        executor.notify_fill(result.up_result.order_id, SIZE, Decimal("0.47"))

        pos = inventory.get_position(MKT_A)
        assert pos.up_tokens == SIZE
        assert pos.down_tokens == Decimal("0")
        assert pos.unmatched_up == SIZE
        assert pos.matched_tokens == Decimal("0")

        # If Up wins: payout $100, cost $47, fees ~$6.23
        # best_case = 100 - 47 - 6.2275 ≈ 46.77
        assert pos.best_case_profit > Decimal("40")
        # If Down wins: payout $0, cost $47
        assert pos.worst_case_profit < Decimal("0")


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_place_then_cancel_then_place_again(self, executor, order_mgr):
        r1 = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        await executor.cancel_market_orders(MKT_A)
        r2 = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, Decimal("0.50"), SIZE)
        assert r2.success is True
        assert r2.order_id != r1.order_id

    @pytest.mark.asyncio
    async def test_update_after_partial_fill(self, executor, order_mgr):
        place = await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        executor.notify_fill(place.order_id, Decimal("30"), PRICE)

        result = await executor.update_bid(place.order_id, Decimal("0.50"), Decimal("70"))
        assert result.success is True
        # Old order cancelled (partial fill preserved in order record)
        old = order_mgr.get_order(place.order_id)
        assert old.status == OrderStatus.CANCELLED
        assert old.filled_qty == Decimal("30")

    @pytest.mark.asyncio
    async def test_placement_count_tracks_successes_only(self, executor):
        await executor.place_maker_bid(MKT_A, "Up", TOKEN_UP, PRICE, SIZE)
        await executor.place_maker_bid(MKT_A, "Down", TOKEN_DOWN, PRICE, Decimal("0"))  # fails
        assert executor.placement_count == 1

    @pytest.mark.asyncio
    async def test_spread_with_undersized_down(self, executor, order_mgr):
        """Spread where one side is undersized — Up succeeds, Down fails."""
        result = await executor.place_spread(
            MKT_A, TOKEN_UP, TOKEN_DOWN,
            up_price=Decimal("0.47"), up_size=SIZE,
            down_price=Decimal("0.48"), down_size=Decimal("0"),  # below min 1
        )
        assert result.up_result.success is True
        assert result.down_result.success is False
        assert order_mgr.live_order_count == 1
