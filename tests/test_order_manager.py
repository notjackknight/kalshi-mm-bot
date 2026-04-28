"""
Tests for OrderManager — limit order lifecycle management.

Covers:
- Order placement (success, failure, duplicate rejection)
- Order cancellation (single, per-market, cancel-all kill switch)
- Order updates (cancel + replace)
- State transitions (valid and invalid)
- Fill recording (partial and full)
- Sync with CLOB API
- Market order tracking (up/down slots)
- Query methods
- Error handling (API exceptions, unknown order IDs)
- Concurrent orders across multiple markets
"""

import asyncio
import sys
import os
import pytest
from decimal import Decimal
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.engine.order_manager import (
    OrderManager,
    OrderRecord,
    OrderStatus,
    DryRunOrderClient,
    TERMINAL_STATUSES,
    LIVE_STATUSES,
    _VALID_TRANSITIONS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """Fresh DryRunOrderClient for each test."""
    c = DryRunOrderClient()
    return c


@pytest.fixture
def mgr(client):
    """Fresh OrderManager with a DryRunOrderClient."""
    return OrderManager(client)


# Standard test values
MKT_A = "0xaaa"
MKT_B = "0xbbb"
TOKEN_UP_A = "token-up-a"
TOKEN_DOWN_A = "token-down-a"
TOKEN_UP_B = "token-up-b"
TOKEN_DOWN_B = "token-down-b"
PRICE = Decimal("0.45")
SIZE = Decimal("100")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def place_up(mgr, market_id=MKT_A, price=PRICE, size=SIZE):
    return await mgr.place_order(market_id, "Up", TOKEN_UP_A, price, size)


async def place_down(mgr, market_id=MKT_A, price=PRICE, size=SIZE):
    return await mgr.place_order(market_id, "Down", TOKEN_DOWN_A, price, size)


async def place_pair(mgr, market_id=MKT_A, up_price=PRICE, down_price=PRICE, size=SIZE):
    up = await place_up(mgr, market_id, up_price, size)
    down = await place_down(mgr, market_id, down_price, size)
    return up, down


# ---------------------------------------------------------------------------
# OrderRecord unit tests
# ---------------------------------------------------------------------------

class TestOrderRecord:
    def test_initial_state(self):
        rec = OrderRecord(
            order_id="test-1", market_id=MKT_A, side="Up",
            token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
        )
        assert rec.status == OrderStatus.PENDING
        assert rec.filled_qty == Decimal("0")
        assert rec.avg_fill_price == Decimal("0")
        assert rec.remaining_qty == SIZE
        assert not rec.is_terminal
        assert rec.is_live

    def test_valid_transition_pending_to_open(self):
        rec = OrderRecord(
            order_id="t", market_id=MKT_A, side="Up",
            token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
        )
        assert rec.transition_to(OrderStatus.OPEN) is True
        assert rec.status == OrderStatus.OPEN

    def test_valid_transition_open_to_filled(self):
        rec = OrderRecord(
            order_id="t", market_id=MKT_A, side="Up",
            token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
            status=OrderStatus.OPEN,
        )
        assert rec.transition_to(OrderStatus.FILLED) is True
        assert rec.status == OrderStatus.FILLED
        assert rec.is_terminal

    def test_invalid_transition_filled_to_open(self):
        rec = OrderRecord(
            order_id="t", market_id=MKT_A, side="Up",
            token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
            status=OrderStatus.FILLED,
        )
        assert rec.transition_to(OrderStatus.OPEN) is False
        assert rec.status == OrderStatus.FILLED

    def test_invalid_transition_cancelled_to_anything(self):
        rec = OrderRecord(
            order_id="t", market_id=MKT_A, side="Up",
            token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
            status=OrderStatus.CANCELLED,
        )
        for status in OrderStatus:
            if status != OrderStatus.CANCELLED:
                assert rec.transition_to(status) is False

    def test_apply_fill_updates_avg_price(self):
        rec = OrderRecord(
            order_id="t", market_id=MKT_A, side="Up",
            token_id=TOKEN_UP_A, price=PRICE, size=Decimal("100"),
            status=OrderStatus.OPEN,
        )
        rec.apply_fill(Decimal("40"), Decimal("0.50"))
        assert rec.filled_qty == Decimal("40")
        assert rec.avg_fill_price == Decimal("0.50")
        assert rec.remaining_qty == Decimal("60")

        # Second fill at different price -> weighted average
        rec.apply_fill(Decimal("60"), Decimal("0.40"))
        assert rec.filled_qty == Decimal("100")
        expected_avg = (Decimal("0.50") * 40 + Decimal("0.40") * 60) / 100
        assert rec.avg_fill_price == expected_avg
        assert rec.remaining_qty == Decimal("0")

    def test_apply_fill_zero_qty_noop(self):
        rec = OrderRecord(
            order_id="t", market_id=MKT_A, side="Up",
            token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
        )
        rec.apply_fill(Decimal("0"), Decimal("0.50"))
        assert rec.filled_qty == Decimal("0")

    def test_all_terminal_statuses(self):
        for status in TERMINAL_STATUSES:
            rec = OrderRecord(
                order_id="t", market_id=MKT_A, side="Up",
                token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
                status=status,
            )
            assert rec.is_terminal
            assert not rec.is_live

    def test_all_live_statuses(self):
        for status in LIVE_STATUSES:
            rec = OrderRecord(
                order_id="t", market_id=MKT_A, side="Up",
                token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
                status=status,
            )
            assert rec.is_live
            assert not rec.is_terminal


# ---------------------------------------------------------------------------
# State machine transition coverage
# ---------------------------------------------------------------------------

class TestStateTransitions:
    def test_all_valid_transitions(self):
        """Every declared valid transition should succeed."""
        for from_status, valid_targets in _VALID_TRANSITIONS.items():
            for to_status in valid_targets:
                rec = OrderRecord(
                    order_id="t", market_id=MKT_A, side="Up",
                    token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
                    status=from_status,
                )
                assert rec.transition_to(to_status) is True, \
                    f"{from_status} -> {to_status} should be valid"

    def test_all_invalid_transitions(self):
        """Every undeclared transition should fail."""
        for from_status, valid_targets in _VALID_TRANSITIONS.items():
            invalid_targets = set(OrderStatus) - valid_targets - {from_status}
            for to_status in invalid_targets:
                rec = OrderRecord(
                    order_id="t", market_id=MKT_A, side="Up",
                    token_id=TOKEN_UP_A, price=PRICE, size=SIZE,
                    status=from_status,
                )
                assert rec.transition_to(to_status) is False, \
                    f"{from_status} -> {to_status} should be invalid"


# ---------------------------------------------------------------------------
# DryRunOrderClient tests
# ---------------------------------------------------------------------------

class TestDryRunOrderClient:
    @pytest.mark.asyncio
    async def test_place_limit_order(self, client):
        resp = await client.place_limit_order(TOKEN_UP_A, "BUY", PRICE, SIZE)
        assert "orderID" in resp
        assert resp["status"] == "LIVE"
        assert resp["filledSize"] == "0"
        assert resp["remainingSize"] == str(SIZE)

    @pytest.mark.asyncio
    async def test_cancel_order(self, client):
        resp = await client.place_limit_order(TOKEN_UP_A, "BUY", PRICE, SIZE)
        oid = resp["orderID"]
        cancel_resp = await client.cancel_order(oid)
        assert cancel_resp["status"] == "CANCELLED"

    @pytest.mark.asyncio
    async def test_cancel_unknown_order(self, client):
        resp = await client.cancel_order("nonexistent")
        assert resp["status"] == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_get_order(self, client):
        resp = await client.place_limit_order(TOKEN_UP_A, "BUY", PRICE, SIZE)
        oid = resp["orderID"]
        get_resp = await client.get_order(oid)
        assert get_resp["orderID"] == oid
        assert get_resp["status"] == "LIVE"

    @pytest.mark.asyncio
    async def test_get_unknown_order(self, client):
        resp = await client.get_order("nonexistent")
        assert resp["status"] == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_simulate_fill_partial(self, client):
        resp = await client.place_limit_order(TOKEN_UP_A, "BUY", PRICE, SIZE)
        oid = resp["orderID"]
        ok = client.simulate_fill(oid, Decimal("30"), PRICE)
        assert ok is True
        get_resp = await client.get_order(oid)
        assert Decimal(get_resp["filledSize"]) == Decimal("30")
        assert get_resp["status"] == "LIVE"

    @pytest.mark.asyncio
    async def test_simulate_fill_full(self, client):
        resp = await client.place_limit_order(TOKEN_UP_A, "BUY", PRICE, SIZE)
        oid = resp["orderID"]
        ok = client.simulate_fill(oid, SIZE, PRICE)
        assert ok is True
        get_resp = await client.get_order(oid)
        assert Decimal(get_resp["filledSize"]) == SIZE
        assert get_resp["status"] == "MATCHED"

    @pytest.mark.asyncio
    async def test_simulate_fill_unknown(self, client):
        ok = client.simulate_fill("nonexistent", Decimal("10"), PRICE)
        assert ok is False

    @pytest.mark.asyncio
    async def test_unique_order_ids(self, client):
        ids = set()
        for _ in range(10):
            resp = await client.place_limit_order(TOKEN_UP_A, "BUY", PRICE, SIZE)
            ids.add(resp["orderID"])
        assert len(ids) == 10


# ---------------------------------------------------------------------------
# OrderManager — placement tests
# ---------------------------------------------------------------------------

class TestPlacement:
    @pytest.mark.asyncio
    async def test_place_single_order(self, mgr):
        rec = await place_up(mgr)
        assert rec.status == OrderStatus.OPEN
        assert rec.order_id != ""
        assert rec.market_id == MKT_A
        assert rec.side == "Up"
        assert rec.price == PRICE
        assert rec.size == SIZE
        assert mgr.order_count == 1
        assert mgr.live_order_count == 1

    @pytest.mark.asyncio
    async def test_place_both_sides(self, mgr):
        up, down = await place_pair(mgr)
        assert up.status == OrderStatus.OPEN
        assert down.status == OrderStatus.OPEN
        assert up.side == "Up"
        assert down.side == "Down"
        assert mgr.order_count == 2
        assert mgr.live_order_count == 2

    @pytest.mark.asyncio
    async def test_place_invalid_side(self, mgr):
        with pytest.raises(ValueError, match="side must be"):
            await mgr.place_order(MKT_A, "Yes", TOKEN_UP_A, PRICE, SIZE)

    @pytest.mark.asyncio
    async def test_place_duplicate_side_rejected(self, mgr):
        await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, Decimal("0.41"), SIZE)
        await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, Decimal("0.42"), SIZE)
        await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, Decimal("0.43"), SIZE)
        with pytest.raises(ValueError, match="Max 3 live orders"):
            await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, Decimal("0.44"), SIZE)

    @pytest.mark.asyncio
    async def test_place_after_cancel_same_side(self, mgr):
        rec = await place_up(mgr)
        await mgr.cancel_order(rec.order_id)
        # Should now be able to place again
        rec2 = await place_up(mgr)
        assert rec2.status == OrderStatus.OPEN
        assert rec2.order_id != rec.order_id

    @pytest.mark.asyncio
    async def test_place_across_multiple_markets(self, mgr):
        up_a = await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, PRICE, SIZE)
        up_b = await mgr.place_order(MKT_B, "Up", TOKEN_UP_B, PRICE, SIZE)
        assert up_a.market_id == MKT_A
        assert up_b.market_id == MKT_B
        assert mgr.order_count == 2

    @pytest.mark.asyncio
    async def test_place_api_error_fails_gracefully(self):
        """If the CLOB client raises, order goes to FAILED with no orphan state."""
        client = AsyncMock()
        client.place_limit_order.side_effect = ConnectionError("timeout")
        mgr = OrderManager(client)

        rec = await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, PRICE, SIZE)
        assert rec.status == OrderStatus.FAILED
        assert rec.order_id == ""
        # No order tracked in manager
        assert mgr.order_count == 0
        assert mgr.live_order_count == 0

    @pytest.mark.asyncio
    async def test_place_rejected_by_api(self):
        """If the CLOB returns REJECTED, order goes to FAILED."""
        client = AsyncMock()
        client.place_limit_order.return_value = {
            "orderID": "rej-1",
            "status": "REJECTED",
        }
        mgr = OrderManager(client)

        rec = await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, PRICE, SIZE)
        assert rec.status == OrderStatus.FAILED
        # Rejected orders are not tracked
        assert mgr.order_count == 0


# ---------------------------------------------------------------------------
# OrderManager — cancellation tests
# ---------------------------------------------------------------------------

class TestCancellation:
    @pytest.mark.asyncio
    async def test_cancel_open_order(self, mgr):
        rec = await place_up(mgr)
        result = await mgr.cancel_order(rec.order_id)
        assert result is True
        assert mgr.get_order(rec.order_id).status == OrderStatus.CANCELLED
        assert mgr.live_order_count == 0

    @pytest.mark.asyncio
    async def test_cancel_unknown_order(self, mgr):
        result = await mgr.cancel_order("nonexistent")
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_already_terminal(self, mgr):
        rec = await place_up(mgr)
        await mgr.cancel_order(rec.order_id)
        # Second cancel should be a no-op
        result = await mgr.cancel_order(rec.order_id)
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_all_for_market(self, mgr):
        await place_pair(mgr)
        cancelled = await mgr.cancel_all_for_market(MKT_A)
        assert cancelled == 2
        assert mgr.live_order_count == 0

    @pytest.mark.asyncio
    async def test_cancel_all_for_market_partial(self, mgr):
        """Only cancels live orders; already-terminal are skipped."""
        up, down = await place_pair(mgr)
        await mgr.cancel_order(up.order_id)
        cancelled = await mgr.cancel_all_for_market(MKT_A)
        assert cancelled == 1

    @pytest.mark.asyncio
    async def test_cancel_all_for_nonexistent_market(self, mgr):
        cancelled = await mgr.cancel_all_for_market("0xnope")
        assert cancelled == 0

    @pytest.mark.asyncio
    async def test_cancel_all_kill_switch(self, mgr):
        await place_pair(mgr, MKT_A)
        await mgr.place_order(MKT_B, "Up", TOKEN_UP_B, PRICE, SIZE)
        assert mgr.live_order_count == 3
        cancelled = await mgr.cancel_all()
        assert cancelled == 3
        assert mgr.live_order_count == 0

    @pytest.mark.asyncio
    async def test_cancel_all_empty(self, mgr):
        cancelled = await mgr.cancel_all()
        assert cancelled == 0

    @pytest.mark.asyncio
    async def test_cancel_api_error(self):
        """If cancel API fails, order stays live."""
        client = DryRunOrderClient()
        mgr = OrderManager(client)
        rec = await place_up(mgr)

        # Now make cancel fail
        with patch.object(client, "cancel_order", side_effect=ConnectionError("down")):
            result = await mgr.cancel_order(rec.order_id)
        assert result is False
        assert mgr.get_order(rec.order_id).status == OrderStatus.OPEN


# ---------------------------------------------------------------------------
# OrderManager — update (cancel + replace) tests
# ---------------------------------------------------------------------------

class TestUpdate:
    @pytest.mark.asyncio
    async def test_update_order_success(self, mgr):
        rec = await place_up(mgr)
        old_id = rec.order_id
        new_price = Decimal("0.50")
        new_size = Decimal("200")

        new_rec = await mgr.update_order(old_id, new_price, new_size)
        assert new_rec is not None
        assert new_rec.status == OrderStatus.OPEN
        assert new_rec.price == new_price
        assert new_rec.size == new_size
        assert new_rec.order_id != old_id
        # Old order is cancelled
        assert mgr.get_order(old_id).status == OrderStatus.CANCELLED
        # Only one live order on the Up side
        assert mgr.live_order_count == 1

    @pytest.mark.asyncio
    async def test_update_unknown_order(self, mgr):
        result = await mgr.update_order("nonexistent", PRICE, SIZE)
        assert result is None

    @pytest.mark.asyncio
    async def test_update_terminal_order(self, mgr):
        rec = await place_up(mgr)
        await mgr.cancel_order(rec.order_id)
        result = await mgr.update_order(rec.order_id, PRICE, SIZE)
        assert result is None

    @pytest.mark.asyncio
    async def test_update_preserves_market_and_side(self, mgr):
        rec = await place_up(mgr)
        new_rec = await mgr.update_order(rec.order_id, Decimal("0.55"), SIZE)
        assert new_rec.market_id == MKT_A
        assert new_rec.side == "Up"
        assert new_rec.token_id == TOKEN_UP_A


# ---------------------------------------------------------------------------
# OrderManager — fill recording tests
# ---------------------------------------------------------------------------

class TestFillRecording:
    @pytest.mark.asyncio
    async def test_record_partial_fill(self, mgr):
        rec = await place_up(mgr)
        updated = mgr.record_fill(rec.order_id, Decimal("30"), PRICE)
        assert updated.status == OrderStatus.PARTIALLY_FILLED
        assert updated.filled_qty == Decimal("30")
        assert mgr.live_order_count == 1  # still live

    @pytest.mark.asyncio
    async def test_record_full_fill(self, mgr):
        rec = await place_up(mgr)
        updated = mgr.record_fill(rec.order_id, SIZE, PRICE)
        assert updated.status == OrderStatus.FILLED
        assert updated.filled_qty == SIZE
        assert updated.is_terminal
        # Slot should be freed
        market_orders = mgr.get_market_orders(MKT_A)
        assert market_orders["up"] == []

    @pytest.mark.asyncio
    async def test_record_fill_multiple_partials(self, mgr):
        rec = await place_up(mgr, size=Decimal("100"))
        mgr.record_fill(rec.order_id, Decimal("20"), Decimal("0.40"))
        mgr.record_fill(rec.order_id, Decimal("30"), Decimal("0.50"))
        updated = mgr.record_fill(rec.order_id, Decimal("50"), Decimal("0.45"))
        assert updated.status == OrderStatus.FILLED
        assert updated.filled_qty == Decimal("100")
        # Weighted average: (20*0.40 + 30*0.50 + 50*0.45) / 100
        expected_avg = (Decimal("8") + Decimal("15") + Decimal("22.5")) / Decimal("100")
        assert updated.avg_fill_price == expected_avg

    @pytest.mark.asyncio
    async def test_record_fill_unknown_order(self, mgr):
        result = mgr.record_fill("nonexistent", Decimal("10"), PRICE)
        assert result is None

    @pytest.mark.asyncio
    async def test_fill_frees_market_slot_for_new_order(self, mgr):
        rec = await place_up(mgr)
        mgr.record_fill(rec.order_id, SIZE, PRICE)
        # Slot freed — can place again
        rec2 = await place_up(mgr)
        assert rec2.status == OrderStatus.OPEN


# ---------------------------------------------------------------------------
# OrderManager — sync tests
# ---------------------------------------------------------------------------

class TestSync:
    @pytest.mark.asyncio
    async def test_sync_detects_fill(self, mgr, client):
        rec = await place_up(mgr)
        # Simulate fill in the dry-run client
        client.simulate_fill(rec.order_id, SIZE, PRICE)
        # Sync should detect it
        updated = await mgr.sync_order_status(rec.order_id)
        assert updated.status == OrderStatus.FILLED
        assert updated.filled_qty == SIZE

    @pytest.mark.asyncio
    async def test_sync_detects_partial_fill(self, mgr, client):
        rec = await place_up(mgr)
        client.simulate_fill(rec.order_id, Decimal("50"), PRICE)
        updated = await mgr.sync_order_status(rec.order_id)
        assert updated.status == OrderStatus.PARTIALLY_FILLED
        assert updated.filled_qty == Decimal("50")

    @pytest.mark.asyncio
    async def test_sync_detects_cancel(self, mgr, client):
        rec = await place_up(mgr)
        await client.cancel_order(rec.order_id)  # cancel directly on client
        updated = await mgr.sync_order_status(rec.order_id)
        assert updated.status == OrderStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_sync_unknown_order(self, mgr):
        result = await mgr.sync_order_status("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_sync_terminal_noop(self, mgr):
        rec = await place_up(mgr)
        await mgr.cancel_order(rec.order_id)
        updated = await mgr.sync_order_status(rec.order_id)
        assert updated.status == OrderStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_sync_all_open_orders(self, mgr, client):
        up, down = await place_pair(mgr)
        client.simulate_fill(up.order_id, SIZE, PRICE)
        synced = await mgr.sync_all_open_orders()
        assert synced == 2
        assert mgr.get_order(up.order_id).status == OrderStatus.FILLED
        assert mgr.get_order(down.order_id).status == OrderStatus.OPEN

    @pytest.mark.asyncio
    async def test_sync_api_error_preserves_state(self):
        """If sync API fails, local state is preserved."""
        client = DryRunOrderClient()
        mgr = OrderManager(client)
        rec = await place_up(mgr)

        with patch.object(client, "get_order", side_effect=ConnectionError("down")):
            updated = await mgr.sync_order_status(rec.order_id)
        assert updated.status == OrderStatus.OPEN  # unchanged


# ---------------------------------------------------------------------------
# OrderManager — query method tests
# ---------------------------------------------------------------------------

class TestQueries:
    @pytest.mark.asyncio
    async def test_get_order(self, mgr):
        rec = await place_up(mgr)
        found = mgr.get_order(rec.order_id)
        assert found is rec

    @pytest.mark.asyncio
    async def test_get_order_nonexistent(self, mgr):
        assert mgr.get_order("nope") is None

    @pytest.mark.asyncio
    async def test_get_open_orders_all(self, mgr):
        await place_pair(mgr, MKT_A)
        await mgr.place_order(MKT_B, "Up", TOKEN_UP_B, PRICE, SIZE)
        orders = mgr.get_open_orders()
        assert len(orders) == 3

    @pytest.mark.asyncio
    async def test_get_open_orders_filtered(self, mgr):
        await place_pair(mgr, MKT_A)
        await mgr.place_order(MKT_B, "Up", TOKEN_UP_B, PRICE, SIZE)
        orders = mgr.get_open_orders(MKT_A)
        assert len(orders) == 2
        assert all(o.market_id == MKT_A for o in orders)

    @pytest.mark.asyncio
    async def test_get_open_orders_excludes_terminal(self, mgr):
        up, _ = await place_pair(mgr)
        await mgr.cancel_order(up.order_id)
        orders = mgr.get_open_orders()
        assert len(orders) == 1

    @pytest.mark.asyncio
    async def test_get_orders_by_status(self, mgr):
        up, down = await place_pair(mgr)
        await mgr.cancel_order(up.order_id)
        cancelled = mgr.get_orders_by_status(OrderStatus.CANCELLED)
        assert len(cancelled) == 1
        assert cancelled[0].order_id == up.order_id

        open_orders = mgr.get_orders_by_status(OrderStatus.OPEN)
        assert len(open_orders) == 1
        assert open_orders[0].order_id == down.order_id

    @pytest.mark.asyncio
    async def test_get_market_orders(self, mgr):
        up, down = await place_pair(mgr)
        result = mgr.get_market_orders(MKT_A)
        assert result["up"][0].order_id == up.order_id
        assert result["down"][0].order_id == down.order_id

    @pytest.mark.asyncio
    async def test_get_market_orders_partial(self, mgr):
        await place_up(mgr)
        result = mgr.get_market_orders(MKT_A)
        assert len(result["up"]) == 1
        assert result["down"] == []

    @pytest.mark.asyncio
    async def test_get_market_orders_nonexistent(self, mgr):
        result = mgr.get_market_orders("nope")
        assert result["up"] == []
        assert result["down"] == []

    @pytest.mark.asyncio
    async def test_get_market_orders_excludes_terminal(self, mgr):
        up, _ = await place_pair(mgr)
        await mgr.cancel_order(up.order_id)
        result = mgr.get_market_orders(MKT_A)
        assert result["up"] == []
        assert len(result["down"]) == 1

    @pytest.mark.asyncio
    async def test_get_all_orders_includes_terminal(self, mgr):
        up, _ = await place_pair(mgr)
        await mgr.cancel_order(up.order_id)
        all_orders = mgr.get_all_orders()
        assert len(all_orders) == 2

    @pytest.mark.asyncio
    async def test_order_count_properties(self, mgr):
        assert mgr.order_count == 0
        assert mgr.live_order_count == 0
        up, down = await place_pair(mgr)
        assert mgr.order_count == 2
        assert mgr.live_order_count == 2
        await mgr.cancel_order(up.order_id)
        assert mgr.order_count == 2  # still tracked
        assert mgr.live_order_count == 1


# ---------------------------------------------------------------------------
# Concurrent multi-market scenarios
# ---------------------------------------------------------------------------

class TestMultiMarket:
    @pytest.mark.asyncio
    async def test_orders_across_three_markets(self, mgr):
        mkt_c = "0xccc"
        await place_pair(mgr, MKT_A)
        await place_pair(mgr, MKT_B, up_price=Decimal("0.30"), down_price=Decimal("0.60"))
        await mgr.place_order(mkt_c, "Up", "tok-c-up", Decimal("0.50"), SIZE)

        assert mgr.order_count == 5
        assert mgr.live_order_count == 5
        assert len(mgr.get_open_orders(MKT_A)) == 2
        assert len(mgr.get_open_orders(MKT_B)) == 2
        assert len(mgr.get_open_orders(mkt_c)) == 1

    @pytest.mark.asyncio
    async def test_cancel_one_market_leaves_others(self, mgr):
        await place_pair(mgr, MKT_A)
        await place_pair(mgr, MKT_B, up_price=Decimal("0.30"), down_price=Decimal("0.60"))

        cancelled = await mgr.cancel_all_for_market(MKT_A)
        assert cancelled == 2
        assert mgr.live_order_count == 2
        assert len(mgr.get_open_orders(MKT_B)) == 2
        assert len(mgr.get_open_orders(MKT_A)) == 0

    @pytest.mark.asyncio
    async def test_kill_switch_cancels_all_markets(self, mgr):
        await place_pair(mgr, MKT_A)
        await place_pair(mgr, MKT_B, up_price=Decimal("0.30"), down_price=Decimal("0.60"))

        cancelled = await mgr.cancel_all()
        assert cancelled == 4
        assert mgr.live_order_count == 0

    @pytest.mark.asyncio
    async def test_fill_one_side_place_new_in_same_market(self, mgr):
        up, down = await place_pair(mgr)
        mgr.record_fill(up.order_id, SIZE, PRICE)
        # Up side is now free
        new_up = await place_up(mgr, price=Decimal("0.55"))
        assert new_up.status == OrderStatus.OPEN
        assert mgr.live_order_count == 2  # new up + existing down

    @pytest.mark.asyncio
    async def test_sync_across_markets(self, mgr, client):
        up_a, _ = await place_pair(mgr, MKT_A)
        up_b, _ = await place_pair(mgr, MKT_B, up_price=Decimal("0.30"), down_price=Decimal("0.60"))

        client.simulate_fill(up_a.order_id, SIZE, PRICE)
        client.simulate_fill(up_b.order_id, SIZE, Decimal("0.30"))

        synced = await mgr.sync_all_open_orders()
        assert synced == 4  # all 4 were live before sync
        assert mgr.get_order(up_a.order_id).status == OrderStatus.FILLED
        assert mgr.get_order(up_b.order_id).status == OrderStatus.FILLED
        assert mgr.live_order_count == 2  # two down orders still open


# ---------------------------------------------------------------------------
# Edge cases and error handling
# ---------------------------------------------------------------------------

class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_update_with_cancel_failure(self):
        """If cancel fails during update, no replacement is placed."""
        client = DryRunOrderClient()
        mgr = OrderManager(client)
        rec = await place_up(mgr)

        with patch.object(client, "cancel_order", side_effect=ConnectionError("down")):
            result = await mgr.update_order(rec.order_id, Decimal("0.55"), SIZE)
        assert result is None
        # Original order still live
        assert mgr.get_order(rec.order_id).status == OrderStatus.OPEN

    @pytest.mark.asyncio
    async def test_cancel_partially_filled_order(self, mgr):
        rec = await place_up(mgr)
        mgr.record_fill(rec.order_id, Decimal("30"), PRICE)
        assert rec.status == OrderStatus.PARTIALLY_FILLED

        result = await mgr.cancel_order(rec.order_id)
        assert result is True
        assert rec.status == OrderStatus.CANCELLED
        assert rec.filled_qty == Decimal("30")  # fill data preserved

    @pytest.mark.asyncio
    async def test_update_partially_filled_order(self, mgr):
        """Can update a partially filled order — cancels remainder, places new."""
        rec = await place_up(mgr)
        mgr.record_fill(rec.order_id, Decimal("30"), PRICE)

        new_rec = await mgr.update_order(rec.order_id, Decimal("0.50"), Decimal("70"))
        assert new_rec is not None
        assert new_rec.status == OrderStatus.OPEN
        assert new_rec.size == Decimal("70")
        assert mgr.get_order(rec.order_id).status == OrderStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_rapid_place_cancel_cycles(self, mgr):
        """Rapid create/cancel cycles don't corrupt state."""
        for i in range(10):
            rec = await place_up(mgr, price=Decimal(f"0.{40 + i}"))
            await mgr.cancel_order(rec.order_id)
        assert mgr.live_order_count == 0
        assert mgr.order_count == 10
        # Can still place after all cycles
        rec = await place_up(mgr)
        assert rec.status == OrderStatus.OPEN

    @pytest.mark.asyncio
    async def test_sync_expired_order(self):
        """If CLOB returns NOT_FOUND, order transitions to EXPIRED."""
        client = AsyncMock()
        client.place_limit_order.return_value = {
            "orderID": "exp-1",
            "status": "LIVE",
        }
        client.get_order.return_value = {
            "orderID": "exp-1",
            "status": "NOT_FOUND",
            "filledSize": "0",
            "remainingSize": "0",
        }
        mgr = OrderManager(client)

        rec = await mgr.place_order(MKT_A, "Up", TOKEN_UP_A, PRICE, SIZE)
        await mgr.sync_order_status(rec.order_id)
        assert rec.status == OrderStatus.EXPIRED
        assert mgr.live_order_count == 0
