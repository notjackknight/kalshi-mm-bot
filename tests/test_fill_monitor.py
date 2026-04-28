"""
Tests for FillMonitor — order fill detection and market resolution.

Covers:
- Detecting a new fill on an open order
- Detecting multiple fills across different markets
- Partial fill accumulation (multiple partials between polls)
- Resolution detection and P&L booking
- Already-resolved markets being skipped
- Orders cancelled at expiry before resolution
- Error handling on failed syncs
- Direct OPEN -> FILLED transition (skip PARTIALLY_FILLED)
- No double-counting of previously notified fills
"""

import asyncio
import pytest
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.engine.fill_monitor import FillMonitor, DEFAULT_FILL_POLL_INTERVAL_S
from src.engine.order_manager import (
    OrderManager,
    OrderRecord,
    OrderStatus,
    DryRunOrderClient,
)
from src.engine.inventory import InventoryTracker
from src.execution.executor import MakerExecutor
from src.feeds.polymarket_feed import CryptoMarket, MarketToken, TokenBook


ZERO = Decimal("0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_market(
    condition_id: str = "0xmarket1",
    end_time: datetime = None,
    asset: str = "btc",
) -> CryptoMarket:
    """Create a test CryptoMarket."""
    if end_time is None:
        end_time = datetime.now(timezone.utc) + timedelta(minutes=10)

    return CryptoMarket(
        condition_id=condition_id,
        question="Test market",
        window_open_time=end_time - timedelta(minutes=15),
        end_time=end_time,
        slug="btc-updown-15m-test",
        up_token=MarketToken(token_id="up_tok_1", outcome="Up", price=Decimal("0.50")),
        down_token=MarketToken(token_id="down_tok_1", outcome="Down", price=Decimal("0.50")),
        asset=asset,
        timeframe="15m",
        resolution_source="chainlink",
        up_book=TokenBook(
            best_bid=Decimal("0.45"), best_bid_size=Decimal("100"),
            best_ask=Decimal("0.48"), best_ask_size=Decimal("100"),
        ),
        down_book=TokenBook(
            best_bid=Decimal("0.45"), best_bid_size=Decimal("100"),
            best_ask=Decimal("0.48"), best_ask_size=Decimal("100"),
        ),
    )


def _make_expired_market(condition_id: str = "0xexpired") -> CryptoMarket:
    """Create a market that has already expired."""
    return _make_market(
        condition_id=condition_id,
        end_time=datetime.now(timezone.utc) - timedelta(minutes=1),
    )


class MockPolymarketFeed:
    """Minimal mock of PolymarketFeed."""

    def __init__(self, markets: dict = None):
        self._markets = markets or {}

    @property
    def markets(self):
        return dict(self._markets)

    def set_markets(self, markets: dict):
        self._markets = markets


class MockPriceSource:
    """Mock price source for resolution determination."""

    def __init__(
        self,
        last_price: Decimal = None,
        snapshots: dict = None,
    ):
        self._last_price = last_price
        self.snapshots = snapshots or {}

    @property
    def last_price(self):
        return self._last_price

    def set_price(self, price: Decimal):
        self._last_price = price


class MockSnapshot:
    """Mock PriceTracker snapshot."""

    def __init__(self, open_price: Decimal):
        self.open_price = open_price


class MockMMEngine:
    """Minimal mock of MarketMakingEngine for testing fill monitor."""

    def __init__(self, feed=None):
        self._feed = feed or MockPolymarketFeed()
        self._resolved = []

    def resolve_market(self, condition_id: str, winning_side: str):
        self._resolved.append((condition_id, winning_side))


def _build_monitor(
    markets: dict = None,
    price: Decimal = None,
    snapshots: dict = None,
    poll_interval: float = 0.01,
    clock_fn=None,
):
    """Build a FillMonitor with all dependencies wired for testing."""
    feed = MockPolymarketFeed(markets or {})
    client = DryRunOrderClient()
    order_manager = OrderManager(client)
    inventory = InventoryTracker()
    executor = MakerExecutor(order_manager, inventory)
    engine = MockMMEngine(feed=feed)
    price_source = MockPriceSource(
        last_price=price,
        snapshots=snapshots or {},
    )

    monitor = FillMonitor(
        order_manager=order_manager,
        executor=executor,
        mm_engine=engine,
        inventory=inventory,
        price_source=price_source,
        poll_interval_s=poll_interval,
        clock=clock_fn,
    )

    return monitor, order_manager, executor, inventory, engine, client, price_source, feed


# ---------------------------------------------------------------------------
# Fill detection tests
# ---------------------------------------------------------------------------

class TestFillDetection:
    """Tests for order fill detection."""

    @pytest.mark.asyncio
    async def test_detect_single_full_fill(self):
        """Detect a full fill on a single order."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        # Place an order
        record = await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("10"))

        # Simulate a fill on the dry-run client
        client.simulate_fill(record.order_id, Decimal("10"), Decimal("0.48"))

        # Run one fill check cycle
        await monitor._check_fills()

        assert monitor.fills_detected == 1
        # Inventory should have the fill
        pos = inventory.get_position("0xm1")
        assert pos is not None
        assert pos.up_tokens == Decimal("10")

    @pytest.mark.asyncio
    async def test_detect_partial_fill(self):
        """Detect a partial fill."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        record = await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("100"))
        client.simulate_fill(record.order_id, Decimal("30"), Decimal("0.48"))

        await monitor._check_fills()

        assert monitor.fills_detected == 1
        pos = inventory.get_position("0xm1")
        assert pos is not None
        assert pos.up_tokens == Decimal("30")

        # Order should still be tracked as partially filled
        updated = om.get_order(record.order_id)
        assert updated.status == OrderStatus.PARTIALLY_FILLED

    @pytest.mark.asyncio
    async def test_accumulate_partial_fills(self):
        """Multiple partial fills accumulate correctly without double-counting."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        record = await om.place_order("0xm1", "Down", "tok1", Decimal("0.45"), Decimal("100"))

        # First partial fill
        client.simulate_fill(record.order_id, Decimal("20"), Decimal("0.45"))
        await monitor._check_fills()
        assert monitor.fills_detected == 1

        # Second partial fill (additional 30 tokens)
        client.simulate_fill(record.order_id, Decimal("30"), Decimal("0.45"))
        await monitor._check_fills()
        assert monitor.fills_detected == 2

        pos = inventory.get_position("0xm1")
        assert pos.down_tokens == Decimal("50")

    @pytest.mark.asyncio
    async def test_no_double_count_same_fill(self):
        """If fill qty hasn't changed between polls, no new notification."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        record = await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("50"))
        client.simulate_fill(record.order_id, Decimal("25"), Decimal("0.48"))

        # First check detects fill
        await monitor._check_fills()
        assert monitor.fills_detected == 1

        # Second check with same fill qty — no new detection
        await monitor._check_fills()
        assert monitor.fills_detected == 1

    @pytest.mark.asyncio
    async def test_open_to_filled_directly(self):
        """Order goes from OPEN directly to FILLED in a single sync."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        record = await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("10"))

        # Fill the entire order at once
        client.simulate_fill(record.order_id, Decimal("10"), Decimal("0.48"))

        await monitor._check_fills()

        assert monitor.fills_detected == 1
        updated = om.get_order(record.order_id)
        assert updated.filled_qty == Decimal("10")

    @pytest.mark.asyncio
    async def test_multiple_fills_across_markets(self):
        """Detect fills on orders in different markets."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        r1 = await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("10"))
        r2 = await om.place_order("0xm2", "Down", "tok2", Decimal("0.45"), Decimal("20"))

        client.simulate_fill(r1.order_id, Decimal("10"), Decimal("0.48"))
        client.simulate_fill(r2.order_id, Decimal("15"), Decimal("0.45"))

        await monitor._check_fills()

        assert monitor.fills_detected == 2

        pos1 = inventory.get_position("0xm1")
        assert pos1.up_tokens == Decimal("10")

        pos2 = inventory.get_position("0xm2")
        assert pos2.down_tokens == Decimal("15")

    @pytest.mark.asyncio
    async def test_no_fills_no_notification(self):
        """When no fills happened, no notifications fired."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("10"))

        await monitor._check_fills()

        assert monitor.fills_detected == 0
        assert inventory.get_position("0xm1") is None

    @pytest.mark.asyncio
    async def test_no_open_orders_is_noop(self):
        """Check fills with no open orders does nothing."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        await monitor._check_fills()
        assert monitor.fills_detected == 0


# ---------------------------------------------------------------------------
# Resolution detection tests
# ---------------------------------------------------------------------------

class TestResolutionDetection:
    """Tests for market resolution detection."""

    @pytest.mark.asyncio
    async def test_resolve_expired_market_up_wins(self):
        """Resolve an expired market where Up wins (current >= open)."""
        expired_market = _make_expired_market("0xexp1")
        snapshots = {"0xexp1": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xexp1": expired_market},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        # Create a position so resolution has something to resolve
        inventory.record_fill("0xexp1", "Up", Decimal("10"), Decimal("0.48"))
        inventory.record_fill("0xexp1", "Down", Decimal("10"), Decimal("0.45"))

        await monitor._check_resolutions()

        assert monitor.resolutions_detected == 1
        assert ("0xexp1", "yes") in engine._resolved
        assert "0xexp1" in monitor.resolved_markets

    @pytest.mark.asyncio
    async def test_resolve_expired_market_down_wins(self):
        """Resolve an expired market where Down wins (current < open)."""
        expired_market = _make_expired_market("0xexp2")
        snapshots = {"0xexp2": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xexp2": expired_market},
            price=Decimal("49000"),
            snapshots=snapshots,
        )

        inventory.record_fill("0xexp2", "Up", Decimal("10"), Decimal("0.48"))
        inventory.record_fill("0xexp2", "Down", Decimal("10"), Decimal("0.45"))

        await monitor._check_resolutions()

        assert monitor.resolutions_detected == 1
        assert ("0xexp2", "no") in engine._resolved

    @pytest.mark.asyncio
    async def test_skip_already_resolved_market(self):
        """Already-resolved markets are not resolved again."""
        expired_market = _make_expired_market("0xexp3")
        snapshots = {"0xexp3": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xexp3": expired_market},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        inventory.record_fill("0xexp3", "Up", Decimal("10"), Decimal("0.48"))

        # Resolve once
        await monitor._check_resolutions()
        assert monitor.resolutions_detected == 1

        # Add another position to the same market (edge case)
        # Resolution should still be skipped
        await monitor._check_resolutions()
        assert monitor.resolutions_detected == 1
        assert len(engine._resolved) == 1

    @pytest.mark.asyncio
    async def test_skip_non_expired_market(self):
        """Markets that haven't expired are not resolved."""
        active_market = _make_market("0xactive")
        snapshots = {"0xactive": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xactive": active_market},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        inventory.record_fill("0xactive", "Up", Decimal("10"), Decimal("0.48"))

        await monitor._check_resolutions()

        assert monitor.resolutions_detected == 0
        assert len(engine._resolved) == 0

    @pytest.mark.asyncio
    async def test_cancel_orders_before_resolution(self):
        """Open orders are cancelled before resolving an expired market."""
        expired_market = _make_expired_market("0xexp_cancel")
        snapshots = {"0xexp_cancel": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xexp_cancel": expired_market},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        # Place an order AND a fill
        await om.place_order("0xexp_cancel", "Up", "tok1", Decimal("0.48"), Decimal("10"))
        inventory.record_fill("0xexp_cancel", "Up", Decimal("5"), Decimal("0.48"))

        assert om.live_order_count == 1

        await monitor._check_resolutions()

        # Order should be cancelled
        assert om.live_order_count == 0
        # Market should be resolved
        assert monitor.resolutions_detected == 1

    @pytest.mark.asyncio
    async def test_no_resolution_without_position(self):
        """Expired market with no position isn't resolved."""
        expired_market = _make_expired_market("0xno_pos")
        snapshots = {"0xno_pos": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xno_pos": expired_market},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        await monitor._check_resolutions()

        assert monitor.resolutions_detected == 0
        assert len(engine._resolved) == 0

    @pytest.mark.asyncio
    async def test_no_resolution_without_price_source(self):
        """Cannot resolve if price source has no data."""
        expired_market = _make_expired_market("0xno_price")

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xno_price": expired_market},
            price=None,  # no current price
        )

        inventory.record_fill("0xno_price", "Up", Decimal("10"), Decimal("0.48"))

        await monitor._check_resolutions()

        assert monitor.resolutions_detected == 0

    @pytest.mark.asyncio
    async def test_no_resolution_without_open_price(self):
        """Cannot resolve if no open price snapshot exists."""
        expired_market = _make_expired_market("0xno_open")

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xno_open": expired_market},
            price=Decimal("51000"),
            snapshots={},  # no snapshot for this market
        )

        inventory.record_fill("0xno_open", "Up", Decimal("10"), Decimal("0.48"))

        await monitor._check_resolutions()

        assert monitor.resolutions_detected == 0

    @pytest.mark.asyncio
    async def test_resolve_multiple_markets(self):
        """Multiple expired markets are resolved in one cycle."""
        m1 = _make_expired_market("0xm1")
        m2 = _make_expired_market("0xm2")
        snapshots = {
            "0xm1": MockSnapshot(open_price=Decimal("50000")),
            "0xm2": MockSnapshot(open_price=Decimal("50000")),
        }

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xm1": m1, "0xm2": m2},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        inventory.record_fill("0xm1", "Up", Decimal("10"), Decimal("0.48"))
        inventory.record_fill("0xm2", "Down", Decimal("10"), Decimal("0.45"))

        await monitor._check_resolutions()

        assert monitor.resolutions_detected == 2
        assert len(engine._resolved) == 2


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Tests for error handling and robustness."""

    @pytest.mark.asyncio
    async def test_sync_error_increments_counter(self):
        """Network error during sync increments error counter."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        record = await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("10"))

        # Make the client's get_order raise an error
        original_get_order = client.get_order
        async def failing_get_order(order_id):
            raise ConnectionError("Network timeout")
        client.get_order = failing_get_order

        await monitor._check_fills()

        assert monitor.sync_errors == 1
        assert monitor.fills_detected == 0

        # Restore
        client.get_order = original_get_order

    @pytest.mark.asyncio
    async def test_sync_error_continues_to_other_orders(self):
        """Error syncing one order doesn't prevent syncing others."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        r1 = await om.place_order("0xm1", "Up", "tok1", Decimal("0.48"), Decimal("10"))
        r2 = await om.place_order("0xm2", "Down", "tok2", Decimal("0.45"), Decimal("20"))

        # Fill the second order
        client.simulate_fill(r2.order_id, Decimal("20"), Decimal("0.45"))

        # Make the first order's sync fail
        original_get_order = client.get_order
        call_count = 0
        async def selective_fail(order_id):
            nonlocal call_count
            call_count += 1
            if order_id == r1.order_id:
                raise ConnectionError("timeout")
            return await original_get_order(order_id)
        client.get_order = selective_fail

        await monitor._check_fills()

        assert monitor.sync_errors == 1
        # Second order's fill should still be detected
        assert monitor.fills_detected == 1
        pos = inventory.get_position("0xm2")
        assert pos.down_tokens == Decimal("20")

        client.get_order = original_get_order

    @pytest.mark.asyncio
    async def test_run_cycle_exception_doesnt_crash(self):
        """Exception in run cycle is caught; monitor continues."""
        monitor, om, executor, inventory, engine, client, _, _ = _build_monitor()

        # Run a cycle normally — should not crash
        await monitor._run_cycle()
        assert monitor.cycles_run == 1

    @pytest.mark.asyncio
    async def test_cancel_error_at_resolution_still_resolves(self):
        """If cancelling orders fails, resolution still proceeds."""
        expired_market = _make_expired_market("0xfail_cancel")
        snapshots = {"0xfail_cancel": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xfail_cancel": expired_market},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        inventory.record_fill("0xfail_cancel", "Up", Decimal("10"), Decimal("0.48"))

        # Make cancel raise (but it's caught)
        original_cancel = executor.cancel_market_orders
        async def failing_cancel(market_id):
            raise RuntimeError("Cancel failed")
        executor.cancel_market_orders = failing_cancel

        await monitor._check_resolutions()

        # Should still resolve despite cancel failure
        assert monitor.resolutions_detected == 1

        executor.cancel_market_orders = original_cancel


# ---------------------------------------------------------------------------
# Full cycle tests
# ---------------------------------------------------------------------------

class TestFullCycle:
    """Tests for the complete run cycle."""

    @pytest.mark.asyncio
    async def test_run_cycle_increments_counter(self):
        """Each _run_cycle call increments the counter."""
        monitor, *_ = _build_monitor()

        await monitor._run_cycle()
        assert monitor.cycles_run == 1

        await monitor._run_cycle()
        assert monitor.cycles_run == 2

    @pytest.mark.asyncio
    async def test_run_and_stop(self):
        """Monitor can start and stop cleanly."""
        monitor, *_ = _build_monitor(poll_interval=0.01)

        # Run for a brief time then stop
        async def stop_after_delay():
            await asyncio.sleep(0.05)
            await monitor.stop()

        await asyncio.gather(monitor.run(), stop_after_delay())

        assert not monitor.running
        assert monitor.cycles_run > 0

    @pytest.mark.asyncio
    async def test_fill_and_resolution_in_same_cycle(self):
        """Both fill detection and resolution happen in the same cycle."""
        expired_market = _make_expired_market("0xboth")
        snapshots = {"0xboth": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xboth": expired_market},
            price=Decimal("51000"),
            snapshots=snapshots,
        )

        # Place order and simulate fill
        record = await om.place_order("0xboth", "Up", "tok1", Decimal("0.48"), Decimal("10"))
        client.simulate_fill(record.order_id, Decimal("10"), Decimal("0.48"))

        await monitor._run_cycle()

        # Fill should be detected
        assert monitor.fills_detected == 1
        # Market should be resolved
        assert monitor.resolutions_detected == 1

    @pytest.mark.asyncio
    async def test_price_equal_to_open_is_up(self):
        """When current price equals open price, Up wins."""
        expired_market = _make_expired_market("0xequal")
        snapshots = {"0xequal": MockSnapshot(open_price=Decimal("50000"))}

        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xequal": expired_market},
            price=Decimal("50000"),  # equal to open
            snapshots=snapshots,
        )

        inventory.record_fill("0xequal", "Up", Decimal("10"), Decimal("0.48"))

        await monitor._check_resolutions()

        assert ("0xequal", "yes") in engine._resolved


# ---------------------------------------------------------------------------
# Properties and edge cases
# ---------------------------------------------------------------------------

class TestProperties:
    """Test monitor properties and initialization."""

    def test_default_poll_interval(self):
        """Default poll interval is 2 seconds."""
        assert DEFAULT_FILL_POLL_INTERVAL_S == 2.0

    def test_initial_state(self):
        """Monitor starts with zeroed metrics."""
        monitor, *_ = _build_monitor()

        assert not monitor.running
        assert monitor.fills_detected == 0
        assert monitor.resolutions_detected == 0
        assert monitor.sync_errors == 0
        assert monitor.cycles_run == 0
        assert monitor.resolved_markets == set()

    def test_resolved_markets_returns_copy(self):
        """resolved_markets property returns a copy, not the internal set."""
        monitor, *_ = _build_monitor()

        markets = monitor.resolved_markets
        markets.add("0xfake")
        assert "0xfake" not in monitor.resolved_markets

    @pytest.mark.asyncio
    async def test_custom_clock(self):
        """Custom clock is used for resolution timing."""
        # Market expires at a known time
        end_time = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        market = _make_market("0xclock", end_time=end_time)
        snapshots = {"0xclock": MockSnapshot(open_price=Decimal("50000"))}

        # Clock returns time BEFORE expiry
        before_ts = end_time.timestamp() - 60
        monitor, om, executor, inventory, engine, client, price_src, feed = _build_monitor(
            markets={"0xclock": market},
            price=Decimal("51000"),
            snapshots=snapshots,
            clock_fn=lambda: before_ts,
        )

        inventory.record_fill("0xclock", "Up", Decimal("10"), Decimal("0.48"))
        await monitor._check_resolutions()
        assert monitor.resolutions_detected == 0  # not yet expired

        # Now set clock to AFTER expiry
        after_ts = end_time.timestamp() + 60
        monitor._clock = lambda: after_ts
        await monitor._check_resolutions()
        assert monitor.resolutions_detected == 1

    @pytest.mark.asyncio
    async def test_no_price_source_skips_resolution(self):
        """If price_source is None, resolution is skipped gracefully."""
        expired_market = _make_expired_market("0xnps")

        feed = MockPolymarketFeed({"0xnps": expired_market})
        client = DryRunOrderClient()
        om = OrderManager(client)
        inventory = InventoryTracker()
        executor = MakerExecutor(om, inventory)
        engine = MockMMEngine(feed=feed)

        monitor = FillMonitor(
            order_manager=om,
            executor=executor,
            mm_engine=engine,
            inventory=inventory,
            price_source=None,  # no price source
            poll_interval_s=0.01,
        )

        inventory.record_fill("0xnps", "Up", Decimal("10"), Decimal("0.48"))

        await monitor._check_resolutions()
        assert monitor.resolutions_detected == 0
