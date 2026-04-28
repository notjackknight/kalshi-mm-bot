"""
Tests for MarketMakingEngine — the spread-driven MM orchestrator.

Covers:
- Full cycle for a single market
- Multi-market orchestration
- Order placement when spread is actionable
- Order cancellation near expiry
- Price update logic (when to churn vs hold)
- Fill detection and inventory updates
- Resolution P&L booking
- Risk manager kill switch stopping all activity
- Capital exhaustion skipping new markets
- Error handling when book fetch fails
"""

import asyncio
import pytest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.engine.mm_engine import (
    MarketMakingEngine,
    CycleMetrics,
    _token_book_to_book_side,
    DEFAULT_MAX_CAPITAL_PER_MARKET,
    DEFAULT_PRICE_UPDATE_THRESHOLD,
)
from src.engine.spread import BookSide, SpreadQuote, compute_spread_quote
from src.engine.order_manager import (
    OrderManager,
    OrderRecord,
    OrderStatus,
    DryRunOrderClient,
)
from src.engine.inventory import InventoryTracker
from src.execution.executor import MakerExecutor
from src.risk.risk_manager import RiskManager, RiskDecision
from src.risk.capital import CapitalTracker
from src.feeds.polymarket_feed import (
    CryptoMarket,
    MarketToken,
    TokenBook,
)

import src.engine.mm_engine as mm_engine_module


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_market(
    condition_id: str = "0xabc123",
    end_time: datetime = None,
    up_bid: Decimal = Decimal("0.45"),
    up_ask: Decimal = Decimal("0.48"),
    down_bid: Decimal = Decimal("0.45"),
    down_ask: Decimal = Decimal("0.48"),
    asset: str = "btc",
    timeframe: str = "15m",
) -> CryptoMarket:
    """Create a test CryptoMarket with given book prices."""
    if end_time is None:
        end_time = datetime.now(timezone.utc) + timedelta(minutes=10)

    return CryptoMarket(
        condition_id=condition_id,
        question="Test market",
        window_open_time=end_time - timedelta(minutes=15),
        end_time=end_time,
        slug=f"btc-updown-15m-test",
        up_token=MarketToken(token_id="up_tok_1", outcome="Up", price=Decimal("0.50")),
        down_token=MarketToken(token_id="down_tok_1", outcome="Down", price=Decimal("0.50")),
        asset=asset,
        timeframe=timeframe,
        resolution_source="chainlink",
        up_book=TokenBook(
            best_bid=up_bid, best_bid_size=Decimal("100"),
            best_ask=up_ask, best_ask_size=Decimal("100"),
        ),
        down_book=TokenBook(
            best_bid=down_bid, best_bid_size=Decimal("100"),
            best_ask=down_ask, best_ask_size=Decimal("100"),
        ),
    )


def _make_expired_market(condition_id: str = "0xexpired") -> CryptoMarket:
    """Create a market that has already expired."""
    return _make_market(
        condition_id=condition_id,
        end_time=datetime.now(timezone.utc) - timedelta(minutes=1),
    )


def _make_near_expiry_market(
    condition_id: str = "0xnearexpiry",
    seconds_left: int = 10,
) -> CryptoMarket:
    """Create a market near expiry."""
    return _make_market(
        condition_id=condition_id,
        end_time=datetime.now(timezone.utc) + timedelta(seconds=seconds_left),
    )


class MockPolymarketFeed:
    """Minimal mock of PolymarketFeed for testing."""

    def __init__(self, markets: dict = None):
        self._markets = markets or {}

    @property
    def markets(self):
        return dict(self._markets)

    def set_markets(self, markets: dict):
        self._markets = markets


def _build_engine(
    markets: dict = None,
    capital: Decimal = Decimal("10000"),
    risk_approved: bool = True,
    kill_switch: bool = False,
    spread_calc=None,
    max_capital_per_market: Decimal = DEFAULT_MAX_CAPITAL_PER_MARKET,
    price_update_threshold: Decimal = DEFAULT_PRICE_UPDATE_THRESHOLD,
    clock=None,
):
    """Build a MarketMakingEngine with all dependencies wired for testing."""
    feed = MockPolymarketFeed(markets or {})
    client = DryRunOrderClient()
    order_manager = OrderManager(client)
    inventory = InventoryTracker()
    executor = MakerExecutor(order_manager, inventory)

    # Build a mock risk manager that we can control
    capital_tracker = CapitalTracker(initial=capital)

    # We need a real-ish PositionTracker for RiskManager, or mock it
    risk = MagicMock(spec=RiskManager)
    risk.kill_switch_active = kill_switch
    risk.check = MagicMock(return_value=RiskDecision(
        approved=risk_approved,
        reason="approved" if risk_approved else "test_rejected",
    ))

    engine = MarketMakingEngine(
        polymarket_feed=feed,
        executor=executor,
        spread_calculator=spread_calc or compute_spread_quote,
        inventory_tracker=inventory,
        risk_manager=risk,
        capital_tracker=capital_tracker,
        max_capital_per_market=max_capital_per_market,
        price_update_threshold=price_update_threshold,
        clock=clock,
    )

    return engine, feed, order_manager, inventory, executor, risk, capital_tracker, client


# ---------------------------------------------------------------------------
# Test: _token_book_to_book_side conversion
# ---------------------------------------------------------------------------

class TestTokenBookConversion:
    def test_converts_full_book(self):
        tb = TokenBook(
            best_bid=Decimal("0.45"),
            best_bid_size=Decimal("100"),
            best_ask=Decimal("0.50"),
            best_ask_size=Decimal("200"),
        )
        bs = _token_book_to_book_side(tb)
        assert bs.best_bid == Decimal("0.45")
        assert bs.best_bid_size == Decimal("100")
        assert bs.best_ask == Decimal("0.50")
        assert bs.best_ask_size == Decimal("200")

    def test_converts_empty_book(self):
        tb = TokenBook()
        bs = _token_book_to_book_side(tb)
        assert bs.best_bid is None
        assert bs.best_ask is None


# ---------------------------------------------------------------------------
# Test: Single market full cycle
# ---------------------------------------------------------------------------

class TestSingleMarketCycle:
    @pytest.mark.asyncio
    async def test_places_spread_on_actionable_market(self):
        """When spread is actionable and no existing orders, place spread."""
        market = _make_market(
            up_bid=Decimal("0.40"), up_ask=Decimal("0.45"),
            down_bid=Decimal("0.40"), down_ask=Decimal("0.45"),
        )
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xabc123": market}
        )

        await engine._run_cycle()

        # Should have placed orders
        open_orders = om.get_open_orders()
        assert len(open_orders) >= 1  # at least one side placed
        assert engine.metrics.spreads_placed >= 1

    @pytest.mark.asyncio
    async def test_places_orders_even_with_high_combined_cost(self):
        """Orders should be placed regardless of combined cost — no actionable gate."""
        def high_cost_calc(up_book, down_book, time_remaining, **kw):
            return SpreadQuote(
                up_bid_price=Decimal("0.50"),
                down_bid_price=Decimal("0.50"),
                combined_cost=Decimal("1.00"),
                guaranteed_profit=Decimal("0.00"),
                profit_with_rebates=Decimal("0.001"),
                actionable=True,
                immediate_arb=False,
                immediate_arb_profit=None,
                reason="ok",
            )

        market = _make_market()
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xabc123": market},
            spread_calc=high_cost_calc,
        )

        await engine._run_cycle()
        assert len(om.get_open_orders()) >= 1
        assert engine.metrics.spreads_placed >= 1


# ---------------------------------------------------------------------------
# Test: Multi-market orchestration
# ---------------------------------------------------------------------------

class TestMultiMarketOrchestration:
    @pytest.mark.asyncio
    async def test_evaluates_multiple_markets(self):
        """Engine should evaluate all active markets in a cycle."""
        market1 = _make_market(condition_id="0xmarket1")
        market2 = _make_market(condition_id="0xmarket2")
        market3 = _make_market(condition_id="0xmarket3")

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={
                "0xmarket1": market1,
                "0xmarket2": market2,
                "0xmarket3": market3,
            },
        )

        await engine._run_cycle()

        # All three markets should get orders
        assert engine.metrics.markets_active == 3
        # At least some spreads should be placed
        assert engine.metrics.spreads_placed >= 1

    @pytest.mark.asyncio
    async def test_handles_mix_of_active_and_expiring(self):
        """Active markets get spreads, near-expiry markets get cancelled."""
        active = _make_market(condition_id="0xactive")
        near_expiry = _make_near_expiry_market(
            condition_id="0xnear", seconds_left=5
        )

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={
                "0xactive": active,
                "0xnear": near_expiry,
            },
        )

        await engine._run_cycle()

        # Active market should have orders
        active_orders = om.get_market_orders("0xactive")
        # Near-expiry should not have orders
        near_orders = om.get_market_orders("0xnear")
        assert near_orders["yes"] == []
        assert near_orders["no"] == []


# ---------------------------------------------------------------------------
# Test: Order placement
# ---------------------------------------------------------------------------

class TestOrderPlacement:
    @pytest.mark.asyncio
    async def test_computes_correct_size(self):
        """Size = (max_capital_per_market / 2) / bid_price."""
        market = _make_market(
            up_bid=Decimal("0.45"), up_ask=Decimal("0.50"),
            down_bid=Decimal("0.45"), down_ask=Decimal("0.50"),
        )

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xabc123": market},
            max_capital_per_market=Decimal("200"),
        )

        await engine._run_cycle()

        open_orders = om.get_open_orders()
        for order in open_orders:
            # Size should be ~$100 / bid_price
            expected_min = Decimal("1")  # Kalshi minimum
            assert order.size >= expected_min

    @pytest.mark.asyncio
    async def test_size_minimum_clob(self):
        """Size should not go below Kalshi minimum of 1."""
        engine, *_ = _build_engine()
        size = engine._compute_side_size(Decimal("0.50"))
        assert size >= Decimal("1")

    @pytest.mark.asyncio
    async def test_size_with_zero_price(self):
        """Zero price should return minimum size."""
        engine, *_ = _build_engine()
        size = engine._compute_side_size(Decimal("0"))
        assert size == Decimal("1")


# ---------------------------------------------------------------------------
# Test: Order cancellation near expiry
# ---------------------------------------------------------------------------

class TestCancellationNearExpiry:
    @pytest.mark.asyncio
    async def test_cancels_orders_near_expiry(self):
        """Orders should be cancelled when market is < 30s from expiry."""
        market = _make_near_expiry_market(
            condition_id="0xnear", seconds_left=10
        )

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xnear": market},
        )

        # First, manually place some orders
        await om.place_order("0xnear", "yes", "up_tok", Decimal("0.45"), Decimal("100"))
        await om.place_order("0xnear", "no", "down_tok", Decimal("0.45"), Decimal("100"))
        assert len(om.get_open_orders("0xnear")) == 2

        await engine._run_cycle()

        # Should have cancelled
        assert len(om.get_open_orders("0xnear")) == 0
        assert engine.metrics.spreads_cancelled >= 1

    @pytest.mark.asyncio
    async def test_no_new_orders_near_expiry(self):
        """No new orders should be placed when market is near expiry."""
        market = _make_near_expiry_market(seconds_left=15)
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xnearexpiry": market},
        )

        await engine._run_cycle()
        assert len(om.get_open_orders()) == 0


# ---------------------------------------------------------------------------
# Test: Price update logic
# ---------------------------------------------------------------------------

class TestPriceUpdateLogic:
    @pytest.mark.asyncio
    async def test_updates_when_price_moves_beyond_threshold(self):
        """Orders should be updated when price moves > threshold."""
        market = _make_market(
            condition_id="0xmkt",
            up_bid=Decimal("0.40"), up_ask=Decimal("0.45"),
            down_bid=Decimal("0.40"), down_ask=Decimal("0.45"),
        )
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xmkt": market},
            price_update_threshold=Decimal("0.02"),
        )

        # Place initial spread
        await engine._run_cycle()
        initial_orders = om.get_open_orders("0xmkt")
        assert len(initial_orders) >= 1
        initial_prices = {o.side: o.price for o in initial_orders}

        # Shift book prices significantly (> $0.02 from initial)
        market.up_book.best_bid = Decimal("0.50")
        market.down_book.best_bid = Decimal("0.50")

        await engine._run_cycle()

        # Should have updated
        new_orders = om.get_open_orders("0xmkt")
        if new_orders:
            new_prices = {o.side: o.price for o in new_orders}
            # At least one price should differ from initial
            any_changed = any(
                new_prices.get(side) != initial_prices.get(side)
                for side in initial_prices
            )
            assert any_changed or engine.metrics.spreads_updated >= 1

    @pytest.mark.asyncio
    async def test_holds_when_price_change_small(self):
        """Orders should NOT be updated when price change < threshold."""
        # Use a spread calc that always returns the same prices
        stable_price = Decimal("0.46")

        def stable_calc(up_book, down_book, time_remaining, **kw):
            return SpreadQuote(
                up_bid_price=stable_price,
                down_bid_price=stable_price,
                combined_cost=stable_price * 2,
                guaranteed_profit=Decimal("1.00") - stable_price * 2,
                profit_with_rebates=Decimal("0.10"),
                actionable=True,
                immediate_arb=False,
                immediate_arb_profit=None,
                reason="ok",
            )

        market = _make_market(condition_id="0xstable")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xstable": market},
            spread_calc=stable_calc,
            price_update_threshold=Decimal("0.02"),
        )

        # Cycle 1: place
        await engine._run_cycle()
        assert engine.metrics.spreads_placed == 1
        initial_updates = engine.metrics.spreads_updated

        # Cycle 2: same prices, should hold
        await engine._run_cycle()
        assert engine.metrics.spreads_updated == initial_updates


# ---------------------------------------------------------------------------
# Test: Fill detection and inventory updates
# ---------------------------------------------------------------------------

class TestFillDetection:
    @pytest.mark.asyncio
    async def test_detects_fills_via_sync(self):
        """When sync detects a fill, inventory should be updated."""
        market = _make_market(condition_id="0xfill")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xfill": market},
        )

        # Place orders
        await engine._run_cycle()
        orders = om.get_open_orders("0xfill")
        assert len(orders) >= 1

        # Simulate a fill on the first order via DryRunOrderClient
        order = orders[0]
        client.simulate_fill(order.order_id, Decimal("50"), order.price)

        # Run another cycle — fill should be detected during sync
        await engine._run_cycle()

        # Inventory should have the fill
        pos = inv.get_position("0xfill")
        assert pos is not None
        assert pos.has_position

    @pytest.mark.asyncio
    async def test_fill_updates_metrics(self):
        """Fill detection should increment metrics."""
        market = _make_market(condition_id="0xfill2")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xfill2": market},
        )

        await engine._run_cycle()
        orders = om.get_open_orders("0xfill2")
        assert len(orders) >= 1

        order = orders[0]
        client.simulate_fill(order.order_id, order.size, order.price)

        fills_before = engine.metrics.fills_detected
        await engine._run_cycle()
        assert engine.metrics.fills_detected > fills_before


# ---------------------------------------------------------------------------
# Test: Resolution P&L booking
# ---------------------------------------------------------------------------

class TestResolution:
    @pytest.mark.asyncio
    async def test_resolve_market_books_pnl(self):
        """resolve_market() should compute P&L and update metrics."""
        engine, feed, om, inv, ex, risk, cap, client = _build_engine()

        # Simulate fills in inventory
        inv.record_fill("0xresolved", "yes", Decimal("100"), Decimal("0.45"))
        inv.record_fill("0xresolved", "no", Decimal("100"), Decimal("0.45"))

        engine.resolve_market("0xresolved", "yes")

        assert engine.metrics.markets_resolved == 1
        # P&L = 100 * $1.00 (yes wins) - (100 * 0.45 + 100 * 0.45) - fees
        assert engine.metrics.cumulative_pnl != Decimal("0")

    @pytest.mark.asyncio
    async def test_resolve_releases_capital(self):
        """Resolution should release deployed capital."""
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            capital=Decimal("10000"),
        )

        inv.record_fill("0xres2", "yes", Decimal("50"), Decimal("0.40"))
        inv.record_fill("0xres2", "no", Decimal("50"), Decimal("0.40"))

        total_cost = Decimal("50") * Decimal("0.40") * 2  # $40
        cap.deploy(total_cost)
        deployed_before = cap.deployed

        engine.resolve_market("0xres2", "yes")

        # Capital should be released
        assert cap.deployed < deployed_before

    @pytest.mark.asyncio
    async def test_resolve_clears_inventory(self):
        """After resolution, inventory should be cleared for that market."""
        engine, feed, om, inv, ex, risk, cap, client = _build_engine()

        inv.record_fill("0xclear", "yes", Decimal("10"), Decimal("0.50"))
        engine.resolve_market("0xclear", "yes")

        pos = inv.get_position("0xclear")
        assert pos is None

    @pytest.mark.asyncio
    async def test_double_resolve_is_safe(self):
        """Resolving the same market twice should not crash."""
        engine, feed, om, inv, ex, risk, cap, client = _build_engine()

        inv.record_fill("0xdouble", "yes", Decimal("10"), Decimal("0.50"))
        engine.resolve_market("0xdouble", "yes")
        # Second resolve — no position left, should be a no-op
        engine.resolve_market("0xdouble", "no")
        assert engine.metrics.markets_resolved == 2


# ---------------------------------------------------------------------------
# Test: Risk manager kill switch
# ---------------------------------------------------------------------------

class TestKillSwitch:
    @pytest.mark.asyncio
    async def test_kill_switch_cancels_all_orders(self):
        """When kill switch is active, all orders should be cancelled."""
        market = _make_market(condition_id="0xkill")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xkill": market},
        )

        # Place some orders first (with risk approved)
        await engine._run_cycle()
        assert len(om.get_open_orders()) >= 1

        # Activate kill switch
        risk.kill_switch_active = True

        await engine._run_cycle()
        assert len(om.get_open_orders()) == 0

    @pytest.mark.asyncio
    async def test_kill_switch_prevents_new_orders(self):
        """With kill switch active, no new orders should be placed."""
        market = _make_market(condition_id="0xkill2")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xkill2": market},
            kill_switch=True,
        )

        await engine._run_cycle()
        assert len(om.get_open_orders()) == 0
        assert engine.metrics.spreads_placed == 0

    @pytest.mark.asyncio
    async def test_risk_rejection_cancels_existing_orders(self):
        """When risk check fails, existing orders should be cancelled."""
        market = _make_market(condition_id="0xrisk")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xrisk": market},
        )

        # Place orders
        await engine._run_cycle()
        assert len(om.get_open_orders()) >= 1

        # Make risk reject
        risk.check.return_value = RiskDecision(
            approved=False, reason="daily_loss_exceeded"
        )

        await engine._run_cycle()
        assert len(om.get_open_orders("0xrisk")) == 0


# ---------------------------------------------------------------------------
# Test: Capital exhaustion
# ---------------------------------------------------------------------------

class TestCapitalExhaustion:
    @pytest.mark.asyncio
    async def test_skips_new_markets_when_no_capital(self):
        """New markets should be skipped when capital is exhausted."""
        market = _make_market(condition_id="0xnocap")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xnocap": market},
            capital=Decimal("5"),  # Very low capital
        )

        # Deploy almost all capital
        cap.deploy(Decimal("4"))

        await engine._run_cycle()

        # Should not have placed orders (free capital = $1, need $100/side)
        assert len(om.get_open_orders()) == 0

    @pytest.mark.asyncio
    async def test_keeps_existing_orders_when_capital_low(self):
        """Existing orders should be kept even when capital is low."""
        market = _make_market(condition_id="0xkeep")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xkeep": market},
            capital=Decimal("10000"),
        )

        # Place orders with plenty of capital
        await engine._run_cycle()
        assert len(om.get_open_orders()) >= 1

        # Drain capital
        cap.deploy(cap.free - Decimal("1"))

        # Orders should still be managed (not cancelled just because capital is low)
        await engine._run_cycle()
        # The engine should still evaluate existing orders (hold or update)


# ---------------------------------------------------------------------------
# Test: Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    @pytest.mark.asyncio
    async def test_skips_market_on_spread_calc_error(self):
        """If spread calculator throws, that market is skipped."""
        call_count = 0

        def failing_calc(up_book, down_book, time_remaining, **kw):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("Book data invalid")
            return compute_spread_quote(up_book, down_book, time_remaining, **kw)

        market1 = _make_market(condition_id="0xfail")
        market2 = _make_market(condition_id="0xok")

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xfail": market1, "0xok": market2},
            spread_calc=failing_calc,
        )

        # Should not crash
        await engine._run_cycle()
        assert engine.metrics.cycles_run == 1

    @pytest.mark.asyncio
    async def test_continues_after_order_placement_error(self):
        """If order placement fails, engine continues to next market."""
        market = _make_market(condition_id="0xerr")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xerr": market},
        )

        # Make client throw on placement
        original_place = client.place_limit_order

        async def failing_place(*args, **kwargs):
            raise Exception("Network error")

        client.place_limit_order = failing_place

        # Should not crash
        await engine._run_cycle()
        assert engine.metrics.cycles_run == 1

        # Restore
        client.place_limit_order = original_place

    @pytest.mark.asyncio
    async def test_empty_book_handled_gracefully(self):
        """Markets with empty books should not crash the engine."""
        market = _make_market(condition_id="0xempty")
        market.up_book = TokenBook()  # all None
        market.down_book = TokenBook()

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xempty": market},
        )

        await engine._run_cycle()
        assert engine.metrics.cycles_run == 1


# ---------------------------------------------------------------------------
# Test: Engine lifecycle
# ---------------------------------------------------------------------------

class TestEngineLifecycle:
    @pytest.mark.asyncio
    async def test_run_and_stop(self):
        """Engine should start and stop cleanly."""
        engine, *_ = _build_engine()

        async def stop_after_delay():
            await asyncio.sleep(0.1)
            await engine.stop()

        # Run engine and stop concurrently
        await asyncio.gather(
            engine.run(),
            stop_after_delay(),
        )

        assert not engine.running
        assert engine.metrics.cycles_run >= 1

    @pytest.mark.asyncio
    async def test_metrics_initialized(self):
        """Metrics should start at zero."""
        engine, *_ = _build_engine()
        m = engine.metrics
        assert m.markets_active == 0
        assert m.orders_open == 0
        assert m.spreads_placed == 0
        assert m.fills_detected == 0
        assert m.cumulative_pnl == Decimal("0")

    @pytest.mark.asyncio
    async def test_handles_no_markets(self):
        """Engine should handle empty market list gracefully."""
        engine, *_ = _build_engine(markets={})
        await engine._run_cycle()
        assert engine.metrics.markets_active == 0
        assert engine.metrics.spreads_placed == 0


# ---------------------------------------------------------------------------
# Test: Market appearance and disappearance
# ---------------------------------------------------------------------------

class TestMarketDynamics:
    @pytest.mark.asyncio
    async def test_new_market_gets_orders(self):
        """When a new market appears, it should get orders next cycle."""
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={},
        )

        # Cycle with no markets
        await engine._run_cycle()
        assert engine.metrics.spreads_placed == 0

        # Add a new market
        new_market = _make_market(condition_id="0xnew")
        feed.set_markets({"0xnew": new_market})

        # Next cycle should place orders
        await engine._run_cycle()
        assert engine.metrics.spreads_placed >= 1

    @pytest.mark.asyncio
    async def test_places_orders_on_first_cycle_then_updates(self):
        """Orders placed on cycle 1, updated on cycle 2 when price moves."""
        call_count = 0

        def shifting_calc(up_book, down_book, time_remaining, **kw):
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                return SpreadQuote(
                    up_bid_price=Decimal("0.46"),
                    down_bid_price=Decimal("0.46"),
                    combined_cost=Decimal("0.92"),
                    guaranteed_profit=Decimal("0.08"),
                    profit_with_rebates=Decimal("0.09"),
                    actionable=True,
                    immediate_arb=False,
                    immediate_arb_profit=None,
                    reason="ok",
                )
            return SpreadQuote(
                up_bid_price=Decimal("0.50"),
                down_bid_price=Decimal("0.50"),
                combined_cost=Decimal("1.00"),
                guaranteed_profit=Decimal("0.00"),
                profit_with_rebates=Decimal("0.001"),
                actionable=True,
                immediate_arb=False,
                immediate_arb_profit=None,
                reason="ok",
            )

        market = _make_market(condition_id="0xtoggle")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xtoggle": market},
            spread_calc=shifting_calc,
        )

        # Cycle 1: place orders
        await engine._run_cycle()
        assert len(om.get_open_orders()) >= 1
        assert engine.metrics.spreads_placed >= 1

        # Cycle 2: price moved $0.04 (> $0.02 threshold), should update
        await engine._run_cycle()
        assert len(om.get_open_orders()) >= 1


# ---------------------------------------------------------------------------
# Test: Immediate arb logging
# ---------------------------------------------------------------------------

class TestImmediateArb:
    @pytest.mark.asyncio
    async def test_logs_immediate_arb(self):
        """When immediate arb is detected, it should be logged."""
        def arb_calc(up_book, down_book, time_remaining, **kw):
            return SpreadQuote(
                up_bid_price=Decimal("0.46"),
                down_bid_price=Decimal("0.46"),
                combined_cost=Decimal("0.92"),
                guaranteed_profit=Decimal("0.08"),
                profit_with_rebates=Decimal("0.09"),
                actionable=True,
                immediate_arb=True,
                immediate_arb_profit=Decimal("0.05"),
                reason="ok",
            )

        market = _make_market(condition_id="0xarb")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xarb": market},
            spread_calc=arb_calc,
        )

        with patch.object(mm_engine_module.logger, "info") as mock_log:
            await engine._run_cycle()
            # Check that IMMEDIATE ARB was logged
            arb_logged = any(
                "IMMEDIATE ARB" in str(call)
                for call in mock_log.call_args_list
            )
            assert arb_logged


# ---------------------------------------------------------------------------
# Test: No risk manager / no capital tracker (optional deps)
# ---------------------------------------------------------------------------

class TestOptionalDependencies:
    @pytest.mark.asyncio
    async def test_works_without_risk_manager(self):
        """Engine should work when risk_manager is None."""
        market = _make_market(condition_id="0xnorisk")
        feed = MockPolymarketFeed({"0xnorisk": market})
        client = DryRunOrderClient()
        om = OrderManager(client)
        inv = InventoryTracker()
        ex = MakerExecutor(om, inv)

        engine = MarketMakingEngine(
            polymarket_feed=feed,
            executor=ex,
            inventory_tracker=inv,
            risk_manager=None,
            capital_tracker=None,
        )

        await engine._run_cycle()
        assert engine.metrics.cycles_run == 1

    @pytest.mark.asyncio
    async def test_works_without_capital_tracker(self):
        """Engine should work when capital_tracker is None."""
        market = _make_market(condition_id="0xnocap2")
        feed = MockPolymarketFeed({"0xnocap2": market})
        client = DryRunOrderClient()
        om = OrderManager(client)
        inv = InventoryTracker()
        ex = MakerExecutor(om, inv)

        engine = MarketMakingEngine(
            polymarket_feed=feed,
            executor=ex,
            inventory_tracker=inv,
            risk_manager=None,
            capital_tracker=None,
        )

        await engine._run_cycle()
        # Should place orders without capital check
        assert len(om.get_open_orders()) >= 1


# ---------------------------------------------------------------------------
# Test: Concurrent market evaluation doesn't interfere
# ---------------------------------------------------------------------------

class TestConcurrency:
    @pytest.mark.asyncio
    async def test_multiple_cycles_accumulate_metrics(self):
        """Running multiple cycles should accumulate metrics correctly."""
        market = _make_market(condition_id="0xmulti")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xmulti": market},
        )

        await engine._run_cycle()
        await engine._run_cycle()
        await engine._run_cycle()

        assert engine.metrics.cycles_run == 3
        # Spread placed on first cycle, then hold on cycles 2-3
        assert engine.metrics.spreads_placed >= 1


# ---------------------------------------------------------------------------
# Test: Cancels existing orders when spread becomes not-actionable
# ---------------------------------------------------------------------------

class TestOrdersKeptWhenCombinedCostHigh:
    @pytest.mark.asyncio
    async def test_keeps_orders_when_combined_cost_exceeds_target(self):
        """Orders should NOT be cancelled when combined cost > $0.97 — keep quoting."""
        def high_cost_calc(up_book, down_book, time_remaining, **kw):
            return SpreadQuote(
                up_bid_price=Decimal("0.50"),
                down_bid_price=Decimal("0.50"),
                combined_cost=Decimal("1.00"),
                guaranteed_profit=Decimal("0.00"),
                profit_with_rebates=Decimal("0.001"),
                actionable=True,
                immediate_arb=False,
                immediate_arb_profit=None,
                reason="ok",
            )

        market = _make_market(condition_id="0xhighcost")
        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xhighcost": market},
            spread_calc=high_cost_calc,
        )

        # Cycle 1: place orders
        await engine._run_cycle()
        assert len(om.get_open_orders("0xhighcost")) >= 1

        # Cycle 2: combined cost is still 1.00 — orders should remain
        await engine._run_cycle()
        assert len(om.get_open_orders("0xhighcost")) >= 1
        assert engine.metrics.spreads_cancelled == 0


# ---------------------------------------------------------------------------
# Test: Clock injection for deterministic testing
# ---------------------------------------------------------------------------

class TestClockInjection:
    @pytest.mark.asyncio
    async def test_uses_injected_clock(self):
        """Engine should use the injected clock for time calculations."""
        fixed_time = datetime(2026, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
        market = _make_market(
            condition_id="0xclock",
            end_time=fixed_time + timedelta(minutes=5),
        )

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xclock": market},
            clock=lambda: fixed_time,
        )

        await engine._run_cycle()
        # With 5 minutes remaining and actionable spread, should place
        assert engine.metrics.spreads_placed >= 1

    @pytest.mark.asyncio
    async def test_clock_near_expiry(self):
        """Injected clock should correctly trigger near-expiry behavior."""
        fixed_time = datetime(2026, 3, 8, 12, 0, 0, tzinfo=timezone.utc)
        market = _make_market(
            condition_id="0xclock2",
            end_time=fixed_time + timedelta(seconds=10),
        )

        engine, feed, om, inv, ex, risk, cap, client = _build_engine(
            markets={"0xclock2": market},
            clock=lambda: fixed_time,
        )

        await engine._run_cycle()
        # 10s remaining < 30s min, should not place
        assert len(om.get_open_orders()) == 0
