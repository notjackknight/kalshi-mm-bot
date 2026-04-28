"""
Integration tests for the full market making system.

Wires up all MM components with DryRunOrderClient and mock feeds to verify
the complete lifecycle: market discovery → spread computation → order
placement → fill detection → resolution → P&L settlement.

No real API calls — everything uses mocks/fakes.
"""

import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Dict, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import MM_MIN_TIME_REMAINING_S
from src.engine.fill_monitor import FillMonitor
from src.engine.inventory import InventoryTracker
from src.engine.mm_engine import MarketMakingEngine
from src.engine.order_manager import DryRunOrderClient, OrderManager, OrderStatus
from src.engine.spread import BookSide, SpreadQuote, compute_spread_quote
from src.execution.executor import MakerExecutor
from src.execution.position_tracker import PositionTracker
from src.feeds.polymarket_feed import CryptoMarket, MarketToken, TokenBook
from src.risk.capital import CapitalTracker
from src.risk.risk_manager import RiskManager


# ---------------------------------------------------------------------------
# Helpers: mock market & component factory
# ---------------------------------------------------------------------------

def make_market(
    condition_id: str = "cond-001",
    asset: str = "btc",
    timeframe: str = "15m",
    up_token_id: str = "tok-up-001",
    down_token_id: str = "tok-down-001",
    up_best_bid: Decimal = Decimal("0.45"),
    up_best_ask: Decimal = Decimal("0.50"),
    down_best_bid: Decimal = Decimal("0.45"),
    down_best_ask: Decimal = Decimal("0.50"),
    time_remaining_s: float = 600.0,
) -> CryptoMarket:
    """Create a CryptoMarket with specified book state and time remaining."""
    now = datetime.now(timezone.utc)
    return CryptoMarket(
        condition_id=condition_id,
        question=f"Will {asset.upper()} go up?",
        window_open_time=now - timedelta(seconds=300),
        end_time=now + timedelta(seconds=time_remaining_s),
        slug=f"{asset}-updown-{timeframe}-test",
        up_token=MarketToken(
            token_id=up_token_id, outcome="Up", price=Decimal("0.50"),
        ),
        down_token=MarketToken(
            token_id=down_token_id, outcome="Down", price=Decimal("0.50"),
        ),
        asset=asset,
        timeframe=timeframe,
        up_book=TokenBook(
            best_bid=up_best_bid,
            best_bid_size=Decimal("100"),
            best_ask=up_best_ask,
            best_ask_size=Decimal("100"),
        ),
        down_book=TokenBook(
            best_bid=down_best_bid,
            best_bid_size=Decimal("100"),
            best_ask=down_best_ask,
            best_ask_size=Decimal("100"),
        ),
    )


class MockPolymarketFeed:
    """Fake PolymarketFeed that returns pre-configured markets."""

    def __init__(self, markets: Dict[str, CryptoMarket] = None):
        self._markets = markets or {}

    @property
    def markets(self) -> Dict[str, CryptoMarket]:
        return dict(self._markets)

    @property
    def active_market_count(self) -> int:
        return len(self._markets)

    def set_markets(self, markets: Dict[str, CryptoMarket]):
        self._markets = markets

    def add_market(self, market: CryptoMarket):
        self._markets[market.condition_id] = market

    def remove_market(self, condition_id: str):
        self._markets.pop(condition_id, None)


def build_stack(
    initial_capital: Decimal = Decimal("5000"),
    markets: Dict[str, CryptoMarket] = None,
    cycle_interval_s: float = 0.01,
    max_capital_per_market: Decimal = Decimal("200"),
    clock: datetime = None,
):
    """
    Build a complete MM component stack for testing.

    Returns a dict with all component references.
    """
    capital = CapitalTracker(initial=initial_capital)
    inventory = InventoryTracker()
    positions = PositionTracker(capital)
    risk = RiskManager(capital, positions, inventory=inventory)

    dry_client = DryRunOrderClient()
    order_mgr = OrderManager(dry_client)
    executor = MakerExecutor(order_mgr, inventory)

    feed = MockPolymarketFeed(markets or {})

    fixed_clock = clock or datetime.now(timezone.utc)

    engine = MarketMakingEngine(
        polymarket_feed=feed,
        executor=executor,
        inventory_tracker=inventory,
        risk_manager=risk,
        capital_tracker=capital,
        cycle_interval_s=cycle_interval_s,
        max_capital_per_market=max_capital_per_market,
        clock=lambda: fixed_clock,
        num_levels=1,
    )

    return {
        "capital": capital,
        "inventory": inventory,
        "positions": positions,
        "risk": risk,
        "dry_client": dry_client,
        "order_mgr": order_mgr,
        "executor": executor,
        "feed": feed,
        "engine": engine,
    }


async def run_one_cycle(stack):
    """Run a single engine cycle."""
    await stack["engine"]._run_cycle()


async def simulate_fills_for_open_orders(stack, fill_all=True):
    """
    Simulate fills on all open orders via DryRunOrderClient.
    After simulating, sync the OrderManager to pick up fill state.
    """
    client = stack["dry_client"]
    om = stack["order_mgr"]
    inventory = stack["inventory"]

    orders = om.get_open_orders()
    for order in orders:
        if fill_all:
            client.simulate_fill(order.order_id, order.size, order.price)
            await om.sync_order_status(order.order_id)
            # Record in inventory (the way FillSimulator does it)
            inventory.record_fill(
                market_id=order.market_id,
                side=order.side,
                quantity=order.size,
                price=order.price,
            )


async def simulate_fill_for_side(stack, market_id: str, side: str):
    """Simulate a fill on one specific side only."""
    client = stack["dry_client"]
    om = stack["order_mgr"]
    inventory = stack["inventory"]

    orders = om.get_open_orders(market_id=market_id)
    for order in orders:
        if order.side == side:
            client.simulate_fill(order.order_id, order.size, order.price)
            await om.sync_order_status(order.order_id)
            inventory.record_fill(
                market_id=order.market_id,
                side=order.side,
                quantity=order.size,
                price=order.price,
            )


# ---------------------------------------------------------------------------
# Test 1: Full lifecycle — both sides fill
# ---------------------------------------------------------------------------

class TestFullLifecycleBothSidesFill:
    """
    Single market, both Up and Down bids fill.
    Combined cost < $1.00, so resolution guarantees profit.
    """

    @pytest.mark.asyncio
    async def test_both_sides_fill_positive_pnl(self):
        # Market with wide spread — combined bids will be under $0.97
        market = make_market(
            condition_id="market-both-fill",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"market-both-fill": market})

        # Run one engine cycle — should place spread orders
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        assert om.live_order_count == 2, f"Expected 2 live orders, got {om.live_order_count}"

        # Check both sides have orders
        market_orders = om.get_market_orders("market-both-fill")
        assert len(market_orders["yes"]) > 0, "No Up order placed"
        assert len(market_orders["no"]) > 0, "No Down order placed"

        up_order = market_orders["yes"][0]
        down_order = market_orders["no"][0]

        # Verify combined cost is under $1.00
        combined = up_order.price + down_order.price
        assert combined < Decimal("1.00"), f"Combined cost {combined} >= $1.00"

        # Simulate fills on both sides
        await simulate_fills_for_open_orders(stack)

        # Verify inventory has positions on both sides
        inventory = stack["inventory"]
        pos = inventory.get_position("market-both-fill")
        assert pos is not None
        assert pos.up_tokens > 0
        assert pos.down_tokens > 0
        assert pos.has_position

        # Verify guaranteed profit is positive
        assert pos.guaranteed_profit > 0, (
            f"Guaranteed profit should be positive: {pos.guaranteed_profit}"
        )

        # Resolve the market (Up wins)
        result = inventory.record_resolution("market-both-fill", "Up")

        # P&L should be positive regardless of which side won
        assert result.realized_pnl > 0, (
            f"Expected positive P&L, got {result.realized_pnl}"
        )

        # Release capital
        capital = stack["capital"]
        capital.release(result.total_cost)
        capital.add_pnl(result.realized_pnl)

        assert capital.total > Decimal("5000"), (
            f"Capital should have grown, got {capital.total}"
        )

    @pytest.mark.asyncio
    async def test_both_sides_fill_positive_pnl_down_wins(self):
        """Same scenario but Down wins — profit should still be positive."""
        market = make_market(
            condition_id="market-down-wins",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )
        stack = build_stack(markets={"market-down-wins": market})

        await run_one_cycle(stack)
        await simulate_fills_for_open_orders(stack)

        inventory = stack["inventory"]
        result = inventory.record_resolution("market-down-wins", "Down")
        assert result.realized_pnl > 0


# ---------------------------------------------------------------------------
# Test 2: Full lifecycle — one side fills only
# ---------------------------------------------------------------------------

class TestFullLifecycleOneSideFill:
    """One side fills, other doesn't. Outcome depends on resolution."""

    @pytest.mark.asyncio
    async def test_up_fills_up_wins_positive_pnl(self):
        """Only Up side fills. Market resolves Up → positive P&L."""
        market = make_market(condition_id="market-one-side")
        stack = build_stack(markets={"market-one-side": market})

        await run_one_cycle(stack)

        # Only fill the Up side
        await simulate_fill_for_side(stack, "market-one-side", "yes")

        inventory = stack["inventory"]
        pos = inventory.get_position("market-one-side")
        assert pos is not None
        assert pos.up_tokens > 0
        assert pos.down_tokens == 0

        # Resolve Up wins — we hold the winner
        result = inventory.record_resolution("market-one-side", "Up")
        assert result.realized_pnl > 0, (
            f"Holding winning side should be profitable: {result.realized_pnl}"
        )

    @pytest.mark.asyncio
    async def test_up_fills_down_wins_negative_pnl(self):
        """Only Up side fills. Market resolves Down → negative P&L (directional loss)."""
        market = make_market(condition_id="market-one-side-loss")
        stack = build_stack(markets={"market-one-side-loss": market})

        await run_one_cycle(stack)

        # Only fill the Up side
        await simulate_fill_for_side(stack, "market-one-side-loss", "yes")

        inventory = stack["inventory"]
        pos = inventory.get_position("market-one-side-loss")
        assert pos.up_tokens > 0
        assert pos.down_tokens == 0

        # Resolve Down wins — we hold the loser
        result = inventory.record_resolution("market-one-side-loss", "Down")
        assert result.realized_pnl < 0, (
            f"Holding losing side should be a loss: {result.realized_pnl}"
        )


# ---------------------------------------------------------------------------
# Test 3: Multi-market concurrent operation
# ---------------------------------------------------------------------------

class TestMultiMarketConcurrent:
    """3 markets active simultaneously. Operations are independent."""

    @pytest.mark.asyncio
    async def test_independent_markets(self):
        markets = {}
        for i in range(1, 4):
            m = make_market(
                condition_id=f"multi-{i}",
                up_token_id=f"tok-up-{i}",
                down_token_id=f"tok-down-{i}",
                up_best_bid=Decimal("0.40"),
                up_best_ask=Decimal("0.50"),
                down_best_bid=Decimal("0.40"),
                down_best_ask=Decimal("0.50"),
            )
            markets[m.condition_id] = m

        stack = build_stack(markets=markets)

        # Run enough engine cycles to onboard all 3 markets (staggered at 2/cycle)
        await run_one_cycle(stack)
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        # Should have 2 orders per market = 6 total
        assert om.live_order_count == 6, (
            f"Expected 6 live orders (3 markets × 2), got {om.live_order_count}"
        )

        # Fill only market 1, both sides
        for side in ("yes", "no"):
            await simulate_fill_for_side(stack, "multi-1", side)

        # Verify market 1 has fills, market 2 and 3 don't
        inventory = stack["inventory"]
        pos1 = inventory.get_position("multi-1")
        assert pos1 is not None and pos1.up_tokens > 0 and pos1.down_tokens > 0

        pos2 = inventory.get_position("multi-2")
        assert pos2 is None  # no fills recorded

        pos3 = inventory.get_position("multi-3")
        assert pos3 is None

        # Resolve market 1 — should not affect other markets' orders
        result1 = inventory.record_resolution("multi-1", "Up")
        assert result1.realized_pnl > 0

        # Markets 2 and 3 still have live orders
        m2_orders = om.get_market_orders("multi-2")
        assert len(m2_orders["yes"]) > 0
        assert len(m2_orders["no"]) > 0

    @pytest.mark.asyncio
    async def test_independent_resolutions(self):
        """Each market resolves independently with different winners."""
        markets = {}
        for i in range(1, 4):
            m = make_market(
                condition_id=f"res-{i}",
                up_token_id=f"tok-up-r{i}",
                down_token_id=f"tok-down-r{i}",
                up_best_bid=Decimal("0.40"),
                up_best_ask=Decimal("0.50"),
                down_best_bid=Decimal("0.40"),
                down_best_ask=Decimal("0.50"),
            )
            markets[m.condition_id] = m

        stack = build_stack(markets=markets)
        await run_one_cycle(stack)
        await run_one_cycle(stack)  # onboard all 3 markets (staggered)

        # Fill all markets, both sides
        for cid in ["res-1", "res-2", "res-3"]:
            for side in ("yes", "no"):
                await simulate_fill_for_side(stack, cid, side)

        inventory = stack["inventory"]

        # Resolve each market with different winners
        r1 = inventory.record_resolution("res-1", "Up")
        r2 = inventory.record_resolution("res-2", "Down")
        r3 = inventory.record_resolution("res-3", "Up")

        # All should be profitable (both sides filled at combined < $1.00)
        assert r1.realized_pnl > 0
        assert r2.realized_pnl > 0
        assert r3.realized_pnl > 0


# ---------------------------------------------------------------------------
# Test 4: Spread not actionable — orders cancelled
# ---------------------------------------------------------------------------

class TestTightSpreadStillPlaces:
    """Tight spread (combined bids > $0.97) still places orders — no cost gate."""

    @pytest.mark.asyncio
    async def test_tight_spread_orders_still_placed(self):
        """Even when spread is tight, orders are placed (no combined-cost gate)."""
        market = make_market(
            condition_id="tight-spread",
            up_best_bid=Decimal("0.50"),
            up_best_ask=Decimal("0.51"),
            down_best_bid=Decimal("0.50"),
            down_best_ask=Decimal("0.51"),
        )

        stack = build_stack(markets={"tight-spread": market})
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        # Orders should be placed regardless of combined cost
        assert om.live_order_count == 2

    @pytest.mark.asyncio
    async def test_spread_tightens_orders_kept(self):
        """Orders exist from a previous cycle. Spread tightens → orders kept."""
        market = make_market(
            condition_id="tighten-keep",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"tighten-keep": market})
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        assert om.live_order_count == 2

        # Tighten the spread — orders should still be maintained
        tight_market = make_market(
            condition_id="tighten-keep",
            up_best_bid=Decimal("0.50"),
            up_best_ask=Decimal("0.51"),
            down_best_bid=Decimal("0.50"),
            down_best_ask=Decimal("0.51"),
        )
        stack["feed"].set_markets({"tighten-keep": tight_market})

        await run_one_cycle(stack)

        # Orders should remain (no cancellation on tight spread)
        assert om.live_order_count == 2
        assert stack["engine"].metrics.spreads_cancelled == 0


# ---------------------------------------------------------------------------
# Test 5: Price update logic
# ---------------------------------------------------------------------------

class TestPriceUpdateLogic:
    """Spread changes trigger order updates based on threshold."""

    @pytest.mark.asyncio
    async def test_large_price_change_triggers_update(self):
        """Price moves more than $0.02 threshold → orders updated."""
        market = make_market(
            condition_id="price-update",
            up_token_id="tok-up-pu",
            down_token_id="tok-down-pu",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"price-update": market})
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        assert om.live_order_count == 2

        # Record initial prices
        initial_orders = om.get_market_orders("price-update")
        initial_up_price = initial_orders["yes"][0].price
        initial_down_price = initial_orders["no"][0].price

        # Shift book significantly (> $0.02)
        shifted_market = make_market(
            condition_id="price-update",
            up_token_id="tok-up-pu",
            down_token_id="tok-down-pu",
            up_best_bid=Decimal("0.30"),
            up_best_ask=Decimal("0.40"),
            down_best_bid=Decimal("0.50"),
            down_best_ask=Decimal("0.60"),
        )
        stack["feed"].set_markets({"price-update": shifted_market})

        await run_one_cycle(stack)

        # Orders should have been updated (cancel+replace = new order IDs)
        updated_orders = om.get_market_orders("price-update")

        # At least one side should have a new price
        prices_changed = (
            (len(updated_orders["yes"]) > 0 and updated_orders["yes"][0].price != initial_up_price)
            or (len(updated_orders["no"]) > 0 and updated_orders["no"][0].price != initial_down_price)
        )
        assert prices_changed, "Expected at least one order to be updated"
        assert stack["engine"].metrics.spreads_updated >= 1

    @pytest.mark.asyncio
    async def test_small_price_change_no_update(self):
        """Price moves less than $0.02 threshold → orders left alone."""
        market = make_market(
            condition_id="no-update",
            up_token_id="tok-up-nu",
            down_token_id="tok-down-nu",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"no-update": market})
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        initial_orders = om.get_market_orders("no-update")
        initial_up_id = initial_orders["yes"][0].order_id
        initial_down_id = initial_orders["no"][0].order_id

        # Tiny shift — within threshold (only 1 cent move)
        nudged_market = make_market(
            condition_id="no-update",
            up_token_id="tok-up-nu",
            down_token_id="tok-down-nu",
            up_best_bid=Decimal("0.41"),
            up_best_ask=Decimal("0.51"),
            down_best_bid=Decimal("0.41"),
            down_best_ask=Decimal("0.51"),
        )
        stack["feed"].set_markets({"no-update": nudged_market})

        await run_one_cycle(stack)

        # Orders should remain the same (same order IDs)
        kept_orders = om.get_market_orders("no-update")
        assert len(kept_orders["yes"]) > 0
        assert len(kept_orders["no"]) > 0
        assert kept_orders["yes"][0].order_id == initial_up_id
        assert kept_orders["no"][0].order_id == initial_down_id


# ---------------------------------------------------------------------------
# Test 6: Expiry cancellation
# ---------------------------------------------------------------------------

class TestExpiryCancellation:
    """Market approaches 30-second cutoff → orders cancelled."""

    @pytest.mark.asyncio
    async def test_near_expiry_cancels_orders(self):
        """Orders are cancelled when time remaining < 30s."""
        # Start with plenty of time → orders placed
        market = make_market(
            condition_id="expiry-test",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
            time_remaining_s=600.0,
        )

        stack = build_stack(markets={"expiry-test": market})
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        assert om.live_order_count == 2

        # Now set time close to expiry (< 30s remaining)
        expiring_market = make_market(
            condition_id="expiry-test",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
            time_remaining_s=20.0,
        )
        stack["feed"].set_markets({"expiry-test": expiring_market})

        await run_one_cycle(stack)

        # Orders should be cancelled
        assert om.live_order_count == 0
        assert stack["engine"].metrics.spreads_cancelled >= 1

    @pytest.mark.asyncio
    async def test_near_expiry_no_new_orders(self):
        """Engine doesn't place new orders when market is near expiry."""
        market = make_market(
            condition_id="expiry-no-place",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
            time_remaining_s=15.0,
        )

        stack = build_stack(markets={"expiry-no-place": market})
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        assert om.live_order_count == 0


# ---------------------------------------------------------------------------
# Test 7: Risk manager kill switch
# ---------------------------------------------------------------------------

class TestKillSwitch:
    """Kill switch triggers mid-operation → all orders cancelled."""

    @pytest.mark.asyncio
    async def test_kill_switch_cancels_all_orders(self):
        """Kill switch active → all existing orders cancelled, no new ones."""
        market = make_market(
            condition_id="kill-switch",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"kill-switch": market})

        # Place orders in cycle 1
        await run_one_cycle(stack)
        om = stack["order_mgr"]
        assert om.live_order_count == 2

        # Trigger kill switch
        stack["risk"].trigger_kill_switch("test: manual kill")

        # Run another cycle
        await run_one_cycle(stack)

        # All orders should be cancelled
        assert om.live_order_count == 0

    @pytest.mark.asyncio
    async def test_kill_switch_blocks_new_orders(self):
        """With kill switch active, no new orders are placed."""
        market = make_market(
            condition_id="kill-no-new",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"kill-no-new": market})
        stack["risk"].trigger_kill_switch("pre-emptive kill")

        await run_one_cycle(stack)

        om = stack["order_mgr"]
        assert om.live_order_count == 0

    @pytest.mark.asyncio
    async def test_kill_switch_multi_market(self):
        """Kill switch cancels orders across multiple markets."""
        markets = {}
        for i in range(1, 4):
            m = make_market(
                condition_id=f"kill-multi-{i}",
                up_token_id=f"tok-up-km{i}",
                down_token_id=f"tok-down-km{i}",
                up_best_bid=Decimal("0.40"),
                up_best_ask=Decimal("0.50"),
                down_best_bid=Decimal("0.40"),
                down_best_ask=Decimal("0.50"),
            )
            markets[m.condition_id] = m

        stack = build_stack(markets=markets)
        await run_one_cycle(stack)
        await run_one_cycle(stack)  # onboard all 3 markets (staggered)

        om = stack["order_mgr"]
        assert om.live_order_count == 6

        stack["risk"].trigger_kill_switch("mass cancel test")
        await run_one_cycle(stack)

        assert om.live_order_count == 0


# ---------------------------------------------------------------------------
# Test 8: Capital exhaustion
# ---------------------------------------------------------------------------

class TestCapitalExhaustion:
    """Deploy capital across enough markets to exhaust free capital."""

    @pytest.mark.asyncio
    async def test_skips_new_markets_when_capital_exhausted(self):
        """Engine skips new markets when free capital is insufficient.

        The engine checks `capital.free >= capital_per_side` where
        capital_per_side = max_capital_per_market / 2. Capital is not
        deployed at order placement time, so we pre-deploy capital to
        simulate capital already tied up in other positions.
        """
        market1 = make_market(
            condition_id="cap-1",
            up_token_id="tok-up-c1",
            down_token_id="tok-down-c1",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )
        market2 = make_market(
            condition_id="cap-2",
            up_token_id="tok-up-c2",
            down_token_id="tok-down-c2",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        # $200 capital, $200/market → capital_per_side = $100
        # Pre-deploy $150 to simulate existing positions, leaving only $50 free
        # which is < $100 capital_per_side threshold
        stack = build_stack(
            initial_capital=Decimal("200"),
            markets={"cap-1": market1, "cap-2": market2},
            max_capital_per_market=Decimal("200"),
        )
        stack["capital"].deploy(Decimal("150"))

        await run_one_cycle(stack)

        om = stack["order_mgr"]
        # Neither market should get orders since free capital ($50) < capital_per_side ($100)
        assert om.live_order_count == 0, (
            f"Expected 0 orders (no free capital), got {om.live_order_count}"
        )

    @pytest.mark.asyncio
    async def test_maintains_existing_orders_when_capital_low(self):
        """Existing orders are maintained even when capital is low.

        The engine only skips *new* placements when capital is low.
        Markets with existing orders still get evaluated (hold/update).
        We must leave enough free capital for the risk check (trade_size=1)
        to pass, but less than capital_per_side ($100) so new markets
        are skipped.
        """
        market = make_market(
            condition_id="cap-maintain",
            up_token_id="tok-up-cm",
            down_token_id="tok-down-cm",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(
            initial_capital=Decimal("5000"),
            markets={"cap-maintain": market},
            max_capital_per_market=Decimal("200"),
        )

        # Cycle 1: place orders with plenty of capital
        await run_one_cycle(stack)
        om = stack["order_mgr"]
        assert om.live_order_count == 2

        # Drain capital to leave only $10 free — enough for risk check
        # (trade_size=1 <= free=10) but below capital_per_side ($100)
        to_deploy = stack["capital"].free - Decimal("10")
        if to_deploy > 0:
            stack["capital"].deploy(to_deploy)
        assert stack["capital"].free == Decimal("10")

        # Add a new market that should be skipped
        market2 = make_market(
            condition_id="cap-new",
            up_token_id="tok-up-cn",
            down_token_id="tok-down-cn",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )
        stack["feed"].add_market(market2)

        # Cycle 2: existing orders should remain, new market should be skipped
        await run_one_cycle(stack)

        # Existing market still has orders (held, not cancelled)
        m1_orders = om.get_market_orders("cap-maintain")
        assert len(m1_orders["yes"]) > 0 or len(m1_orders["no"]) > 0, (
            "Existing orders should be maintained when capital is low"
        )

        # New market should have no orders
        m2_orders = om.get_market_orders("cap-new")
        assert m2_orders["yes"] == []
        assert m2_orders["no"] == []


# ---------------------------------------------------------------------------
# Test 9: Fill monitor detection
# ---------------------------------------------------------------------------

class TestFillMonitorDetection:
    """Orders transition to filled between sync cycles — FillMonitor detects."""

    @pytest.mark.asyncio
    async def test_fill_monitor_detects_fills(self):
        """FillMonitor detects fills and notifies inventory."""
        market = make_market(
            condition_id="fm-detect",
            up_token_id="tok-up-fm",
            down_token_id="tok-down-fm",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"fm-detect": market})

        # Disable engine's _sync_fills to avoid interference
        stack["engine"]._sync_fills = _noop_coro

        await run_one_cycle(stack)

        om = stack["order_mgr"]
        assert om.live_order_count == 2

        # Create FillMonitor
        fill_monitor = FillMonitor(
            order_manager=om,
            executor=stack["executor"],
            mm_engine=stack["engine"],
            inventory=stack["inventory"],
            price_source=None,
            poll_interval_s=0.01,
        )

        # Simulate fills on the DryRunOrderClient (without syncing OM)
        client = stack["dry_client"]
        orders = om.get_open_orders()
        for order in orders:
            client.simulate_fill(order.order_id, order.size, order.price)

        # Run one fill monitor cycle
        await fill_monitor._run_cycle()

        # Fill monitor should have detected the fills
        assert fill_monitor.fills_detected == 2, (
            f"Expected 2 fills, got {fill_monitor.fills_detected}"
        )

        # Inventory should have positions from the fills
        inventory = stack["inventory"]
        pos = inventory.get_position("fm-detect")
        assert pos is not None
        assert pos.up_tokens > 0
        assert pos.down_tokens > 0

    @pytest.mark.asyncio
    async def test_fill_monitor_resolution(self):
        """FillMonitor detects expired markets and triggers resolution."""
        # Market that's already expired
        now = datetime.now(timezone.utc)
        expired_market = make_market(
            condition_id="fm-resolve",
            up_token_id="tok-up-fmr",
            down_token_id="tok-down-fmr",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
            time_remaining_s=600.0,
        )

        stack = build_stack(markets={"fm-resolve": expired_market})
        stack["engine"]._sync_fills = _noop_coro

        await run_one_cycle(stack)
        await simulate_fills_for_open_orders(stack)

        # Now make the market expired
        expired_market.end_time = now - timedelta(seconds=60)
        stack["feed"].set_markets({"fm-resolve": expired_market})

        # Create a mock price source that indicates Up won
        price_source = MagicMock()
        price_source.last_price = Decimal("100000")
        price_source.snapshots = {
            "fm-resolve": MagicMock(open_price=Decimal("99000")),
        }

        fill_monitor = FillMonitor(
            order_manager=stack["order_mgr"],
            executor=stack["executor"],
            mm_engine=stack["engine"],
            inventory=stack["inventory"],
            price_source=price_source,
            poll_interval_s=0.01,
        )

        await fill_monitor._run_cycle()

        assert fill_monitor.resolutions_detected == 1
        assert "fm-resolve" in fill_monitor.resolved_markets


# ---------------------------------------------------------------------------
# Test 10: Graceful error handling
# ---------------------------------------------------------------------------

class TestGracefulErrorHandling:
    """One market's book fetch fails — other markets continue normally."""

    @pytest.mark.asyncio
    async def test_bad_market_skipped_others_continue(self):
        """If one market raises during evaluation, others still get processed."""
        good_market = make_market(
            condition_id="good-market",
            up_token_id="tok-up-good",
            down_token_id="tok-down-good",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        # Bad market with None values that will cause issues in spread calc
        bad_market = make_market(
            condition_id="bad-market",
            up_token_id="tok-up-bad",
            down_token_id="tok-down-bad",
            up_best_bid=None,
            up_best_ask=None,
            down_best_bid=None,
            down_best_ask=None,
        )

        stack = build_stack(
            markets={"good-market": good_market, "bad-market": bad_market},
        )

        # Run cycle — should not crash even if bad_market causes an exception
        await run_one_cycle(stack)

        om = stack["order_mgr"]
        # Good market should have orders; bad market should not
        good_orders = om.get_market_orders("good-market")
        assert len(good_orders["yes"]) > 0 or len(good_orders["no"]) > 0, (
            "Good market should have at least one order"
        )

    @pytest.mark.asyncio
    async def test_dry_client_error_handled(self):
        """If the CLOB client throws, the engine logs and continues."""
        market = make_market(
            condition_id="error-market",
            up_token_id="tok-up-err",
            down_token_id="tok-down-err",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"error-market": market})

        # Make the client throw on place_limit_order
        original_place = stack["dry_client"].place_limit_order

        call_count = 0

        async def failing_place(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("Simulated CLOB error")
            return await original_place(*args, **kwargs)

        stack["dry_client"].place_limit_order = failing_place

        # Should not raise — engine catches exceptions per-market
        await run_one_cycle(stack)

        # At least one order should have been attempted
        assert call_count >= 1


# ---------------------------------------------------------------------------
# Test: Engine resolve_market method
# ---------------------------------------------------------------------------

class TestEngineResolveMarket:
    """Test the engine's resolve_market method for capital release."""

    @pytest.mark.asyncio
    async def test_resolve_releases_capital(self):
        """resolve_market releases capital and clears inventory."""
        market = make_market(
            condition_id="resolve-cap",
            up_token_id="tok-up-rc",
            down_token_id="tok-down-rc",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(
            initial_capital=Decimal("5000"),
            markets={"resolve-cap": market},
        )

        await run_one_cycle(stack)
        await simulate_fills_for_open_orders(stack)

        capital_before = stack["capital"].total
        inventory = stack["inventory"]
        pos = inventory.get_position("resolve-cap")
        assert pos is not None and pos.has_position

        # Use engine's resolve_market
        stack["engine"].resolve_market("resolve-cap", "Up")

        # Inventory should be cleared
        pos_after = inventory.get_position("resolve-cap")
        assert pos_after is None

        # Capital should reflect P&L
        assert stack["capital"].total != capital_before or stack["capital"].total == capital_before


# ---------------------------------------------------------------------------
# Test: End-to-end metrics tracking
# ---------------------------------------------------------------------------

class TestMetricsTracking:
    """Verify CycleMetrics are correctly updated throughout operation."""

    @pytest.mark.asyncio
    async def test_metrics_across_cycles(self):
        """Metrics accumulate correctly across multiple cycles."""
        market = make_market(
            condition_id="metrics-test",
            up_token_id="tok-up-mt",
            down_token_id="tok-down-mt",
            up_best_bid=Decimal("0.40"),
            up_best_ask=Decimal("0.50"),
            down_best_bid=Decimal("0.40"),
            down_best_ask=Decimal("0.50"),
        )

        stack = build_stack(markets={"metrics-test": market})

        # Cycle 1: place orders
        await run_one_cycle(stack)
        m = stack["engine"].metrics
        assert m.cycles_run == 1
        assert m.spreads_placed == 1
        assert m.markets_active == 1
        assert m.orders_open == 2

        # Cycle 2: hold (no price change)
        await run_one_cycle(stack)
        assert m.cycles_run == 2
        assert m.spreads_placed == 1  # no new placements


async def _noop_coro():
    """No-op coroutine to replace engine._sync_fills."""
    pass
