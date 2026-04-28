"""
Tests for the spread calculator.

Tests pure pricing logic: independent per-side bid computation, immediate arb
detection, edge cases (empty books, near-certain outcomes, tight spreads),
and maker rebate calculations.
"""

import os
import sys
import unittest
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.engine.spread import (
    BookSide,
    SpreadQuote,
    compute_spread_quote,
    _compute_side_bid,
    _round_to_tick,
    _clamp,
    _maker_rebate,
    _taker_fee,
    TICK_SIZE,
    RESOLUTION_PAYOUT,
)


def _book(bid=None, bid_size=None, ask=None, ask_size=None) -> BookSide:
    """Shorthand to build a BookSide."""
    return BookSide(
        best_bid=Decimal(str(bid)) if bid is not None else None,
        best_bid_size=Decimal(str(bid_size)) if bid_size is not None else None,
        best_ask=Decimal(str(ask)) if ask is not None else None,
        best_ask_size=Decimal(str(ask_size)) if ask_size is not None else None,
    )


# Default kwargs for most tests — override as needed
DEFAULT_KWARGS = dict(
    target_spread=Decimal("0.97"),
    bid_offset=Decimal("0.01"),
    maker_rebate_bps=Decimal("10"),
    taker_fee_bps=Decimal("10"),
    min_bid=Decimal("0.05"),
    max_bid=Decimal("0.95"),
    min_time_remaining=Decimal("30"),
)


class TestRoundToTick(unittest.TestCase):

    def test_exact_tick(self):
        self.assertEqual(_round_to_tick(Decimal("0.50")), Decimal("0.50"))

    def test_rounds_half_up(self):
        self.assertEqual(_round_to_tick(Decimal("0.505")), Decimal("0.51"))

    def test_rounds_down(self):
        self.assertEqual(_round_to_tick(Decimal("0.504")), Decimal("0.50"))

    def test_small_value(self):
        self.assertEqual(_round_to_tick(Decimal("0.001")), Decimal("0.00"))

    def test_one_cent(self):
        self.assertEqual(_round_to_tick(Decimal("0.01")), Decimal("0.01"))


class TestClamp(unittest.TestCase):

    def test_within_range(self):
        self.assertEqual(_clamp(Decimal("0.50"), Decimal("0.01"), Decimal("0.95")), Decimal("0.50"))

    def test_below_min(self):
        self.assertEqual(_clamp(Decimal("0.001"), Decimal("0.01"), Decimal("0.95")), Decimal("0.01"))

    def test_above_max(self):
        self.assertEqual(_clamp(Decimal("0.99"), Decimal("0.01"), Decimal("0.95")), Decimal("0.95"))


class TestFeeCalculations(unittest.TestCase):

    def test_maker_rebate_at_50_cents(self):
        # 0.50 * 10 / 10000 = 0.0005
        rebate = _maker_rebate(Decimal("0.50"), Decimal("10"))
        self.assertEqual(rebate, Decimal("0.0005"))

    def test_taker_fee_at_50_cents(self):
        fee = _taker_fee(Decimal("0.50"), Decimal("10"))
        self.assertEqual(fee, Decimal("0.0005"))

    def test_maker_rebate_at_zero(self):
        self.assertEqual(_maker_rebate(Decimal("0"), Decimal("10")), Decimal("0"))

    def test_taker_fee_at_95_cents(self):
        # 0.95 * 10 / 10000 = 0.00095
        fee = _taker_fee(Decimal("0.95"), Decimal("10"))
        self.assertEqual(fee, Decimal("0.00095"))


class TestComputeSideBid(unittest.TestCase):

    def test_bid_above_best_bid(self):
        book = _book(bid=0.45, bid_size=100)
        bid = _compute_side_bid(book, Decimal("0.01"), Decimal("0.01"), Decimal("0.95"))
        self.assertEqual(bid, Decimal("0.46"))

    def test_bid_from_ask_when_no_bids(self):
        book = _book(ask=0.50, ask_size=100)
        bid = _compute_side_bid(book, Decimal("0.01"), Decimal("0.01"), Decimal("0.95"))
        # ask - 2*offset = 0.50 - 0.02 = 0.48
        self.assertEqual(bid, Decimal("0.48"))

    def test_empty_book_uses_minimum(self):
        book = _book()
        bid = _compute_side_bid(book, Decimal("0.01"), Decimal("0.01"), Decimal("0.95"))
        self.assertEqual(bid, Decimal("0.01"))

    def test_bid_clamped_to_max(self):
        book = _book(bid=0.95, bid_size=100)
        bid = _compute_side_bid(book, Decimal("0.01"), Decimal("0.01"), Decimal("0.95"))
        self.assertEqual(bid, Decimal("0.95"))

    def test_bid_clamped_to_min(self):
        book = _book(bid=0.001, bid_size=100)
        bid = _compute_side_bid(book, Decimal("0.01"), Decimal("0.01"), Decimal("0.95"))
        # 0.001 + 0.01 = 0.011 → rounds to 0.01
        self.assertEqual(bid, Decimal("0.01"))


class TestBasicSpreadQuote(unittest.TestCase):
    """Test normal market conditions with both sides having liquidity."""

    def test_balanced_market_wide_spread(self):
        """Both sides at ~$0.40 bid → combined $0.82 < $0.97 → actionable."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertTrue(q.actionable)
        # up_bid=0.41, down_bid=0.41 → combined=0.82
        self.assertEqual(q.up_bid_price, Decimal("0.41"))
        self.assertEqual(q.down_bid_price, Decimal("0.41"))
        self.assertEqual(q.combined_cost, Decimal("0.82"))
        self.assertEqual(q.guaranteed_profit, Decimal("0.18"))
        self.assertLess(q.profit_with_rebates, q.guaranteed_profit)
        self.assertEqual(q.reason, "ok")

    def test_tight_spread_still_actionable(self):
        """Both sides at ~$0.49 bid → combined $1.00 — actionable (no combined-cost gate)."""
        up = _book(bid=0.49, bid_size=100, ask=0.51, ask_size=100)
        down = _book(bid=0.49, bid_size=100, ask=0.51, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # Bids: 0.50 + 0.50 = 1.00 — no scaling, actionable
        self.assertTrue(q.actionable)
        self.assertEqual(q.up_bid_price, Decimal("0.50"))
        self.assertEqual(q.down_bid_price, Decimal("0.50"))
        self.assertEqual(q.combined_cost, Decimal("1.00"))

    def test_asymmetric_market(self):
        """Up heavily favored: Up bid=0.80, Down bid=0.10."""
        up = _book(bid=0.80, bid_size=100, ask=0.85, ask_size=100)
        down = _book(bid=0.10, bid_size=100, ask=0.15, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # up_bid=0.81, down_bid=0.11 → combined=0.92 < 0.97 → actionable
        self.assertTrue(q.actionable)
        self.assertEqual(q.combined_cost, Decimal("0.92"))

    def test_combined_exactly_at_target(self):
        """Combined cost exactly $0.97 → actionable."""
        up = _book(bid=0.52, bid_size=100, ask=0.55, ask_size=100)
        down = _book(bid=0.43, bid_size=100, ask=0.46, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # up_bid=0.53, down_bid=0.44 → combined=0.97 → exactly at target
        self.assertTrue(q.actionable)
        self.assertEqual(q.combined_cost, Decimal("0.97"))
        self.assertEqual(q.guaranteed_profit, Decimal("0.03"))


class TestImmediateArb(unittest.TestCase):
    """Test detection of immediate arb opportunities (lifting both asks)."""

    def test_arb_detected(self):
        """Both asks at $0.05 → combined $0.10, after Kalshi taker fees still very profitable."""
        up = _book(bid=0.03, bid_size=100, ask=0.05, ask_size=100)
        down = _book(bid=0.03, bid_size=100, ask=0.05, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # combined asks = 0.10, Kalshi taker fee per side = 1.0*0.05*0.95 = 0.0475
        # total cost = 0.10 + 2*0.0475 = 0.195, profit = 1.00 - 0.195 = 0.805
        self.assertTrue(q.immediate_arb)
        self.assertIsNotNone(q.immediate_arb_profit)
        self.assertGreater(q.immediate_arb_profit, Decimal("0"))

    def test_no_arb_when_asks_too_high(self):
        """Combined asks = $1.02 → no arb."""
        up = _book(bid=0.50, bid_size=100, ask=0.52, ask_size=100)
        down = _book(bid=0.48, bid_size=100, ask=0.50, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertFalse(q.immediate_arb)
        self.assertIsNone(q.immediate_arb_profit)

    def test_arb_marginal(self):
        """Combined asks = $0.58 → after Kalshi taker fees (fee_multiplier=1.0), small arb."""
        up = _book(bid=0.27, bid_size=100, ask=0.29, ask_size=100)
        down = _book(bid=0.27, bid_size=100, ask=0.29, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # combined_asks = 0.58, Kalshi taker fee per side = 1.0*0.29*0.71 = 0.2059
        # total_cost = 0.58 + 2*0.2059 = 0.9918 < 1.00 → arb exists (barely)
        self.assertTrue(q.immediate_arb)
        self.assertGreater(q.immediate_arb_profit, Decimal("0"))
        self.assertLess(q.immediate_arb_profit, Decimal("0.02"))


class TestTimeRemaining(unittest.TestCase):

    def test_too_little_time_not_actionable(self):
        """Less than min_time_remaining → not actionable."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("15"), **DEFAULT_KWARGS)

        self.assertFalse(q.actionable)
        self.assertIn("time_remaining", q.reason)

    def test_exactly_at_min_time_not_actionable(self):
        """Exactly at min_time_remaining → not actionable (strict <)."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("29"), **DEFAULT_KWARGS)

        self.assertFalse(q.actionable)

    def test_just_above_min_time_actionable(self):
        """Just above min_time_remaining → actionable if spread ok."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("31"), **DEFAULT_KWARGS)

        self.assertTrue(q.actionable)

    def test_arb_still_detected_when_time_low(self):
        """Even when time is too low for limit orders, immediate arb is still flagged."""
        up = _book(bid=0.03, bid_size=100, ask=0.05, ask_size=100)
        down = _book(bid=0.03, bid_size=100, ask=0.05, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("5"), **DEFAULT_KWARGS)

        self.assertFalse(q.actionable)
        self.assertTrue(q.immediate_arb)


class TestEmptyBooks(unittest.TestCase):

    def test_both_sides_empty(self):
        """Completely empty books → min bids ($0.05), actionable."""
        up = _book()
        down = _book()
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertEqual(q.up_bid_price, Decimal("0.05"))
        self.assertEqual(q.down_bid_price, Decimal("0.05"))
        self.assertTrue(q.actionable)
        self.assertEqual(q.combined_cost, Decimal("0.10"))

    def test_one_side_empty(self):
        """One side has a book, other empty → still computes."""
        up = _book(bid=0.60, bid_size=100, ask=0.65, ask_size=100)
        down = _book()
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertEqual(q.up_bid_price, Decimal("0.61"))
        self.assertEqual(q.down_bid_price, Decimal("0.05"))
        self.assertTrue(q.actionable)

    def test_no_arb_when_one_side_empty(self):
        """Can't detect arb if one side has no ask."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book()
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertFalse(q.immediate_arb)

    def test_asks_only_no_bids(self):
        """Books have asks but no bids → derive bids from asks."""
        up = _book(ask=0.50, ask_size=100)
        down = _book(ask=0.50, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # up_bid = 0.50 - 0.02 = 0.48, down_bid = 0.48 → combined = 0.96 < 0.97
        self.assertEqual(q.up_bid_price, Decimal("0.48"))
        self.assertEqual(q.down_bid_price, Decimal("0.48"))
        self.assertTrue(q.actionable)


class TestNearCertainOutcome(unittest.TestCase):
    """One side near $0.99 (outcome near certain)."""

    def test_one_side_near_certain(self):
        """Up at $0.95, Down at $0.02 → bids placed independently, no scaling."""
        up = _book(bid=0.95, bid_size=100, ask=0.98, ask_size=100)
        down = _book(bid=0.02, bid_size=100, ask=0.05, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # up_bid = 0.95 + 0.01 = 0.96, clamped to max 0.95
        # down_bid = 0.02 + 0.01 = 0.03, clamped to min 0.05
        self.assertEqual(q.up_bid_price, Decimal("0.95"))
        self.assertEqual(q.down_bid_price, Decimal("0.05"))
        self.assertTrue(q.actionable)

    def test_both_sides_extreme(self):
        """Up at $0.99, Down at $0.01 → market nearly resolved, still computable."""
        up = _book(bid=0.95, bid_size=10, ask=0.99, ask_size=10)
        down = _book(bid=0.01, bid_size=10, ask=0.03, ask_size=10)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertEqual(q.up_bid_price, Decimal("0.95"))
        # down_bid = 0.01 + 0.01 = 0.02, clamped to min 0.05
        self.assertEqual(q.down_bid_price, Decimal("0.05"))
        self.assertTrue(q.actionable)


class TestNoScaling(unittest.TestCase):
    """Verify bids are NOT scaled down when combined exceeds target."""

    def test_bids_not_scaled_when_combined_high(self):
        """Bids at 0.55 + 0.55 = 1.10 — bids stay at raw values, no scaling."""
        up = _book(bid=0.54, bid_size=100, ask=0.58, ask_size=100)
        down = _book(bid=0.54, bid_size=100, ask=0.58, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertEqual(q.up_bid_price, Decimal("0.55"))
        self.assertEqual(q.down_bid_price, Decimal("0.55"))
        self.assertEqual(q.combined_cost, Decimal("1.10"))
        self.assertTrue(q.actionable)

    def test_asymmetric_bids_not_scaled(self):
        """Unequal bids with combined > 1.00 — placed as-is."""
        up = _book(bid=0.70, bid_size=100, ask=0.75, ask_size=100)
        down = _book(bid=0.30, bid_size=100, ask=0.35, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # raw: 0.71 + 0.31 = 1.02 — no scaling
        self.assertEqual(q.up_bid_price, Decimal("0.71"))
        self.assertEqual(q.down_bid_price, Decimal("0.31"))
        self.assertEqual(q.combined_cost, Decimal("1.02"))
        self.assertTrue(q.actionable)
        self.assertGreater(q.up_bid_price, q.down_bid_price)


class TestMakerRebates(unittest.TestCase):

    def test_rebates_increase_profit(self):
        """On Kalshi, makers pay fees so profit_with_rebates < guaranteed_profit."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertLess(q.profit_with_rebates, q.guaranteed_profit)

    def test_rebate_amount(self):
        """Verify Kalshi maker fee math: fee = fee_multiplier * 0.25 * price * (1-price) per side."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        # Kalshi maker fee per side = fee_multiplier * 0.25 * price * (1 - price)
        from config.settings import KALSHI_FEE_MULTIPLIER, KALSHI_MAKER_FEE_FRACTION
        ONE = Decimal("1")
        up_fee = KALSHI_FEE_MULTIPLIER * KALSHI_MAKER_FEE_FRACTION * q.up_bid_price * (ONE - q.up_bid_price)
        down_fee = KALSHI_FEE_MULTIPLIER * KALSHI_MAKER_FEE_FRACTION * q.down_bid_price * (ONE - q.down_bid_price)
        expected_fee = up_fee + down_fee
        # Fees reduce profit: guaranteed_profit - profit_with_rebates == expected_fee
        self.assertEqual(
            q.guaranteed_profit - q.profit_with_rebates,
            expected_fee,
        )

    def test_zero_rebate_at_extreme_prices(self):
        """Rebate is zero when bid price = 0 because price*(1-price)=0 at extremes."""
        up = _book()
        down = _book()
        # Force bids to 0 by setting both min and max to 0
        kwargs = {**DEFAULT_KWARGS, "min_bid": Decimal("0"), "max_bid": Decimal("0")}
        q = compute_spread_quote(up, down, Decimal("300"), **kwargs)

        # price*(1-price) = 0*(1-0) = 0 → rebate = 0 → profit_with_rebates == guaranteed_profit
        self.assertEqual(q.profit_with_rebates, q.guaranteed_profit)


class TestCustomTargetSpread(unittest.TestCase):
    """target_spread is no longer a placement gate — verify bids are unaffected."""

    def test_tight_target_does_not_reduce_bids(self):
        """With target_spread=0.90, bids are still computed from book data."""
        up = _book(bid=0.44, bid_size=100, ask=0.48, ask_size=100)
        down = _book(bid=0.44, bid_size=100, ask=0.48, ask_size=100)
        kwargs = {**DEFAULT_KWARGS, "target_spread": Decimal("0.90")}
        q = compute_spread_quote(up, down, Decimal("300"), **kwargs)

        # 0.45 + 0.45 = 0.90 — bids not affected by target
        self.assertTrue(q.actionable)
        self.assertEqual(q.up_bid_price, Decimal("0.45"))
        self.assertEqual(q.down_bid_price, Decimal("0.45"))

    def test_bids_identical_regardless_of_target(self):
        """Bids are the same whether target is tight or loose."""
        up = _book(bid=0.49, bid_size=100, ask=0.51, ask_size=100)
        down = _book(bid=0.49, bid_size=100, ask=0.51, ask_size=100)

        q_tight = compute_spread_quote(up, down, Decimal("300"),
                                       **{**DEFAULT_KWARGS, "target_spread": Decimal("0.90")})
        q_loose = compute_spread_quote(up, down, Decimal("300"),
                                       **{**DEFAULT_KWARGS, "target_spread": Decimal("0.99")})

        self.assertEqual(q_tight.up_bid_price, q_loose.up_bid_price)
        self.assertEqual(q_tight.down_bid_price, q_loose.down_bid_price)
        self.assertTrue(q_tight.actionable)
        self.assertTrue(q_loose.actionable)


class TestSpreadQuoteDataclass(unittest.TestCase):

    def test_frozen(self):
        """SpreadQuote is immutable."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        with self.assertRaises(AttributeError):
            q.up_bid_price = Decimal("0.99")

    def test_all_fields_present(self):
        """SpreadQuote has all expected fields."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertIsInstance(q.up_bid_price, Decimal)
        self.assertIsInstance(q.down_bid_price, Decimal)
        self.assertIsInstance(q.combined_cost, Decimal)
        self.assertIsInstance(q.guaranteed_profit, Decimal)
        self.assertIsInstance(q.profit_with_rebates, Decimal)
        self.assertIsInstance(q.actionable, bool)
        self.assertIsInstance(q.immediate_arb, bool)
        self.assertIsInstance(q.reason, str)


class TestBidPriceBounds(unittest.TestCase):

    def test_bid_never_below_min(self):
        """Even with empty books, bids are >= min_bid."""
        up = _book()
        down = _book()
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)
        self.assertGreaterEqual(q.up_bid_price, Decimal("0.05"))
        self.assertGreaterEqual(q.down_bid_price, Decimal("0.05"))

    def test_bid_never_above_max(self):
        """Even with very high best bids, our bid <= max_bid."""
        up = _book(bid=0.99, bid_size=100)
        down = _book(bid=0.99, bid_size=100)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)
        self.assertLessEqual(q.up_bid_price, Decimal("0.95"))
        self.assertLessEqual(q.down_bid_price, Decimal("0.95"))

    def test_custom_bounds(self):
        """Custom min/max respected."""
        up = _book(bid=0.05, bid_size=100)
        down = _book(bid=0.05, bid_size=100)
        kwargs = {**DEFAULT_KWARGS, "min_bid": Decimal("0.10"), "max_bid": Decimal("0.50")}
        q = compute_spread_quote(up, down, Decimal("300"), **kwargs)
        self.assertGreaterEqual(q.up_bid_price, Decimal("0.10"))
        self.assertLessEqual(q.up_bid_price, Decimal("0.50"))


class TestBothSidesNear50(unittest.TestCase):
    """Maximum spread opportunity when market is perfectly balanced."""

    def test_balanced_market(self):
        """Both sides at $0.48 bid → 0.49+0.49=0.98 — no scaling, actionable."""
        up = _book(bid=0.48, bid_size=200, ask=0.52, ask_size=200)
        down = _book(bid=0.48, bid_size=200, ask=0.52, ask_size=200)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertEqual(q.up_bid_price, Decimal("0.49"))
        self.assertEqual(q.down_bid_price, Decimal("0.49"))
        self.assertEqual(q.combined_cost, Decimal("0.98"))
        self.assertTrue(q.actionable)

    def test_balanced_with_wide_spread_in_book(self):
        """Bids at 0.40, asks at 0.60 → plenty of room."""
        up = _book(bid=0.40, bid_size=200, ask=0.60, ask_size=200)
        down = _book(bid=0.40, bid_size=200, ask=0.60, ask_size=200)
        q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)

        self.assertTrue(q.actionable)
        self.assertEqual(q.up_bid_price, Decimal("0.41"))
        self.assertEqual(q.down_bid_price, Decimal("0.41"))
        self.assertEqual(q.combined_cost, Decimal("0.82"))
        self.assertEqual(q.guaranteed_profit, Decimal("0.18"))


class TestBidOffset(unittest.TestCase):

    def test_larger_offset(self):
        """Larger offset → more aggressive bids."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)

        kwargs_small = {**DEFAULT_KWARGS, "bid_offset": Decimal("0.01")}
        kwargs_large = {**DEFAULT_KWARGS, "bid_offset": Decimal("0.03")}

        q_small = compute_spread_quote(up, down, Decimal("300"), **kwargs_small)
        q_large = compute_spread_quote(up, down, Decimal("300"), **kwargs_large)

        self.assertGreater(q_large.up_bid_price, q_small.up_bid_price)
        self.assertGreater(q_large.combined_cost, q_small.combined_cost)

    def test_zero_offset(self):
        """Zero offset → bid at exactly the best bid."""
        up = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        down = _book(bid=0.40, bid_size=100, ask=0.45, ask_size=100)
        kwargs = {**DEFAULT_KWARGS, "bid_offset": Decimal("0")}
        q = compute_spread_quote(up, down, Decimal("300"), **kwargs)

        self.assertEqual(q.up_bid_price, Decimal("0.40"))
        self.assertEqual(q.down_bid_price, Decimal("0.40"))


class TestGuaranteedProfitMath(unittest.TestCase):

    def test_profit_is_one_minus_cost(self):
        """guaranteed_profit = $1.00 - combined_cost for all cases."""
        for up_bid_val, down_bid_val in [
            (Decimal("0.30"), Decimal("0.30")),
            (Decimal("0.10"), Decimal("0.50")),
            (Decimal("0.05"), Decimal("0.05")),
        ]:
            up = _book(bid=up_bid_val, bid_size=100, ask=up_bid_val + Decimal("0.05"), ask_size=100)
            down = _book(bid=down_bid_val, bid_size=100, ask=down_bid_val + Decimal("0.05"), ask_size=100)
            q = compute_spread_quote(up, down, Decimal("300"), **DEFAULT_KWARGS)
            self.assertEqual(
                q.guaranteed_profit,
                RESOLUTION_PAYOUT - q.combined_cost,
                f"Failed for bids ({up_bid_val}, {down_bid_val})",
            )


if __name__ == "__main__":
    unittest.main()
