"""
Tests for InventoryTracker — per-market contract inventory and P&L computation.

Covers:
- Single-side fills (Yes only, No only)
- Both-side fills (matched pairs)
- Partial fills building up over time
- Resolution on winning and losing sides
- Matched vs unmatched contract math
- Guaranteed profit and directional exposure
- Best/worst case P&L scenarios
- Maker fee inclusion in P&L
- Aggregate exposure across multiple markets
- Edge cases: zero positions, resolution with no fills, clear_resolved
- Cost basis and average price tracking
"""

import sys
import os
import pytest
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.engine.inventory import (
    InventoryTracker,
    MarketPosition,
    TotalExposure,
    ResolutionResult,
    ZERO,
    ONE,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MKT_A = "0xaaa"
MKT_B = "0xbbb"
MKT_C = "0xccc"

# Kalshi maker fee formula: fee_multiplier * 0.25 * price * (1 - price) * qty
KALSHI_FEE_MULTIPLIER = Decimal("1.0")
KALSHI_MAKER_FEE_FRACTION = Decimal("0.25")


def _expected_fee(price, qty):
    """Compute expected Kalshi maker fee."""
    p = Decimal(str(price)) if not isinstance(price, Decimal) else price
    q = Decimal(str(qty)) if not isinstance(qty, Decimal) else qty
    return KALSHI_FEE_MULTIPLIER * KALSHI_MAKER_FEE_FRACTION * p * (ONE - p) * q


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tracker():
    return InventoryTracker()


# ---------------------------------------------------------------------------
# MarketPosition computed properties
# ---------------------------------------------------------------------------

class TestMarketPositionProperties:
    def test_empty_position(self):
        pos = MarketPosition(market_id=MKT_A)
        assert pos.total_cost == ZERO
        assert pos.total_rebates == ZERO
        assert pos.net_cost == ZERO
        assert pos.avg_up_price == ZERO
        assert pos.avg_down_price == ZERO
        assert pos.matched_tokens == ZERO
        assert pos.guaranteed_payout == ZERO
        assert pos.guaranteed_profit == ZERO
        assert pos.unmatched_up == ZERO
        assert pos.unmatched_down == ZERO
        assert pos.directional_exposure == ZERO
        assert pos.best_case_profit == ZERO
        assert pos.worst_case_profit == ZERO
        assert pos.has_position is False

    def test_up_only_position(self):
        pos = MarketPosition(
            market_id=MKT_A,
            yes_contracts=Decimal("100"),
            yes_cost_basis=Decimal("45"),  # avg price 0.45
        )
        assert pos.avg_up_price == Decimal("0.45")
        assert pos.avg_down_price == ZERO
        assert pos.matched_tokens == ZERO
        assert pos.guaranteed_payout == ZERO
        assert pos.unmatched_up == Decimal("100")
        assert pos.unmatched_down == ZERO
        assert pos.directional_exposure == Decimal("45")
        assert pos.has_position is True

    def test_down_only_position(self):
        pos = MarketPosition(
            market_id=MKT_A,
            no_contracts=Decimal("50"),
            no_cost_basis=Decimal("30"),  # avg price 0.60
        )
        assert pos.avg_down_price == Decimal("0.60")
        assert pos.unmatched_down == Decimal("50")
        assert pos.directional_exposure == Decimal("30")

    def test_perfectly_matched(self):
        pos = MarketPosition(
            market_id=MKT_A,
            yes_contracts=Decimal("100"),
            no_contracts=Decimal("100"),
            yes_cost_basis=Decimal("45"),
            no_cost_basis=Decimal("50"),
        )
        assert pos.matched_tokens == Decimal("100")
        assert pos.guaranteed_payout == Decimal("100")
        assert pos.unmatched_up == ZERO
        assert pos.unmatched_down == ZERO
        assert pos.directional_exposure == ZERO
        # Guaranteed profit = 100 - 45 - 50 - 0 fees = 5
        assert pos.guaranteed_profit == Decimal("5")
        # Best and worst are the same when perfectly matched
        assert pos.best_case_profit == Decimal("5")
        assert pos.worst_case_profit == Decimal("5")

    def test_partially_matched_up_heavy(self):
        """More Up tokens than Down — unmatched Up exposure."""
        pos = MarketPosition(
            market_id=MKT_A,
            yes_contracts=Decimal("150"),
            no_contracts=Decimal("100"),
            yes_cost_basis=Decimal("67.50"),  # avg 0.45
            no_cost_basis=Decimal("50"),    # avg 0.50
        )
        assert pos.matched_tokens == Decimal("100")
        assert pos.unmatched_up == Decimal("50")
        assert pos.unmatched_down == ZERO
        # Directional exposure: 50 unmatched * 0.45 avg = 22.50
        assert pos.directional_exposure == Decimal("22.50")
        # Guaranteed payout from matched: 100 * $1 = $100
        # Cost of matched up: 67.50 * (100/150) = 45
        # Cost of matched down: 50 * (100/100) = 50
        # Guaranteed profit: 100 - 45 - 50 - 0 fees = 5
        assert pos.guaranteed_profit == Decimal("5")

    def test_partially_matched_down_heavy(self):
        """More Down tokens than Up — unmatched Down exposure."""
        pos = MarketPosition(
            market_id=MKT_A,
            yes_contracts=Decimal("80"),
            no_contracts=Decimal("120"),
            yes_cost_basis=Decimal("36"),   # avg 0.45
            no_cost_basis=Decimal("60"), # avg 0.50
        )
        assert pos.matched_tokens == Decimal("80")
        assert pos.unmatched_up == ZERO
        assert pos.unmatched_down == Decimal("40")
        assert pos.directional_exposure == Decimal("20")  # 40 * 0.50

    def test_best_worst_case_with_unmatched(self):
        """Unmatched tokens create divergence between best and worst case."""
        pos = MarketPosition(
            market_id=MKT_A,
            yes_contracts=Decimal("100"),
            no_contracts=Decimal("60"),
            yes_cost_basis=Decimal("45"),
            no_cost_basis=Decimal("30"),
        )
        total_cost = Decimal("75")
        # Best case: Up wins, all 100 up tokens pay $1 = $100
        # Best case profit: $100 - $75 - $0 fees = $25
        assert pos.best_case_profit == Decimal("25")
        # Worst case: Down wins, only 60 matched pay $1 = $60
        # Worst case profit: $60 - $75 - $0 fees = -$15
        assert pos.worst_case_profit == Decimal("-15")

    def test_fees_included_in_profit(self):
        """Fees reduce guaranteed profit."""
        yes_fee = Decimal("0.024")
        no_fee = Decimal("0.024")
        pos = MarketPosition(
            market_id=MKT_A,
            yes_contracts=Decimal("100"),
            no_contracts=Decimal("100"),
            yes_cost_basis=Decimal("48"),
            no_cost_basis=Decimal("48"),
            yes_fees=yes_fee,
            no_fees=no_fee,
        )
        total_fees = yes_fee + no_fee  # 0.048
        # Guaranteed profit: 100 - 48 - 48 - 0.048 = 3.952
        assert pos.guaranteed_profit == Decimal("100") - Decimal("96") - total_fees
        assert pos.total_fees == total_fees
        # total_rebates is legacy: -total_fees
        assert pos.total_rebates == -total_fees
        # net_cost = total_cost + total_fees
        assert pos.net_cost == Decimal("96") + total_fees


# ---------------------------------------------------------------------------
# Fill recording
# ---------------------------------------------------------------------------

class TestRecordFill:
    def test_single_up_fill(self, tracker):
        pos = tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        assert pos.up_tokens == Decimal("100")
        assert pos.up_cost_basis == Decimal("45")
        assert pos.yes_fees == _expected_fee("0.45", "100")
        assert pos.down_tokens == ZERO

    def test_single_down_fill(self, tracker):
        pos = tracker.record_fill(MKT_A, "Down", Decimal("80"), Decimal("0.50"))
        assert pos.down_tokens == Decimal("80")
        assert pos.down_cost_basis == Decimal("40")
        assert pos.no_fees == _expected_fee("0.50", "80")

    def test_both_sides_fill(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        pos = tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.50"))
        assert pos.up_tokens == Decimal("100")
        assert pos.down_tokens == Decimal("100")
        assert pos.total_cost == Decimal("95")
        assert pos.matched_tokens == Decimal("100")

    def test_multiple_partial_fills_same_side(self, tracker):
        """Build up a position over multiple fills at different prices."""
        tracker.record_fill(MKT_A, "Up", Decimal("40"), Decimal("0.42"))
        tracker.record_fill(MKT_A, "Up", Decimal("30"), Decimal("0.45"))
        pos = tracker.record_fill(MKT_A, "Up", Decimal("30"), Decimal("0.48"))
        assert pos.up_tokens == Decimal("100")
        expected_cost = (Decimal("40") * Decimal("0.42")
                        + Decimal("30") * Decimal("0.45")
                        + Decimal("30") * Decimal("0.48"))
        assert pos.up_cost_basis == expected_cost
        assert pos.avg_up_price == expected_cost / Decimal("100")

    def test_multiple_fills_both_sides_interleaved(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("50"), Decimal("0.45"))
        tracker.record_fill(MKT_A, "Down", Decimal("30"), Decimal("0.50"))
        tracker.record_fill(MKT_A, "Up", Decimal("50"), Decimal("0.46"))
        pos = tracker.record_fill(MKT_A, "Down", Decimal("70"), Decimal("0.51"))
        assert pos.up_tokens == Decimal("100")
        assert pos.down_tokens == Decimal("100")
        assert pos.matched_tokens == Decimal("100")

    def test_fill_invalid_side(self, tracker):
        with pytest.raises(ValueError, match="side must be"):
            tracker.record_fill(MKT_A, "Yes", Decimal("10"), Decimal("0.50"))

    def test_fill_zero_quantity(self, tracker):
        with pytest.raises(ValueError, match="quantity must be positive"):
            tracker.record_fill(MKT_A, "Up", Decimal("0"), Decimal("0.50"))

    def test_fill_negative_quantity(self, tracker):
        with pytest.raises(ValueError, match="quantity must be positive"):
            tracker.record_fill(MKT_A, "Up", Decimal("-10"), Decimal("0.50"))

    def test_fill_negative_price(self, tracker):
        with pytest.raises(ValueError, match="price must be non-negative"):
            tracker.record_fill(MKT_A, "Up", Decimal("10"), Decimal("-0.01"))

    def test_fill_zero_price_allowed(self, tracker):
        """Edge case: free tokens (price 0) should be valid."""
        pos = tracker.record_fill(MKT_A, "Up", Decimal("10"), Decimal("0"))
        assert pos.up_tokens == Decimal("10")
        assert pos.up_cost_basis == ZERO

    def test_fee_calculation(self, tracker):
        pos = tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.50"))
        assert pos.yes_fees == _expected_fee("0.50", "100")

    def test_fills_across_different_markets(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_B, "Down", Decimal("50"), Decimal("0.55"))
        assert tracker.active_market_count == 2
        pos_a = tracker.get_position(MKT_A)
        pos_b = tracker.get_position(MKT_B)
        assert pos_a.up_tokens == Decimal("100")
        assert pos_b.down_tokens == Decimal("50")


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

class TestResolution:
    def test_resolve_up_wins_up_only(self, tracker):
        """Hold Up tokens, Up wins -> profit."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        result = tracker.record_resolution(MKT_A, "Up")
        assert result.winning_side == "Up"
        assert result.total_payout == Decimal("100")  # 100 * $1
        assert result.total_cost == Decimal("45")
        expected_fee = _expected_fee("0.45", "100")
        # total_rebates is legacy: -total_fees (tracked for info only)
        assert result.total_rebates == -expected_fee
        # realized_pnl = payout - cost (fees not subtracted — Kalshi deducts at fill time)
        assert result.realized_pnl == Decimal("100") - Decimal("45")

    def test_resolve_down_wins_up_only(self, tracker):
        """Hold Up tokens, Down wins -> loss (contracts worth $0)."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        result = tracker.record_resolution(MKT_A, "Down")
        assert result.total_payout == ZERO  # 0 No contracts held
        # realized_pnl = 0 - 45
        assert result.realized_pnl == ZERO - Decimal("45")

    def test_resolve_both_sides_matched_up_wins(self, tracker):
        """Perfectly matched, Up wins -> matched payout."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.47"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.48"))
        result = tracker.record_resolution(MKT_A, "Up")
        # Up wins: 100 up tokens * $1 = $100
        assert result.total_payout == Decimal("100")
        assert result.total_cost == Decimal("95")
        fees = _expected_fee("0.47", "100") + _expected_fee("0.48", "100")
        assert result.total_rebates == -fees
        assert result.realized_pnl == Decimal("100") - Decimal("95")

    def test_resolve_both_sides_matched_down_wins(self, tracker):
        """Perfectly matched, Down wins."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.47"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.48"))
        result = tracker.record_resolution(MKT_A, "Down")
        assert result.total_payout == Decimal("100")
        # realized_pnl = payout - cost
        assert result.realized_pnl == Decimal("100") - Decimal("95")

    def test_resolve_unmatched_up_wins(self, tracker):
        """More Up tokens, Up wins -> all Up tokens pay."""
        tracker.record_fill(MKT_A, "Up", Decimal("150"), Decimal("0.45"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.50"))
        result = tracker.record_resolution(MKT_A, "Up")
        # 150 Up tokens * $1 = $150
        assert result.total_payout == Decimal("150")
        total_cost = Decimal("150") * Decimal("0.45") + Decimal("100") * Decimal("0.50")
        assert result.total_cost == total_cost
        # realized_pnl = payout - cost
        assert result.realized_pnl == Decimal("150") - total_cost

    def test_resolve_unmatched_up_loses(self, tracker):
        """More Up tokens, Down wins -> only Down tokens (100) pay."""
        tracker.record_fill(MKT_A, "Up", Decimal("150"), Decimal("0.45"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.50"))
        result = tracker.record_resolution(MKT_A, "Down")
        assert result.total_payout == Decimal("100")
        total_cost = Decimal("150") * Decimal("0.45") + Decimal("100") * Decimal("0.50")
        assert result.realized_pnl == Decimal("100") - total_cost
        assert result.realized_pnl < ZERO  # net loss

    def test_resolve_no_position(self, tracker):
        """Resolving a market with no position returns zero P&L."""
        result = tracker.record_resolution(MKT_A, "Up")
        assert result.realized_pnl == ZERO
        assert result.total_payout == ZERO
        assert result.total_cost == ZERO

    def test_resolve_invalid_side(self, tracker):
        with pytest.raises(ValueError, match="winning_side must be"):
            tracker.record_resolution(MKT_A, "Yes")

    def test_resolve_stored_in_history(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_resolution(MKT_A, "Up")
        resolved = tracker.get_resolved()
        assert len(resolved) == 1
        assert resolved[0].market_id == MKT_A

    def test_multiple_resolutions(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_B, "Down", Decimal("50"), Decimal("0.55"))
        tracker.record_resolution(MKT_A, "Up")
        tracker.record_resolution(MKT_B, "Down")
        assert len(tracker.get_resolved()) == 2


# ---------------------------------------------------------------------------
# Resolution P&L math (detailed)
# ---------------------------------------------------------------------------

class TestResolutionPnlMath:
    def test_spread_capture_both_sides(self, tracker):
        """Classic MM trade: buy both sides at combined cost < $1, with enough
        spread to cover price-dependent fees (which scale with KALSHI_FEE_MULTIPLIER)."""
        # Use prices far from 0.50 so fees are smaller (fee ~ price*(1-price))
        up_price = Decimal("0.15")
        down_price = Decimal("0.15")
        qty = Decimal("100")
        # Combined cost: $30. Payout: $100. Spread = $70, well above fees.
        tracker.record_fill(MKT_A, "Up", qty, up_price)
        tracker.record_fill(MKT_A, "Down", qty, down_price)
        for winner in ("Up", "Down"):
            t = InventoryTracker()
            t.record_fill(MKT_A, "Up", qty, up_price)
            t.record_fill(MKT_A, "Down", qty, down_price)
            result = t.record_resolution(MKT_A, winner)
            assert result.total_payout == Decimal("100")
            # Large spread minus moderate fees should still be positive
            assert result.realized_pnl > ZERO

    def test_loss_when_combined_cost_exceeds_payout(self, tracker):
        """If combined cost > $1 per pair and fees, net loss."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.60"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.55"))
        # Combined cost: $115. Payout: $100. Net loss even before fees.
        result = tracker.record_resolution(MKT_A, "Up")
        assert result.realized_pnl < ZERO

    def test_asymmetric_fill_sizes(self, tracker):
        """100 Up at $0.45, 60 Down at $0.50. Up wins."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_A, "Down", Decimal("60"), Decimal("0.50"))
        result = tracker.record_resolution(MKT_A, "Up")
        # Payout: 100 * $1 = $100
        # Cost: 45 + 30 = $75
        total_cost = Decimal("45") + Decimal("30")
        assert result.total_payout == Decimal("100")
        assert result.realized_pnl == Decimal("100") - total_cost

    def test_asymmetric_fill_sizes_wrong_side(self, tracker):
        """100 Up at $0.45, 60 Down at $0.50. Down wins (unmatched Up = loss)."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_A, "Down", Decimal("60"), Decimal("0.50"))
        result = tracker.record_resolution(MKT_A, "Down")
        # Payout: 60 * $1 = $60
        # Cost: $75
        total_cost = Decimal("45") + Decimal("30")
        assert result.total_payout == Decimal("60")
        assert result.realized_pnl == Decimal("60") - total_cost
        assert result.realized_pnl < ZERO


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

class TestQueries:
    def test_get_position_exists(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        pos = tracker.get_position(MKT_A)
        assert pos is not None
        assert pos.up_tokens == Decimal("100")

    def test_get_position_not_exists(self, tracker):
        assert tracker.get_position(MKT_A) is None

    def test_get_all_positions(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_B, "Down", Decimal("50"), Decimal("0.55"))
        all_pos = tracker.get_all_positions()
        assert len(all_pos) == 2
        assert MKT_A in all_pos
        assert MKT_B in all_pos

    def test_get_all_positions_excludes_empty(self, tracker):
        """After clearing, position is gone."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.clear_resolved(MKT_A)
        assert len(tracker.get_all_positions()) == 0

    def test_active_market_count(self, tracker):
        assert tracker.active_market_count == 0
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        assert tracker.active_market_count == 1
        tracker.record_fill(MKT_B, "Down", Decimal("50"), Decimal("0.55"))
        assert tracker.active_market_count == 2

    def test_clear_resolved(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_resolution(MKT_A, "Up")
        tracker.clear_resolved(MKT_A)
        assert tracker.get_position(MKT_A) is None
        assert tracker.active_market_count == 0

    def test_clear_nonexistent(self, tracker):
        tracker.clear_resolved("nonexistent")  # no error


# ---------------------------------------------------------------------------
# Aggregate exposure
# ---------------------------------------------------------------------------

class TestTotalExposure:
    def test_empty_tracker(self, tracker):
        exp = tracker.get_total_exposure()
        assert exp.total_deployed == ZERO
        assert exp.total_guaranteed_profit == ZERO
        assert exp.total_directional_exposure == ZERO
        assert exp.worst_case_pnl == ZERO
        assert exp.best_case_pnl == ZERO
        assert exp.market_count == 0

    def test_single_market_matched(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.47"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.48"))
        exp = tracker.get_total_exposure()
        assert exp.market_count == 1
        pos = tracker.get_position(MKT_A)
        assert exp.total_deployed == pos.net_cost
        assert exp.total_guaranteed_profit == pos.guaranteed_profit
        assert exp.total_directional_exposure == ZERO
        assert exp.total_up_tokens == Decimal("100")
        assert exp.total_down_tokens == Decimal("100")

    def test_multiple_markets_aggregate(self, tracker):
        # Market A: matched
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.47"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.48"))
        # Market B: Up-heavy
        tracker.record_fill(MKT_B, "Up", Decimal("80"), Decimal("0.45"))
        tracker.record_fill(MKT_B, "Down", Decimal("50"), Decimal("0.50"))
        # Market C: Down only
        tracker.record_fill(MKT_C, "Down", Decimal("60"), Decimal("0.52"))

        exp = tracker.get_total_exposure()
        assert exp.market_count == 3
        assert exp.total_up_tokens == Decimal("180")   # 100 + 80
        assert exp.total_down_tokens == Decimal("210")  # 100 + 50 + 60

        # Verify aggregation is sum of individual positions
        pos_a = tracker.get_position(MKT_A)
        pos_b = tracker.get_position(MKT_B)
        pos_c = tracker.get_position(MKT_C)

        assert exp.total_deployed == pos_a.net_cost + pos_b.net_cost + pos_c.net_cost
        assert exp.worst_case_pnl == (
            pos_a.worst_case_profit + pos_b.worst_case_profit + pos_c.worst_case_profit
        )
        assert exp.best_case_pnl == (
            pos_a.best_case_profit + pos_b.best_case_profit + pos_c.best_case_profit
        )

    def test_exposure_after_clearing(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_B, "Down", Decimal("50"), Decimal("0.55"))
        tracker.clear_resolved(MKT_A)
        exp = tracker.get_total_exposure()
        assert exp.market_count == 1
        assert exp.total_up_tokens == ZERO
        assert exp.total_down_tokens == Decimal("50")


# ---------------------------------------------------------------------------
# Maker fees
# ---------------------------------------------------------------------------

class TestFees:
    def test_fee_per_fill(self, tracker):
        pos = tracker.record_fill(MKT_A, "Up", Decimal("200"), Decimal("0.50"))
        assert pos.yes_fees == _expected_fee("0.50", "200")

    def test_fees_accumulate(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        pos = tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.50"))
        expected = _expected_fee("0.45", "100") + _expected_fee("0.50", "100")
        assert pos.yes_fees == expected

    def test_fees_in_resolution(self, tracker):
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.50"))
        result = tracker.record_resolution(MKT_A, "Up")
        expected_fees = _expected_fee("0.45", "100") + _expected_fee("0.50", "100")
        # total_rebates is legacy: -total_fees (tracked for info, not in P&L)
        assert result.total_rebates == -expected_fees
        # P&L does NOT subtract fees (Kalshi deducts at fill time)
        assert result.realized_pnl == Decimal("100") - Decimal("95")

    def test_custom_rebate_rate_ignored(self):
        # maker_rebate_rate constructor param is accepted for backward compat but
        # no longer drives the fee calculation — Kalshi formula is always used.
        tracker = InventoryTracker(maker_rebate_rate=Decimal("0.002"), default_timeframe="15m")
        pos = tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.50"))
        assert pos.yes_fees == _expected_fee("0.50", "100")

    def test_zero_fee_at_extremes(self):
        # At price extremes (0.00 or 1.00), price * (1 - price) = 0, so fee = 0
        tracker = InventoryTracker()
        pos = tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.00"))
        assert pos.yes_fees == ZERO
        pos2 = tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("1.00"))
        assert pos2.no_fees == ZERO


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_very_small_fill(self, tracker):
        pos = tracker.record_fill(MKT_A, "Up", Decimal("5"), Decimal("0.01"))
        assert pos.up_tokens == Decimal("5")
        assert pos.up_cost_basis == Decimal("0.05")

    def test_very_large_fill(self, tracker):
        pos = tracker.record_fill(MKT_A, "Up", Decimal("10000"), Decimal("0.50"))
        assert pos.up_tokens == Decimal("10000")
        assert pos.up_cost_basis == Decimal("5000")

    def test_fill_then_resolve_then_fill_again(self, tracker):
        """After resolution, new fills start fresh if not cleared."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_resolution(MKT_A, "Up")
        # Position data still exists until cleared
        pos = tracker.get_position(MKT_A)
        assert pos.up_tokens == Decimal("100")
        # New fill adds to existing (user should clear_resolved first)
        tracker.record_fill(MKT_A, "Up", Decimal("50"), Decimal("0.50"))
        pos = tracker.get_position(MKT_A)
        assert pos.up_tokens == Decimal("150")

    def test_clear_then_fill_fresh(self, tracker):
        """After clear_resolved, fills start from zero."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_resolution(MKT_A, "Up")
        tracker.clear_resolved(MKT_A)
        pos = tracker.record_fill(MKT_A, "Up", Decimal("50"), Decimal("0.50"))
        assert pos.up_tokens == Decimal("50")
        assert pos.up_cost_basis == Decimal("25")

    def test_worst_case_single_side_only(self, tracker):
        """Single side only: worst case is total loss minus fees."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        pos = tracker.get_position(MKT_A)
        # Worst case: Down wins, 0 payout, pay cost + fees
        assert pos.worst_case_profit == ZERO - Decimal("45") - pos.total_fees

    def test_best_case_single_side_only(self, tracker):
        """Single side only: best case is full payout minus cost minus fees."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        pos = tracker.get_position(MKT_A)
        # Best case: Up wins, 100 * $1 = $100
        assert pos.best_case_profit == Decimal("100") - Decimal("45") - pos.total_fees

    def test_guaranteed_profit_with_fees(self, tracker):
        """Fees reduce guaranteed profit."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.485"))
        tracker.record_fill(MKT_A, "Down", Decimal("100"), Decimal("0.485"))
        pos = tracker.get_position(MKT_A)
        # Cost: $97. Guaranteed profit before fees: $3
        profit_before = Decimal("100") - Decimal("97")
        assert pos.guaranteed_profit == profit_before - pos.total_fees

    def test_concurrent_markets_independent(self, tracker):
        """Fills in one market don't affect another."""
        tracker.record_fill(MKT_A, "Up", Decimal("100"), Decimal("0.45"))
        tracker.record_fill(MKT_B, "Up", Decimal("200"), Decimal("0.55"))
        pos_a = tracker.get_position(MKT_A)
        pos_b = tracker.get_position(MKT_B)
        assert pos_a.up_tokens == Decimal("100")
        assert pos_b.up_tokens == Decimal("200")
        assert pos_a.up_cost_basis == Decimal("45")
        assert pos_b.up_cost_basis == Decimal("110")
