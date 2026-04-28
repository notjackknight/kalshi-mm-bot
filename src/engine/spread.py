"""
Spread calculator for market-making on Kalshi binary markets.

Pure-function module: given a market's order book state, computes bid
prices for both YES and NO sides independently. Supports multi-level
grid placement (multiple bid levels per side, descending from best).

Profit comes from aggregate P&L across hundreds of markets, not from
guaranteeing per-market combined cost < $1.00. Combined cost is tracked
for analytics but does NOT gate order placement.

Fee computation uses Kalshi's quadratic formula:
  taker_fee = fee_multiplier * price * (1 - price)
  maker_fee = fee_multiplier * 0.25 * price * (1 - price)
"""

import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import (
    TARGET_SPREAD,
    BID_OFFSET,
    MAKER_REBATE_BPS,
    TAKER_FEE_BPS,
    MM_MIN_BID_PRICE,
    MM_MAX_BID_PRICE,
    MM_MIN_BOOK_SIZE,
    MM_MIN_TIME_REMAINING_S,
    KALSHI_FEE_MULTIPLIER,
    KALSHI_MAKER_FEE_FRACTION,
    FEE_BASE_RATE_5M,
    FEE_BASE_RATE_15M,
    FEE_BASE_RATE_1H,
    MAKER_REBATE_FRACTION,
    MM_NUM_LEVELS,
    MM_LEVEL_SPACING,
)

logger = logging.getLogger(__name__)

# Minimum tick size (Kalshi uses integer cents; $0.01 tick)
TICK_SIZE = Decimal("0.01")
RESOLUTION_PAYOUT = Decimal("1.00")
ONE = Decimal("1")
TWO = Decimal("2")

# Legacy Polymarket timeframe -> fee base rate mapping (backward compat)
_BASE_RATES = {
    "5m": FEE_BASE_RATE_5M,
    "15m": FEE_BASE_RATE_15M,
    "1h": FEE_BASE_RATE_1H,
}


@dataclass(frozen=True)
class SpreadQuote:
    """Output of the spread calculator for one market."""
    up_bid_price: Decimal         # best (level 0) bid price on Up token
    down_bid_price: Decimal       # best (level 0) bid price on Down token
    combined_cost: Decimal        # up_bid + down_bid (best levels, for analytics)
    guaranteed_profit: Decimal    # $1.00 - combined_cost (before rebates)
    profit_with_rebates: Decimal  # guaranteed_profit + estimated maker rebates
    actionable: bool              # True if we have valid bid prices and time to quote
    immediate_arb: bool           # True if lifting both asks is profitable
    immediate_arb_profit: Optional[Decimal]  # profit from lifting asks (after taker fees)
    reason: str                   # human-readable explanation if not actionable
    up_levels: tuple = ()         # tuple of Decimal prices, level 0 (best) first
    down_levels: tuple = ()       # tuple of Decimal prices, level 0 (best) first


@dataclass(frozen=True)
class BookSide:
    """Simplified order book input for one token side."""
    best_bid: Optional[Decimal]
    best_bid_size: Optional[Decimal]
    best_ask: Optional[Decimal]
    best_ask_size: Optional[Decimal]


def _round_to_tick(price: Decimal) -> Decimal:
    """Round a price down to the nearest tick (0.01)."""
    return (price / TICK_SIZE).to_integral_value(rounding=ROUND_HALF_UP) * TICK_SIZE


def _clamp(value: Decimal, lo: Decimal, hi: Decimal) -> Decimal:
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# Kalshi quadratic fee functions (used by MM)
# ---------------------------------------------------------------------------
def _taker_fee_kalshi(price: Decimal, fee_multiplier: Decimal = KALSHI_FEE_MULTIPLIER) -> Decimal:
    """Kalshi taker fee: fee_multiplier * price * (1 - price)."""
    return fee_multiplier * price * (ONE - price)


def _maker_fee_kalshi(price: Decimal, fee_multiplier: Decimal = KALSHI_FEE_MULTIPLIER) -> Decimal:
    """Kalshi maker fee: fee_multiplier * 0.25 * price * (1 - price)."""
    return fee_multiplier * KALSHI_MAKER_FEE_FRACTION * price * (ONE - price)


# Legacy aliases for backward compatibility
def _taker_fee_pd(price: Decimal, base_rate: Decimal) -> Decimal:
    """Legacy Polymarket price-dependent taker fee."""
    return TWO * min(price, ONE - price) * base_rate


def _maker_rebate_pd(price: Decimal, base_rate: Decimal, rebate_fraction: Decimal = MAKER_REBATE_FRACTION) -> Decimal:
    """Legacy Polymarket maker rebate."""
    return _taker_fee_pd(price, base_rate) * rebate_fraction


def _get_base_rate(timeframe: str) -> Decimal:
    """Get the legacy Polymarket fee base rate for a given timeframe."""
    return _BASE_RATES.get(timeframe, FEE_BASE_RATE_15M)


# ---------------------------------------------------------------------------
# Legacy flat-BPS fee functions (kept for backward compat with old tests)
# ---------------------------------------------------------------------------
def _maker_rebate(price: Decimal, rebate_bps: Decimal) -> Decimal:
    """Legacy flat-BPS maker rebate (per share)."""
    return price * rebate_bps / Decimal("10000")


def _taker_fee(price: Decimal, fee_bps: Decimal) -> Decimal:
    """Legacy flat-BPS taker fee (per share)."""
    return price * fee_bps / Decimal("10000")


def compute_spread_quote(
    up_book: BookSide,
    down_book: BookSide,
    time_remaining_s: Decimal,
    *,
    timeframe: str = "15m",
    fee_multiplier: Decimal = KALSHI_FEE_MULTIPLIER,
    target_spread: Decimal = TARGET_SPREAD,
    bid_offset: Decimal = BID_OFFSET,
    maker_rebate_bps: Decimal = MAKER_REBATE_BPS,
    taker_fee_bps: Decimal = TAKER_FEE_BPS,
    min_bid: Decimal = MM_MIN_BID_PRICE,
    max_bid: Decimal = MM_MAX_BID_PRICE,
    min_time_remaining: Decimal = MM_MIN_TIME_REMAINING_S,
    num_levels: int = 1,
    level_spacing: Decimal = MM_LEVEL_SPACING,
) -> SpreadQuote:
    """
    Compute optimal bid prices for both sides of a binary market.

    Supports multi-level grid placement: returns up to num_levels prices
    per side, descending from the best level (closest to market).

    Args:
        up_book: Order book state for the YES side.
        down_book: Order book state for the NO side.
        time_remaining_s: Seconds until market resolution.
        timeframe: Market timeframe ("15m", "1h") for legacy fee calc.
        fee_multiplier: Kalshi fee multiplier (default 0.07).
        target_spread: Reference combined cost for analytics (NOT a gate).
        bid_offset: Amount above best bid for queue priority.
        min_bid: Minimum allowed bid price.
        max_bid: Maximum allowed bid price.
        min_time_remaining: Don't quote if less time than this.
        num_levels: Number of grid levels per side (default 1).
        level_spacing: Price gap between grid levels.

    Returns:
        SpreadQuote with computed bid prices and profitability analysis.
    """
    # -- Check time remaining ------------------------------------------------
    if time_remaining_s < min_time_remaining:
        return _not_actionable(
            min_bid, min_bid,
            reason=f"time_remaining={time_remaining_s}s < min={min_time_remaining}s",
            fee_multiplier=fee_multiplier,
            up_ask=up_book.best_ask,
            down_ask=down_book.best_ask,
        )

    # -- Check for immediate arb (lifting both asks) -------------------------
    immediate_arb = False
    immediate_arb_profit = None

    if up_book.best_ask is not None and down_book.best_ask is not None:
        combined_asks = up_book.best_ask + down_book.best_ask
        up_taker_fee = _taker_fee_kalshi(up_book.best_ask, fee_multiplier)
        down_taker_fee = _taker_fee_kalshi(down_book.best_ask, fee_multiplier)
        total_taker_cost = combined_asks + up_taker_fee + down_taker_fee
        arb_profit = RESOLUTION_PAYOUT - total_taker_cost
        if arb_profit > Decimal("0"):
            immediate_arb = True
            immediate_arb_profit = arb_profit

    # -- Compute bid prices (multi-level grid) --------------------------------
    up_levels = _compute_side_levels(up_book, bid_offset, min_bid, max_bid, num_levels, level_spacing)
    down_levels = _compute_side_levels(down_book, bid_offset, min_bid, max_bid, num_levels, level_spacing)

    up_bid = up_levels[0]
    down_bid = down_levels[0]
    combined = up_bid + down_bid

    # -- Profitability (Kalshi quadratic fees — maker PAYS fee) ---------------
    guaranteed_profit = RESOLUTION_PAYOUT - combined
    # On Kalshi, makers pay a fee (not receive a rebate). Subtract fees.
    up_maker_fee = _maker_fee_kalshi(up_bid, fee_multiplier)
    down_maker_fee = _maker_fee_kalshi(down_bid, fee_multiplier)
    profit_after_fees = guaranteed_profit - up_maker_fee - down_maker_fee

    actionable = combined > Decimal("0")
    reason = "ok" if actionable else "zero_combined_cost"

    return SpreadQuote(
        up_bid_price=up_bid,
        down_bid_price=down_bid,
        combined_cost=combined,
        guaranteed_profit=guaranteed_profit,
        profit_with_rebates=profit_after_fees,  # renamed semantically: profit after maker fees
        actionable=actionable,
        immediate_arb=immediate_arb,
        immediate_arb_profit=immediate_arb_profit,
        reason=reason,
        up_levels=up_levels,
        down_levels=down_levels,
    )


def _compute_side_bid(
    book: BookSide,
    bid_offset: Decimal,
    min_bid: Decimal,
    max_bid: Decimal,
) -> Decimal:
    """
    Compute the best bid price for one side of the market.

    Strategy:
    - If there's an existing best bid, place our bid slightly above it
      (bid_offset) for queue priority.
    - If the book is empty (no bids), derive a bid from the ask side
      (ask minus a spread) or fall back to the minimum.
    - If there's only an ask and no bid, bid at ask - 2*offset as a
      conservative entry.
    """
    if book.best_bid is not None:
        # Place above current best bid for priority
        bid = book.best_bid + bid_offset
    elif book.best_ask is not None:
        # No bids at all — derive from ask with a wider spread
        bid = book.best_ask - bid_offset * 2
    else:
        # Completely empty book — use minimum
        bid = min_bid

    bid = _round_to_tick(_clamp(bid, min_bid, max_bid))

    # Prevent post-only cross: bid must be strictly below best ask
    if book.best_ask is not None and bid >= book.best_ask:
        bid = _round_to_tick(book.best_ask - TICK_SIZE)
        bid = _clamp(bid, min_bid, max_bid)

    return bid


def _compute_side_levels(
    book: BookSide,
    bid_offset: Decimal,
    min_bid: Decimal,
    max_bid: Decimal,
    num_levels: int,
    level_spacing: Decimal,
) -> tuple:
    """
    Compute a descending grid of bid prices for one side.

    Level 0 (best): best_bid + bid_offset (same as _compute_side_bid)
    Level 1: Level 0 - level_spacing
    Level 2: Level 1 - level_spacing
    ... etc.

    All prices clamped to [min_bid, max_bid] and rounded to tick.
    """
    best = _compute_side_bid(book, bid_offset, min_bid, max_bid)
    levels = []
    seen: set = set()
    for i in range(num_levels):
        price = _round_to_tick(_clamp(best - level_spacing * i, min_bid, max_bid))
        if price not in seen:
            levels.append(price)
            seen.add(price)
    return tuple(levels)


def _not_actionable(
    up_bid: Decimal,
    down_bid: Decimal,
    reason: str,
    fee_multiplier: Decimal = KALSHI_FEE_MULTIPLIER,
    up_ask: Optional[Decimal] = None,
    down_ask: Optional[Decimal] = None,
) -> SpreadQuote:
    """Build a non-actionable SpreadQuote."""
    combined = up_bid + down_bid
    guaranteed_profit = RESOLUTION_PAYOUT - combined

    # Still check for immediate arb even when not actionable for limit orders
    immediate_arb = False
    immediate_arb_profit = None
    if up_ask is not None and down_ask is not None:
        combined_asks = up_ask + down_ask
        total_taker_cost = (combined_asks
                           + _taker_fee_kalshi(up_ask, fee_multiplier)
                           + _taker_fee_kalshi(down_ask, fee_multiplier))
        arb_profit = RESOLUTION_PAYOUT - total_taker_cost
        if arb_profit > Decimal("0"):
            immediate_arb = True
            immediate_arb_profit = arb_profit

    up_maker_fee = _maker_fee_kalshi(up_bid, fee_multiplier)
    down_maker_fee = _maker_fee_kalshi(down_bid, fee_multiplier)

    return SpreadQuote(
        up_bid_price=up_bid,
        down_bid_price=down_bid,
        combined_cost=combined,
        guaranteed_profit=guaranteed_profit,
        profit_with_rebates=guaranteed_profit - up_maker_fee - down_maker_fee,
        actionable=False,
        immediate_arb=immediate_arb,
        immediate_arb_profit=immediate_arb_profit,
        reason=reason,
        up_levels=(),
        down_levels=(),
    )
