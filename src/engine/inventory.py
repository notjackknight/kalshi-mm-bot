"""
Inventory Tracker — per-market position tracking and P&L computation.

Tracks YES and NO contract holdings for each active market, computes cost
basis, guaranteed profit from matched pairs, and directional exposure
from unmatched contracts.

Downstream of OrderManager — only records actual fills, not open orders.
All monetary values are Decimal.

Side mapping: "yes" = Up (price went up), "no" = Down (price went down).
"""

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import (
    KALSHI_FEE_MULTIPLIER,
    KALSHI_MAKER_FEE_FRACTION,
    FEE_BASE_RATE_5M,
    FEE_BASE_RATE_15M,
    FEE_BASE_RATE_1H,
    MAKER_REBATE_FRACTION,
    MAKER_REBATE_BPS,
)

logger = logging.getLogger(__name__)

ZERO = Decimal("0")
ONE = Decimal("1.00")
TWO = Decimal("2")

# Legacy flat rebate rate — kept for backward compat
REBATE_RATE = MAKER_REBATE_BPS / Decimal("10000")  # 0.001


def _compute_maker_fee(
    price: Decimal,
    quantity: Decimal,
    fee_multiplier: Decimal = KALSHI_FEE_MULTIPLIER,
) -> Decimal:
    """Compute Kalshi maker fee for a fill.

    maker_fee = fee_multiplier * 0.25 * price * (1 - price) * quantity
    Note: Kalshi makers PAY a fee (unlike Polymarket which gives a rebate).
    """
    return fee_multiplier * KALSHI_MAKER_FEE_FRACTION * price * (ONE - price) * quantity


# Legacy alias for backward compat
def _compute_rebate(price: Decimal, quantity: Decimal, timeframe: str) -> Decimal:
    """Legacy Polymarket rebate computation."""
    _BASE_RATES = {"5m": FEE_BASE_RATE_5M, "15m": FEE_BASE_RATE_15M, "1h": FEE_BASE_RATE_1H}
    base_rate = _BASE_RATES.get(timeframe, FEE_BASE_RATE_15M)
    return TWO * min(price, ONE - price) * base_rate * MAKER_REBATE_FRACTION * quantity


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class MarketPosition:
    """Snapshot of contract inventory and P&L for a single market.

    Uses yes_contracts/no_contracts internally (Kalshi model).
    Provides up_tokens/down_tokens aliases for engine compatibility.
    """
    market_id: str
    yes_contracts: Decimal = ZERO
    no_contracts: Decimal = ZERO
    yes_cost_basis: Decimal = ZERO
    no_cost_basis: Decimal = ZERO
    yes_fees: Decimal = ZERO       # maker fees paid on YES fills
    no_fees: Decimal = ZERO        # maker fees paid on NO fills

    # Backward compat aliases
    @property
    def up_tokens(self) -> Decimal:
        return self.yes_contracts

    @property
    def down_tokens(self) -> Decimal:
        return self.no_contracts

    @property
    def up_cost_basis(self) -> Decimal:
        return self.yes_cost_basis

    @property
    def down_cost_basis(self) -> Decimal:
        return self.no_cost_basis

    @property
    def total_cost(self) -> Decimal:
        return self.yes_cost_basis + self.no_cost_basis

    @property
    def total_fees(self) -> Decimal:
        return self.yes_fees + self.no_fees

    # Legacy alias — rebates are now fees (sign is reversed)
    @property
    def total_rebates(self) -> Decimal:
        """Legacy: returns negative of total_fees for P&L compat."""
        return -self.total_fees

    @property
    def net_cost(self) -> Decimal:
        """Total cost plus fees paid."""
        return self.total_cost + self.total_fees

    @property
    def avg_yes_price(self) -> Decimal:
        if self.yes_contracts > ZERO:
            return self.yes_cost_basis / self.yes_contracts
        return ZERO

    @property
    def avg_no_price(self) -> Decimal:
        if self.no_contracts > ZERO:
            return self.no_cost_basis / self.no_contracts
        return ZERO

    # Legacy aliases
    avg_up_price = avg_yes_price
    avg_down_price = avg_no_price

    @property
    def matched_contracts(self) -> Decimal:
        """Contracts that form a matched pair (guaranteed $1.00 payout)."""
        return min(self.yes_contracts, self.no_contracts)

    # Legacy alias
    @property
    def matched_tokens(self) -> Decimal:
        return self.matched_contracts

    @property
    def guaranteed_payout(self) -> Decimal:
        """Dollar payout from matched pairs regardless of outcome."""
        return self.matched_contracts * ONE

    @property
    def guaranteed_profit(self) -> Decimal:
        """Profit from matched pairs: payout minus cost of matched portion minus fees."""
        if self.matched_contracts == ZERO:
            return ZERO
        matched = self.matched_contracts
        matched_yes_cost = (
            self.yes_cost_basis * matched / self.yes_contracts
            if self.yes_contracts > ZERO else ZERO
        )
        matched_no_cost = (
            self.no_cost_basis * matched / self.no_contracts
            if self.no_contracts > ZERO else ZERO
        )
        return self.guaranteed_payout - matched_yes_cost - matched_no_cost - self.total_fees

    @property
    def unmatched_yes(self) -> Decimal:
        return max(ZERO, self.yes_contracts - self.no_contracts)

    @property
    def unmatched_no(self) -> Decimal:
        return max(ZERO, self.no_contracts - self.yes_contracts)

    # Legacy aliases
    @property
    def unmatched_up(self) -> Decimal:
        return self.unmatched_yes

    @property
    def unmatched_down(self) -> Decimal:
        return self.unmatched_no

    @property
    def directional_exposure(self) -> Decimal:
        """USDC at risk from unmatched contracts."""
        if self.unmatched_yes > ZERO and self.yes_contracts > ZERO:
            return self.unmatched_yes * self.avg_yes_price
        if self.unmatched_no > ZERO and self.no_contracts > ZERO:
            return self.unmatched_no * self.avg_no_price
        return ZERO

    @property
    def best_case_profit(self) -> Decimal:
        """P&L if unmatched contracts are on the winning side."""
        larger = max(self.yes_contracts, self.no_contracts)
        payout = (self.matched_contracts + (larger - self.matched_contracts)) * ONE
        return payout - self.total_cost - self.total_fees

    @property
    def worst_case_profit(self) -> Decimal:
        """P&L if unmatched contracts are on the losing side."""
        payout = self.matched_contracts * ONE
        return payout - self.total_cost - self.total_fees

    @property
    def has_position(self) -> bool:
        return self.yes_contracts > ZERO or self.no_contracts > ZERO


@dataclass(frozen=True)
class TotalExposure:
    """Aggregate exposure across all active markets."""
    total_deployed: Decimal       # sum of all net_cost
    total_guaranteed_profit: Decimal
    total_directional_exposure: Decimal
    worst_case_pnl: Decimal       # portfolio worst case
    best_case_pnl: Decimal        # portfolio best case
    market_count: int             # number of markets with positions
    total_up_tokens: Decimal
    total_down_tokens: Decimal


@dataclass(frozen=True)
class ResolutionResult:
    """Outcome of resolving a market position."""
    market_id: str
    winning_side: str
    total_payout: Decimal
    total_cost: Decimal
    total_rebates: Decimal
    realized_pnl: Decimal
    up_tokens: Decimal
    down_tokens: Decimal


# ---------------------------------------------------------------------------
# InventoryTracker
# ---------------------------------------------------------------------------

class InventoryTracker:
    """Tracks per-market token inventory and computes P&L scenarios.

    Downstream of OrderManager — called on fills, not on order placement.
    """

    def __init__(self, maker_rebate_rate: Decimal = REBATE_RATE, default_timeframe: str = "15m"):
        self._positions: Dict[str, MarketPosition] = {}
        self._rebate_rate = maker_rebate_rate
        self._default_timeframe = default_timeframe
        self._resolved: list[ResolutionResult] = []

    @property
    def active_market_count(self) -> int:
        return sum(1 for p in self._positions.values() if p.has_position)

    # ------------------------------------------------------------------
    # Record fills
    # ------------------------------------------------------------------

    def record_fill(
        self,
        market_id: str,
        side: str,
        quantity: Decimal,
        price: Decimal,
        timeframe: str = "",
        fee_multiplier: Decimal = KALSHI_FEE_MULTIPLIER,
    ) -> MarketPosition:
        """Record a contract fill. Called when OrderManager reports a fill.

        Args:
            market_id: Market ticker (Kalshi) or condition_id (Polymarket).
            side: "yes"/"no" (Kalshi) or "Up"/"Down" (legacy).
            quantity: Number of contracts filled.
            price: Fill price per contract.
            timeframe: Market timeframe (unused for Kalshi fees).
            fee_multiplier: Kalshi fee multiplier for maker fee calc.

        Returns:
            Updated MarketPosition.
        """
        # Normalize side: accept Up/Down for backward compat
        side_map = {"Up": "yes", "Down": "no"}
        normalized_side = side_map.get(side, side)
        if normalized_side not in ("yes", "no"):
            raise ValueError(f"side must be 'yes'/'no' (or 'Up'/'Down'), got '{side}'")
        if quantity <= ZERO:
            raise ValueError(f"quantity must be positive, got {quantity}")
        if price < ZERO:
            raise ValueError(f"price must be non-negative, got {price}")

        pos = self._get_or_create(market_id)
        cost = price * quantity
        maker_fee = _compute_maker_fee(price, quantity, fee_multiplier)

        if normalized_side == "yes":
            pos.yes_contracts += quantity
            pos.yes_cost_basis += cost
            pos.yes_fees += maker_fee
        else:
            pos.no_contracts += quantity
            pos.no_cost_basis += cost
            pos.no_fees += maker_fee

        logger.info(
            "inventory fill: market=%s side=%s qty=%s price=%s cost=%s fee=%s",
            market_id, normalized_side, quantity, price, cost, maker_fee,
        )
        return pos

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def record_resolution(
        self,
        market_id: str,
        winning_side: str,
    ) -> ResolutionResult:
        """Resolve a market and compute realized P&L.

        Winning contracts pay $1.00 each, losing contracts pay $0.00.

        Args:
            market_id: Market ticker.
            winning_side: "yes"/"no" (Kalshi) or "Up"/"Down" (legacy).

        Returns:
            ResolutionResult with realized P&L.
        """
        # Normalize side
        side_map = {"Up": "yes", "Down": "no"}
        normalized = side_map.get(winning_side, winning_side)
        if normalized not in ("yes", "no"):
            raise ValueError(f"winning_side must be 'yes'/'no' (or 'Up'/'Down'), got '{winning_side}'")

        pos = self._positions.get(market_id)
        if pos is None:
            return ResolutionResult(
                market_id=market_id,
                winning_side=winning_side,
                total_payout=ZERO,
                total_cost=ZERO,
                total_rebates=ZERO,
                realized_pnl=ZERO,
                up_tokens=ZERO,
                down_tokens=ZERO,
            )

        if normalized == "yes":
            winning_contracts = pos.yes_contracts
        else:
            winning_contracts = pos.no_contracts

        total_payout = winning_contracts * ONE
        # Kalshi deducts fees at fill time (included in the fill price on
        # the dashboard). Do NOT subtract fees again here — the previous
        # formula double-counted, reporting ~$195 more loss than actual.
        realized_pnl = total_payout - pos.total_cost

        result = ResolutionResult(
            market_id=market_id,
            winning_side=winning_side,
            total_payout=total_payout,
            total_cost=pos.total_cost,
            total_rebates=-pos.total_fees,  # tracked for info, not subtracted from P&L
            realized_pnl=realized_pnl,
            up_tokens=pos.yes_contracts,
            down_tokens=pos.no_contracts,
        )

        self._resolved.append(result)

        logger.info(
            "inventory resolution: market=%s winner=%s payout=%s cost=%s fees_tracked=%s pnl=%s",
            market_id, winning_side, total_payout, pos.total_cost,
            pos.total_fees, realized_pnl,
        )
        return result

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_position(self, market_id: str) -> Optional[MarketPosition]:
        """Get current position snapshot for a market."""
        return self._positions.get(market_id)

    def get_all_positions(self) -> Dict[str, MarketPosition]:
        """All active (non-zero) positions."""
        return {k: v for k, v in self._positions.items() if v.has_position}

    def get_total_exposure(self) -> TotalExposure:
        """Aggregate exposure across all active markets."""
        total_deployed = ZERO
        total_gp = ZERO
        total_dir = ZERO
        worst_pnl = ZERO
        best_pnl = ZERO
        count = 0
        total_yes = ZERO
        total_no = ZERO

        for pos in self._positions.values():
            if not pos.has_position:
                continue
            count += 1
            total_deployed += pos.net_cost
            total_gp += pos.guaranteed_profit
            total_dir += pos.directional_exposure
            worst_pnl += pos.worst_case_profit
            best_pnl += pos.best_case_profit
            total_yes += pos.yes_contracts
            total_no += pos.no_contracts

        return TotalExposure(
            total_deployed=total_deployed,
            total_guaranteed_profit=total_gp,
            total_directional_exposure=total_dir,
            worst_case_pnl=worst_pnl,
            best_case_pnl=best_pnl,
            market_count=count,
            total_up_tokens=total_yes,
            total_down_tokens=total_no,
        )

    def get_resolved(self) -> list[ResolutionResult]:
        """All resolved market results."""
        return list(self._resolved)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def clear_resolved(self, market_id: str) -> None:
        """Remove a resolved market from active tracking."""
        self._positions.pop(market_id, None)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_or_create(self, market_id: str) -> MarketPosition:
        if market_id not in self._positions:
            self._positions[market_id] = MarketPosition(market_id=market_id)
        return self._positions[market_id]
