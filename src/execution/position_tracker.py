"""
Position tracker — tracks open and resolved positions with realized P&L.

When a market resolves, calculates actual P&L as:
    (resolution_payout - entry_price - fee_per_share) × size

Provides portfolio summary: total open positions, total deployed capital,
realized P&L today, realized P&L all-time.
"""

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.risk.capital import CapitalTracker

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """A single position in a Polymarket token."""
    condition_id: str
    token_id: str
    side: str               # "Up" or "Down"
    entry_price: Decimal     # price per share paid
    size: Decimal            # number of shares
    fee_per_share: Decimal   # taker fee per share at entry
    total_cost: Decimal      # entry_price * size + fee_per_share * size
    order_id: str
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Filled on resolution
    resolved: bool = False
    resolution_payout: Optional[Decimal] = None  # $1.00 if won, $0.00 if lost
    realized_pnl: Optional[Decimal] = None
    resolved_at: Optional[datetime] = None


class PositionTracker:
    """
    Tracks all positions from entry through resolution.

    Usage:
        tracker = PositionTracker(capital)
        tracker.open_position(...)   # on fill
        tracker.resolve("cid", won=True)  # on market resolution
        tracker.summary()
    """

    def __init__(self, capital: CapitalTracker):
        self._capital = capital
        self._open: dict[str, Position] = {}      # condition_id -> Position
        self._resolved: list[Position] = []
        self._realized_pnl_alltime = Decimal("0")
        self._realized_pnl_by_date: dict[date, Decimal] = {}

    # -- Public API ----------------------------------------------------------

    @property
    def open_positions(self) -> dict[str, Position]:
        return dict(self._open)

    @property
    def open_count(self) -> int:
        return len(self._open)

    @property
    def resolved_positions(self) -> list[Position]:
        return list(self._resolved)

    @property
    def realized_pnl_alltime(self) -> Decimal:
        return self._realized_pnl_alltime

    @property
    def deployed_capital(self) -> Decimal:
        return sum(p.total_cost for p in self._open.values())

    def realized_pnl_today(self) -> Decimal:
        today = date.today()
        return self._realized_pnl_by_date.get(today, Decimal("0"))

    def open_position(
        self,
        condition_id: str,
        token_id: str,
        side: str,
        entry_price: Decimal,
        size: Decimal,
        fee_per_share: Decimal,
        order_id: str,
    ) -> Position:
        """Record a new filled position and deploy capital."""
        total_cost = entry_price * size + fee_per_share * size

        pos = Position(
            condition_id=condition_id,
            token_id=token_id,
            side=side,
            entry_price=entry_price,
            size=size,
            fee_per_share=fee_per_share,
            total_cost=total_cost,
            order_id=order_id,
        )

        self._capital.deploy(total_cost)
        self._open[condition_id] = pos

        logger.info(
            "Position opened: %s %s %s shares @ %s (cost=%s, fee/sh=%s, order=%s)",
            side, condition_id, size, entry_price, total_cost, fee_per_share, order_id,
        )
        return pos

    def resolve(self, condition_id: str, won: bool) -> Optional[Position]:
        """
        Resolve a position.

        Args:
            condition_id: The market's condition ID.
            won: True if our side won (payout = $1.00 per share), False if lost.

        Returns:
            The resolved Position, or None if not found.
        """
        pos = self._open.pop(condition_id, None)
        if pos is None:
            logger.warning("Cannot resolve unknown position: %s", condition_id)
            return None

        payout_per_share = Decimal("1.00") if won else Decimal("0.00")
        pnl = (payout_per_share - pos.entry_price - pos.fee_per_share) * pos.size

        pos.resolved = True
        pos.resolution_payout = payout_per_share
        pos.realized_pnl = pnl
        pos.resolved_at = datetime.now(timezone.utc)

        self._resolved.append(pos)
        self._realized_pnl_alltime += pnl

        today = date.today()
        self._realized_pnl_by_date[today] = (
            self._realized_pnl_by_date.get(today, Decimal("0")) + pnl
        )

        # Release deployed capital and apply P&L
        self._capital.release(pos.total_cost)
        self._capital.add_pnl(pnl)

        logger.info(
            "Position resolved: %s %s won=%s pnl=%s (payout=%s, entry=%s, fee=%s)",
            pos.side, condition_id, won, pnl, payout_per_share,
            pos.entry_price, pos.fee_per_share,
        )
        return pos

    def summary(self) -> dict:
        """Portfolio summary for logging/display."""
        return {
            "open_positions": self.open_count,
            "deployed_capital": str(self.deployed_capital),
            "free_capital": str(self._capital.free),
            "total_capital": str(self._capital.total),
            "realized_pnl_today": str(self.realized_pnl_today()),
            "realized_pnl_alltime": str(self._realized_pnl_alltime),
            "total_resolved": len(self._resolved),
        }

    def count_by_side(self, side: str) -> int:
        """Count open positions on a given side ('Up' or 'Down')."""
        return sum(1 for p in self._open.values() if p.side == side)

    def consecutive_losses(self) -> int:
        """Count consecutive losses from the most recent resolved positions."""
        count = 0
        for pos in reversed(self._resolved):
            if pos.realized_pnl is not None and pos.realized_pnl < 0:
                count += 1
            else:
                break
        return count
