"""
Capital tracker — tracks total, deployed, and free capital.

Deducts on fills, adds back on resolutions.
Free capital = total - deployed.
All values are Decimal USDC.
"""

import logging
from decimal import Decimal

logger = logging.getLogger(__name__)


class CapitalTracker:
    """
    Tracks capital allocation.

    Usage:
        cap = CapitalTracker(initial=Decimal("500.00"))
        cap.deploy(Decimal("42.50"))       # bought a position
        cap.release(Decimal("42.50"))      # position resolved, capital returned
        cap.add_pnl(Decimal("7.50"))       # profit from resolution
    """

    def __init__(self, initial: Decimal = Decimal("0")):
        self._total = initial
        self._deployed = Decimal("0")

    @property
    def total(self) -> Decimal:
        return self._total

    @property
    def deployed(self) -> Decimal:
        return self._deployed

    @property
    def free(self) -> Decimal:
        return self._total - self._deployed

    def deploy(self, amount: Decimal):
        """Reserve capital for a new position (on fill)."""
        if amount <= 0:
            raise ValueError(f"Deploy amount must be positive, got {amount}")
        if amount > self.free:
            raise ValueError(
                f"Insufficient free capital: need {amount}, have {self.free}"
            )
        self._deployed += amount
        logger.info(
            "Capital deployed: %s (total=%s, deployed=%s, free=%s)",
            amount, self._total, self._deployed, self.free,
        )

    def release(self, amount: Decimal):
        """Release deployed capital (on resolution)."""
        if amount <= 0:
            raise ValueError(f"Release amount must be positive, got {amount}")
        if amount > self._deployed:
            amount = self._deployed
        self._deployed -= amount
        logger.info(
            "Capital released: %s (total=%s, deployed=%s, free=%s)",
            amount, self._total, self._deployed, self.free,
        )

    def add_pnl(self, pnl: Decimal):
        """Add realized P&L to total capital (positive = profit, negative = loss)."""
        self._total += pnl
        logger.info(
            "P&L applied: %s (total=%s, deployed=%s, free=%s)",
            pnl, self._total, self._deployed, self.free,
        )

    def sync_balance(self, real_balance: Decimal, real_deployed: Decimal = Decimal("0")):
        """Sync internal state with real exchange balance.

        Called on startup and periodically to prevent drift between
        internal tracking and actual Kalshi account state.

        Args:
            real_balance: Actual available balance from Kalshi API.
            real_deployed: Sum of cost basis of open positions on Kalshi.
        """
        old_total = self._total
        old_deployed = self._deployed
        self._total = real_balance + real_deployed
        self._deployed = real_deployed
        logger.info(
            "Capital synced with exchange: total %s->%s, deployed %s->%s, free=%s",
            old_total, self._total, old_deployed, self._deployed, self.free,
        )
