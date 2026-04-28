"""
Risk manager — pre-trade gating and kill switch.

The executor calls check() before every order. Returns approve/reject
with a reason string. The kill switch cancels all trading and requires
manual reset.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Callable, Awaitable, Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config.settings import (
    MAX_TRADE_SIZE_USDC,
    MAX_DEPLOYED_CAPITAL,
    DAILY_LOSS_LIMIT,
    MAX_CONSECUTIVE_LOSSES,
    MAX_OPEN_POSITIONS,
    MAX_POSITIONS_PER_SIDE,
    MAX_TRADES_PER_DAY,
    KILL_SWITCH_MAX_LOSS,
    MAX_DIRECTIONAL_EXPOSURE,
    MAX_CAPITAL_PER_MARKET,
    MAX_LOSS_PER_MARKET,
)
from src.risk.capital import CapitalTracker
from src.execution.position_tracker import PositionTracker

logger = logging.getLogger(__name__)

# Optional async callback for kill switch alerts
AlertCallback = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class RiskDecision:
    """Result of a pre-trade risk check."""
    approved: bool
    reason: str


class RiskManager:
    """
    Pre-trade risk gating.

    Usage:
        risk = RiskManager(capital, positions)
        decision = risk.check(trade_size, side)
        if not decision.approved:
            log(decision.reason)
            return

        # ... place order ...
    """

    def __init__(
        self,
        capital: CapitalTracker,
        positions: PositionTracker,
        on_alert: Optional[AlertCallback] = None,
        inventory=None,  # Optional InventoryTracker for MM directional exposure checks
    ):
        self._capital = capital
        self._positions = positions
        self._on_alert = on_alert
        self._inventory = inventory
        self._kill_switch_active = False
        self._kill_switch_reason: Optional[str] = None
        self._trades_today: int = 0
        self._trades_today_date: Optional[str] = None
        self._flagged_markets: set[str] = set()  # markets flagged for excessive loss

    # -- Public API ----------------------------------------------------------

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch_active

    @property
    def kill_switch_reason(self) -> Optional[str]:
        return self._kill_switch_reason

    def check(self, trade_size: Decimal, side: str) -> RiskDecision:
        """
        Pre-trade risk check. Returns approved or rejected with reason.

        Args:
            trade_size: Total cost of the proposed trade (price * size + fees).
            side: "yes"/"no" (Kalshi) or "Up"/"Down" (legacy).

        Returns:
            RiskDecision with approved=True/False and reason.
        """
        # 1. Kill switch
        if self._kill_switch_active:
            return RiskDecision(False, f"kill_switch_active: {self._kill_switch_reason}")

        # 2. Trade size limit
        if trade_size > MAX_TRADE_SIZE_USDC:
            return RiskDecision(
                False,
                f"trade_size_exceeded: {trade_size} > {MAX_TRADE_SIZE_USDC}",
            )

        # 3. Deployed capital limit
        current_deployed = self._positions.deployed_capital
        if current_deployed + trade_size > MAX_DEPLOYED_CAPITAL:
            return RiskDecision(
                False,
                f"deployed_capital_exceeded: {current_deployed} + {trade_size} > {MAX_DEPLOYED_CAPITAL}",
            )

        # 4. Free capital check
        if trade_size > self._capital.free:
            return RiskDecision(
                False,
                f"insufficient_capital: need {trade_size}, free {self._capital.free}",
            )

        # 5. Daily loss limit
        daily_pnl = self._positions.realized_pnl_today()
        if daily_pnl < -DAILY_LOSS_LIMIT:
            return RiskDecision(
                False,
                f"daily_loss_exceeded: {daily_pnl} < -{DAILY_LOSS_LIMIT}",
            )

        # 6. Consecutive losses
        consec = self._positions.consecutive_losses()
        if consec >= MAX_CONSECUTIVE_LOSSES:
            return RiskDecision(
                False,
                f"consecutive_losses_exceeded: {consec} >= {MAX_CONSECUTIVE_LOSSES}",
            )

        # 7. Max open positions
        if self._positions.open_count >= MAX_OPEN_POSITIONS:
            return RiskDecision(
                False,
                f"max_positions_exceeded: {self._positions.open_count} >= {MAX_OPEN_POSITIONS}",
            )

        # 8. Max positions per side
        side_count = self._positions.count_by_side(side)
        if side_count >= MAX_POSITIONS_PER_SIDE:
            return RiskDecision(
                False,
                f"max_positions_per_side_exceeded: {side} has {side_count} >= {MAX_POSITIONS_PER_SIDE}",
            )

        # 9. Daily trade count
        self._rotate_daily_counter()
        if self._trades_today >= MAX_TRADES_PER_DAY:
            return RiskDecision(
                False,
                f"max_trades_per_day_exceeded: {self._trades_today} >= {MAX_TRADES_PER_DAY}",
            )

        # 10. Auto kill switch: cumulative loss
        alltime_pnl = self._positions.realized_pnl_alltime
        if alltime_pnl < -KILL_SWITCH_MAX_LOSS:
            self.trigger_kill_switch(
                f"cumulative_loss_exceeded: {alltime_pnl} < -{KILL_SWITCH_MAX_LOSS}"
            )
            return RiskDecision(False, f"kill_switch_triggered: cumulative loss {alltime_pnl}")

        # 11. Directional exposure limit (MM-specific, side-aware)
        # When breached, block the overweight side but allow the underweight
        # side so the bot can self-correct instead of locking up completely.
        if self._inventory is not None:
            exposure = self._inventory.get_total_exposure()
            if exposure.total_directional_exposure > MAX_DIRECTIONAL_EXPOSURE:
                # Determine overweight direction (total_up_tokens = yes, total_down_tokens = no)
                if exposure.total_up_tokens > exposure.total_down_tokens:
                    overweight_side = "yes"
                elif exposure.total_down_tokens > exposure.total_up_tokens:
                    overweight_side = "no"
                else:
                    overweight_side = None

                # Normalize incoming side for comparison
                side_normalized = {"Up": "yes", "Down": "no"}.get(side, side)
                if overweight_side and side_normalized == overweight_side:
                    return RiskDecision(
                        False,
                        f"directional_exposure_exceeded: "
                        f"{exposure.total_directional_exposure} > {MAX_DIRECTIONAL_EXPOSURE} "
                        f"(blocking overweight side {overweight_side})",
                    )
                # Allow orders on the underweight side to rebalance
                logger.info(
                    "Directional exposure %.2f > limit — allowing %s (underweight) to rebalance",
                    exposure.total_directional_exposure, side,
                )

        return RiskDecision(True, "approved")

    def record_trade(self):
        """Increment daily trade counter. Call after a successful fill."""
        self._rotate_daily_counter()
        self._trades_today += 1

    def trigger_kill_switch(self, reason: str):
        """
        Activate the kill switch. Blocks all new trades.

        This does NOT cancel open orders (the executor should handle that).
        Requires manual reset via reset_kill_switch().
        """
        self._kill_switch_active = True
        self._kill_switch_reason = reason
        logger.critical("KILL SWITCH ACTIVATED: %s", reason)

        if self._on_alert:
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._on_alert(f"KILL SWITCH: {reason}"))
            except RuntimeError:
                pass

    def reset_kill_switch(self):
        """Manual reset of the kill switch."""
        logger.warning(
            "Kill switch manually reset (was: %s)", self._kill_switch_reason
        )
        self._kill_switch_active = False
        self._kill_switch_reason = None

    # -- Market-making specific checks ----------------------------------------

    def check_market_capital(self, market_id: str) -> RiskDecision:
        """Check if a single market's capital usage exceeds the per-market limit.

        Args:
            market_id: The market's condition ID.

        Returns:
            RiskDecision — rejected if the market's position cost exceeds MAX_CAPITAL_PER_MARKET.
        """
        if self._inventory is None:
            return RiskDecision(True, "approved")

        position = self._inventory.get_position(market_id)
        if position is None or not position.has_position:
            return RiskDecision(True, "approved")

        if position.total_cost > MAX_CAPITAL_PER_MARKET:
            return RiskDecision(
                False,
                f"market_capital_exceeded: {market_id} cost "
                f"{position.total_cost} > {MAX_CAPITAL_PER_MARKET}",
            )
        return RiskDecision(True, "approved")

    def check_market_loss(self, market_id: str, realized_pnl: Decimal) -> None:
        """Flag a market if its realized loss exceeds MAX_LOSS_PER_MARKET.

        This is an informational check — logs a warning and tracks the market
        but does not block trading. Call after market resolution.

        Args:
            market_id: The resolved market's condition ID.
            realized_pnl: The realized P&L from this market.
        """
        if realized_pnl < -MAX_LOSS_PER_MARKET:
            self._flagged_markets.add(market_id)
            logger.warning(
                "MARKET LOSS FLAG: %s lost %s (threshold -%s)",
                market_id, realized_pnl, MAX_LOSS_PER_MARKET,
            )

    @property
    def flagged_markets(self) -> set[str]:
        """Markets flagged for exceeding the per-market loss threshold."""
        return set(self._flagged_markets)

    # -- Internal ------------------------------------------------------------

    def _rotate_daily_counter(self):
        """Reset trade counter if the date has changed."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._trades_today_date != today:
            self._trades_today = 0
            self._trades_today_date = today
