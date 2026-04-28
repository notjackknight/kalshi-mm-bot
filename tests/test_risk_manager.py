"""Tests for the risk manager (re-parameterized for market making)."""

import os
import sys
import unittest
from decimal import Decimal
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.risk.capital import CapitalTracker
from src.execution.position_tracker import PositionTracker
from src.engine.inventory import InventoryTracker
from src.risk.risk_manager import RiskManager


class TestRiskManagerApproval(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("5000"))
        self.positions = PositionTracker(self.capital)
        self.risk = RiskManager(self.capital, self.positions)

    def test_approves_normal_trade(self):
        decision = self.risk.check(Decimal("40"), "Up")
        self.assertTrue(decision.approved)
        self.assertEqual(decision.reason, "approved")


class TestRiskManagerKillSwitch(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("5000"))
        self.positions = PositionTracker(self.capital)
        self.risk = RiskManager(self.capital, self.positions)

    def test_kill_switch_blocks_trades(self):
        self.risk.trigger_kill_switch("manual test")
        decision = self.risk.check(Decimal("10"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("kill_switch_active", decision.reason)

    def test_kill_switch_property(self):
        self.assertFalse(self.risk.kill_switch_active)
        self.risk.trigger_kill_switch("test reason")
        self.assertTrue(self.risk.kill_switch_active)
        self.assertEqual(self.risk.kill_switch_reason, "test reason")

    def test_reset_kill_switch(self):
        self.risk.trigger_kill_switch("test")
        self.risk.reset_kill_switch()
        self.assertFalse(self.risk.kill_switch_active)
        decision = self.risk.check(Decimal("10"), "Up")
        self.assertTrue(decision.approved)


class TestRiskManagerTradeSize(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("5000"))
        self.positions = PositionTracker(self.capital)
        self.risk = RiskManager(self.capital, self.positions)

    def test_rejects_oversized_trade(self):
        # MAX_TRADE_SIZE_USDC = $50
        decision = self.risk.check(Decimal("51"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("trade_size_exceeded", decision.reason)

    def test_allows_max_size_trade(self):
        decision = self.risk.check(Decimal("50"), "Up")
        self.assertTrue(decision.approved)


class TestRiskManagerDeployedCapital(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("15000"))
        self.positions = PositionTracker(self.capital)
        self.risk = RiskManager(self.capital, self.positions)

    def test_rejects_when_deployed_would_exceed_max(self):
        # MAX_DEPLOYED_CAPITAL = $10,000
        positions = MagicMock()
        positions.deployed_capital = Decimal("9990")
        positions.realized_pnl_today.return_value = Decimal("0")
        positions.consecutive_losses.return_value = 0
        positions.open_count = 0
        positions.count_by_side.return_value = 0
        positions.realized_pnl_alltime = Decimal("0")

        risk = RiskManager(self.capital, positions)
        # deployed=9990 + trade=20 = 10010 > MAX_DEPLOYED=10000
        decision = risk.check(Decimal("20"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("deployed_capital_exceeded", decision.reason)

    def test_allows_trade_within_deployed_limit(self):
        positions = MagicMock()
        positions.deployed_capital = Decimal("9000")
        positions.realized_pnl_today.return_value = Decimal("0")
        positions.consecutive_losses.return_value = 0
        positions.open_count = 0
        positions.count_by_side.return_value = 0
        positions.realized_pnl_alltime = Decimal("0")

        risk = RiskManager(self.capital, positions)
        # deployed=9000 + trade=50 = 9050 < MAX_DEPLOYED=10000
        decision = risk.check(Decimal("50"), "Up")
        self.assertTrue(decision.approved)


class TestRiskManagerInsufficientCapital(unittest.TestCase):
    def test_rejects_when_not_enough_free(self):
        capital = CapitalTracker(Decimal("30"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        decision = risk.check(Decimal("31"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("insufficient_capital", decision.reason)


class TestRiskManagerDailyLoss(unittest.TestCase):
    def test_rejects_after_daily_loss_exceeded(self):
        # DAILY_LOSS_LIMIT = $500
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        # Each loss: (0 - 0.85 - 0.002) * 30 = -25.56
        # Need 20 losses to exceed $500 (20 * 25.56 = 511.2)
        for i in range(20):
            positions.open_position(
                f"c{i}", f"t{i}", "Up", Decimal("0.85"), Decimal("30"),
                Decimal("0.002"), f"O{i}",
            )
            positions.resolve(f"c{i}", won=False)

        decision = risk.check(Decimal("10"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("daily_loss_exceeded", decision.reason)


class TestRiskManagerConsecutiveLosses(unittest.TestCase):
    def test_rejects_after_consecutive_losses(self):
        # MAX_CONSECUTIVE_LOSSES = 20
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        for i in range(20):
            positions.open_position(
                f"c{i}", f"t{i}", "Up", Decimal("0.10"), Decimal("5"),
                Decimal("0.001"), f"O{i}",
            )
            positions.resolve(f"c{i}", won=False)

        decision = risk.check(Decimal("10"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("consecutive_losses_exceeded", decision.reason)

    def test_allows_below_consecutive_loss_limit(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        for i in range(19):
            positions.open_position(
                f"c{i}", f"t{i}", "Up", Decimal("0.10"), Decimal("5"),
                Decimal("0.001"), f"O{i}",
            )
            positions.resolve(f"c{i}", won=False)

        decision = risk.check(Decimal("10"), "Up")
        self.assertTrue(decision.approved)


class TestRiskManagerMaxPositions(unittest.TestCase):
    def test_rejects_when_max_positions_reached(self):
        # MAX_OPEN_POSITIONS = 100
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        for i in range(100):
            positions.open_position(
                f"c{i}", f"t{i}", "Up", Decimal("0.10"), Decimal("5"),
                Decimal("0.001"), f"O{i}",
            )

        decision = risk.check(Decimal("10"), "Down")
        self.assertFalse(decision.approved)
        self.assertIn("max_positions_exceeded", decision.reason)

    def test_allows_below_max_positions(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        for i in range(99):
            positions.open_position(
                f"c{i}", f"t{i}", "Up", Decimal("0.10"), Decimal("5"),
                Decimal("0.001"), f"O{i}",
            )

        decision = risk.check(Decimal("10"), "Down")
        self.assertTrue(decision.approved)


class TestRiskManagerMaxPerSide(unittest.TestCase):
    def test_rejects_when_side_limit_reached(self):
        # MAX_POSITIONS_PER_SIDE = 50
        capital = CapitalTracker(Decimal("50000"))
        positions = MagicMock()
        positions.deployed_capital = Decimal("100")
        positions.realized_pnl_today.return_value = Decimal("0")
        positions.consecutive_losses.return_value = 0
        positions.open_count = 0
        positions.count_by_side.return_value = 50  # at limit
        positions.realized_pnl_alltime = Decimal("0")

        risk = RiskManager(capital, positions)
        decision = risk.check(Decimal("10"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("max_positions_per_side_exceeded", decision.reason)

    def test_allows_below_side_limit(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = MagicMock()
        positions.deployed_capital = Decimal("100")
        positions.realized_pnl_today.return_value = Decimal("0")
        positions.consecutive_losses.return_value = 0
        positions.open_count = 0
        positions.count_by_side.return_value = 49  # under limit
        positions.realized_pnl_alltime = Decimal("0")

        risk = RiskManager(capital, positions)
        decision = risk.check(Decimal("10"), "Up")
        self.assertTrue(decision.approved)


class TestRiskManagerDailyTradeCount(unittest.TestCase):
    def test_rejects_after_max_trades_per_day(self):
        # MAX_TRADES_PER_DAY = 5000
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        for i in range(5000):
            risk.record_trade()

        decision = risk.check(Decimal("10"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("max_trades_per_day_exceeded", decision.reason)


class TestRiskManagerCumulativeLossKillSwitch(unittest.TestCase):
    def test_auto_triggers_kill_switch_on_cumulative_loss(self):
        # KILL_SWITCH_MAX_LOSS = $1000
        # Use a mock to isolate the cumulative loss check from the daily loss check
        capital = CapitalTracker(Decimal("50000"))
        positions = MagicMock()
        positions.deployed_capital = Decimal("0")
        positions.realized_pnl_today.return_value = Decimal("0")  # bypass daily loss
        positions.consecutive_losses.return_value = 0
        positions.open_count = 0
        positions.count_by_side.return_value = 0
        positions.realized_pnl_alltime = Decimal("-1100")  # exceeds $1000

        risk = RiskManager(capital, positions)
        decision = risk.check(Decimal("5"), "Up")
        self.assertFalse(decision.approved)
        self.assertTrue(risk.kill_switch_active)
        self.assertIn("cumulative_loss_exceeded", risk.kill_switch_reason)


# ---------------------------------------------------------------------------
# Market-making specific tests
# ---------------------------------------------------------------------------

class TestDirectionalExposureCheck(unittest.TestCase):
    """Test the directional exposure risk check (check #11)."""

    def test_rejects_when_directional_exposure_exceeded(self):
        # MAX_DIRECTIONAL_EXPOSURE = $2000
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        inventory = InventoryTracker()
        risk = RiskManager(capital, positions, inventory=inventory)

        # Only Up tokens filled = all unmatched directional exposure
        # 10 markets * 500 tokens @ $0.50 = $2500 exposure
        for i in range(10):
            inventory.record_fill(f"m{i}", "Up", Decimal("500"), Decimal("0.50"))

        decision = risk.check(Decimal("10"), "Up")
        self.assertFalse(decision.approved)
        self.assertIn("directional_exposure_exceeded", decision.reason)

    def test_allows_when_directional_exposure_within_limit(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        inventory = InventoryTracker()
        risk = RiskManager(capital, positions, inventory=inventory)

        # Balanced positions = zero directional exposure
        inventory.record_fill("m1", "Up", Decimal("100"), Decimal("0.48"))
        inventory.record_fill("m1", "Down", Decimal("100"), Decimal("0.45"))

        decision = risk.check(Decimal("10"), "Up")
        self.assertTrue(decision.approved)

    def test_skips_directional_check_without_inventory(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)  # no inventory

        decision = risk.check(Decimal("10"), "Up")
        self.assertTrue(decision.approved)

    def test_moderate_directional_exposure_allowed(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        inventory = InventoryTracker()
        risk = RiskManager(capital, positions, inventory=inventory)

        # 50 unmatched Up tokens per market * $0.48 = ~$24 per market
        # 10 markets = ~$240 total directional exposure
        for i in range(10):
            inventory.record_fill(f"m{i}", "Up", Decimal("100"), Decimal("0.48"))
            inventory.record_fill(f"m{i}", "Down", Decimal("50"), Decimal("0.45"))

        decision = risk.check(Decimal("10"), "Up")
        self.assertTrue(decision.approved)


class TestPerMarketCapitalCheck(unittest.TestCase):
    """Test the per-market capital limit check."""

    def test_rejects_when_market_capital_exceeded(self):
        # MAX_CAPITAL_PER_MARKET = $200
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        inventory = InventoryTracker()
        risk = RiskManager(capital, positions, inventory=inventory)

        # 500 tokens @ $0.48 = $240 cost > $200 limit
        inventory.record_fill("m1", "Up", Decimal("500"), Decimal("0.48"))

        decision = risk.check_market_capital("m1")
        self.assertFalse(decision.approved)
        self.assertIn("market_capital_exceeded", decision.reason)

    def test_allows_when_market_capital_within_limit(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        inventory = InventoryTracker()
        risk = RiskManager(capital, positions, inventory=inventory)

        # 100 tokens @ $0.48 = $48 cost < $200 limit
        inventory.record_fill("m1", "Up", Decimal("100"), Decimal("0.48"))

        decision = risk.check_market_capital("m1")
        self.assertTrue(decision.approved)

    def test_allows_unknown_market(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        inventory = InventoryTracker()
        risk = RiskManager(capital, positions, inventory=inventory)

        decision = risk.check_market_capital("unknown_market")
        self.assertTrue(decision.approved)

    def test_allows_without_inventory(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)  # no inventory

        decision = risk.check_market_capital("m1")
        self.assertTrue(decision.approved)


class TestPerMarketLossFlag(unittest.TestCase):
    """Test per-market loss flagging."""

    def test_flags_market_with_excessive_loss(self):
        # MAX_LOSS_PER_MARKET = $50
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        risk.check_market_loss("m1", Decimal("-60"))
        self.assertIn("m1", risk.flagged_markets)

    def test_does_not_flag_small_loss(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        risk.check_market_loss("m1", Decimal("-30"))
        self.assertNotIn("m1", risk.flagged_markets)

    def test_does_not_flag_profit(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        risk.check_market_loss("m1", Decimal("25"))
        self.assertNotIn("m1", risk.flagged_markets)

    def test_flagged_markets_returns_copy(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        risk.check_market_loss("m1", Decimal("-60"))
        flagged = risk.flagged_markets
        flagged.add("m_fake")
        self.assertNotIn("m_fake", risk.flagged_markets)

    def test_multiple_markets_flagged(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        risk.check_market_loss("m1", Decimal("-60"))
        risk.check_market_loss("m2", Decimal("-55"))
        risk.check_market_loss("m3", Decimal("-10"))  # not flagged
        self.assertEqual(risk.flagged_markets, {"m1", "m2"})

    def test_exactly_at_threshold_not_flagged(self):
        capital = CapitalTracker(Decimal("50000"))
        positions = PositionTracker(capital)
        risk = RiskManager(capital, positions)

        # -$50 exactly is NOT > threshold, so not flagged
        risk.check_market_loss("m1", Decimal("-50"))
        self.assertNotIn("m1", risk.flagged_markets)


if __name__ == "__main__":
    unittest.main()
