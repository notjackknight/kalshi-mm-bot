"""Tests for the position tracker."""

import os
import sys
import unittest
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.risk.capital import CapitalTracker
from src.execution.position_tracker import PositionTracker


class TestOpenPosition(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("500"))
        self.tracker = PositionTracker(self.capital)

    def test_open_creates_position(self):
        pos = self.tracker.open_position(
            condition_id="cid_001",
            token_id="tok_yes",
            side="Up",
            entry_price=Decimal("0.85"),
            size=Decimal("10"),
            fee_per_share=Decimal("0.00255"),
            order_id="ORD-001",
        )
        self.assertEqual(pos.condition_id, "cid_001")
        self.assertEqual(pos.side, "Up")
        self.assertFalse(pos.resolved)
        self.assertEqual(self.tracker.open_count, 1)

    def test_open_deploys_capital(self):
        self.tracker.open_position(
            condition_id="cid_001",
            token_id="tok_yes",
            side="Up",
            entry_price=Decimal("0.85"),
            size=Decimal("10"),
            fee_per_share=Decimal("0.00255"),
            order_id="ORD-001",
        )
        # total_cost = 0.85 * 10 + 0.00255 * 10 = 8.5 + 0.0255 = 8.5255
        expected_cost = Decimal("0.85") * 10 + Decimal("0.00255") * 10
        self.assertEqual(self.capital.deployed, expected_cost)

    def test_total_cost_calculated(self):
        pos = self.tracker.open_position(
            condition_id="cid_001",
            token_id="tok_yes",
            side="Up",
            entry_price=Decimal("0.80"),
            size=Decimal("50"),
            fee_per_share=Decimal("0.0032"),
            order_id="ORD-001",
        )
        # 0.80 * 50 + 0.0032 * 50 = 40 + 0.16 = 40.16
        self.assertEqual(pos.total_cost, Decimal("40.16"))

    def test_deployed_capital_property(self):
        self.tracker.open_position(
            condition_id="cid_001", token_id="t1", side="Up",
            entry_price=Decimal("0.85"), size=Decimal("10"),
            fee_per_share=Decimal("0.01"), order_id="O1",
        )
        self.tracker.open_position(
            condition_id="cid_002", token_id="t2", side="Down",
            entry_price=Decimal("0.90"), size=Decimal("5"),
            fee_per_share=Decimal("0.005"), order_id="O2",
        )
        # pos1 cost = 8.5 + 0.1 = 8.6
        # pos2 cost = 4.5 + 0.025 = 4.525
        self.assertEqual(
            self.tracker.deployed_capital,
            Decimal("8.6") + Decimal("4.525"),
        )


class TestResolvePosition(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("500"))
        self.tracker = PositionTracker(self.capital)
        self.tracker.open_position(
            condition_id="cid_001",
            token_id="tok_yes",
            side="Up",
            entry_price=Decimal("0.85"),
            size=Decimal("10"),
            fee_per_share=Decimal("0.00255"),
            order_id="ORD-001",
        )

    def test_resolve_win(self):
        pos = self.tracker.resolve("cid_001", won=True)
        self.assertIsNotNone(pos)
        self.assertTrue(pos.resolved)
        self.assertEqual(pos.resolution_payout, Decimal("1.00"))
        # pnl = (1.00 - 0.85 - 0.00255) * 10 = 0.14745 * 10 = 1.4745
        expected_pnl = (Decimal("1.00") - Decimal("0.85") - Decimal("0.00255")) * 10
        self.assertEqual(pos.realized_pnl, expected_pnl)
        self.assertEqual(self.tracker.open_count, 0)

    def test_resolve_loss(self):
        pos = self.tracker.resolve("cid_001", won=False)
        self.assertIsNotNone(pos)
        self.assertEqual(pos.resolution_payout, Decimal("0.00"))
        # pnl = (0 - 0.85 - 0.00255) * 10 = -8.5255
        expected_pnl = (Decimal("0") - Decimal("0.85") - Decimal("0.00255")) * 10
        self.assertEqual(pos.realized_pnl, expected_pnl)

    def test_resolve_unknown_returns_none(self):
        result = self.tracker.resolve("nonexistent", won=True)
        self.assertIsNone(result)

    def test_resolve_releases_capital(self):
        total_cost = Decimal("0.85") * 10 + Decimal("0.00255") * 10
        self.assertEqual(self.capital.deployed, total_cost)

        self.tracker.resolve("cid_001", won=True)
        self.assertEqual(self.capital.deployed, Decimal("0"))

    def test_resolve_applies_pnl_to_capital(self):
        initial = self.capital.total
        pos = self.tracker.resolve("cid_001", won=True)
        self.assertEqual(self.capital.total, initial + pos.realized_pnl)

    def test_resolved_appears_in_list(self):
        self.tracker.resolve("cid_001", won=True)
        self.assertEqual(len(self.tracker.resolved_positions), 1)


class TestPnLTracking(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("500"))
        self.tracker = PositionTracker(self.capital)

    def test_alltime_pnl_accumulates(self):
        self.tracker.open_position(
            "c1", "t1", "Up", Decimal("0.85"), Decimal("10"),
            Decimal("0.002"), "O1",
        )
        self.tracker.open_position(
            "c2", "t2", "Down", Decimal("0.80"), Decimal("5"),
            Decimal("0.003"), "O2",
        )
        pos1 = self.tracker.resolve("c1", won=True)
        pos2 = self.tracker.resolve("c2", won=False)
        expected = pos1.realized_pnl + pos2.realized_pnl
        self.assertEqual(self.tracker.realized_pnl_alltime, expected)

    def test_realized_pnl_today(self):
        self.tracker.open_position(
            "c1", "t1", "Up", Decimal("0.85"), Decimal("10"),
            Decimal("0.002"), "O1",
        )
        pos = self.tracker.resolve("c1", won=True)
        self.assertEqual(self.tracker.realized_pnl_today(), pos.realized_pnl)


class TestConsecutiveLosses(unittest.TestCase):
    def setUp(self):
        self.capital = CapitalTracker(Decimal("500"))
        self.tracker = PositionTracker(self.capital)

    def test_no_resolved_zero_losses(self):
        self.assertEqual(self.tracker.consecutive_losses(), 0)

    def test_consecutive_losses_counted(self):
        for i in range(3):
            self.tracker.open_position(
                f"c{i}", f"t{i}", "Up", Decimal("0.85"), Decimal("5"),
                Decimal("0.002"), f"O{i}",
            )
            self.tracker.resolve(f"c{i}", won=False)
        self.assertEqual(self.tracker.consecutive_losses(), 3)

    def test_win_breaks_streak(self):
        for i in range(2):
            self.tracker.open_position(
                f"c{i}", f"t{i}", "Up", Decimal("0.85"), Decimal("5"),
                Decimal("0.002"), f"O{i}",
            )
            self.tracker.resolve(f"c{i}", won=False)

        self.tracker.open_position(
            "c_win", "t_w", "Up", Decimal("0.85"), Decimal("5"),
            Decimal("0.002"), "O_w",
        )
        self.tracker.resolve("c_win", won=True)

        self.assertEqual(self.tracker.consecutive_losses(), 0)


class TestCountBySide(unittest.TestCase):
    def test_count_sides(self):
        capital = CapitalTracker(Decimal("500"))
        tracker = PositionTracker(capital)
        tracker.open_position("c1", "t1", "Up", Decimal("0.85"), Decimal("5"),
                              Decimal("0.002"), "O1")
        tracker.open_position("c2", "t2", "Down", Decimal("0.80"), Decimal("5"),
                              Decimal("0.003"), "O2")
        tracker.open_position("c3", "t3", "Up", Decimal("0.90"), Decimal("5"),
                              Decimal("0.001"), "O3")
        self.assertEqual(tracker.count_by_side("Up"), 2)
        self.assertEqual(tracker.count_by_side("Down"), 1)


class TestSummary(unittest.TestCase):
    def test_summary_keys(self):
        capital = CapitalTracker(Decimal("500"))
        tracker = PositionTracker(capital)
        s = tracker.summary()
        self.assertIn("open_positions", s)
        self.assertIn("deployed_capital", s)
        self.assertIn("free_capital", s)
        self.assertIn("total_capital", s)
        self.assertIn("realized_pnl_today", s)
        self.assertIn("realized_pnl_alltime", s)
        self.assertIn("total_resolved", s)


if __name__ == "__main__":
    unittest.main()
