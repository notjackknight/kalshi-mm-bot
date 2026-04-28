"""Tests for the capital tracker."""

import os
import sys
import unittest
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.risk.capital import CapitalTracker


class TestCapitalTrackerInit(unittest.TestCase):
    def test_initial_state(self):
        cap = CapitalTracker(Decimal("500"))
        self.assertEqual(cap.total, Decimal("500"))
        self.assertEqual(cap.deployed, Decimal("0"))
        self.assertEqual(cap.free, Decimal("500"))

    def test_default_zero(self):
        cap = CapitalTracker()
        self.assertEqual(cap.total, Decimal("0"))


class TestCapitalDeploy(unittest.TestCase):
    def test_deploy_reduces_free(self):
        cap = CapitalTracker(Decimal("100"))
        cap.deploy(Decimal("40"))
        self.assertEqual(cap.deployed, Decimal("40"))
        self.assertEqual(cap.free, Decimal("60"))
        self.assertEqual(cap.total, Decimal("100"))

    def test_deploy_multiple(self):
        cap = CapitalTracker(Decimal("100"))
        cap.deploy(Decimal("30"))
        cap.deploy(Decimal("20"))
        self.assertEqual(cap.deployed, Decimal("50"))
        self.assertEqual(cap.free, Decimal("50"))

    def test_deploy_exact_free(self):
        cap = CapitalTracker(Decimal("100"))
        cap.deploy(Decimal("100"))
        self.assertEqual(cap.free, Decimal("0"))

    def test_deploy_exceeds_free_raises(self):
        cap = CapitalTracker(Decimal("100"))
        with self.assertRaises(ValueError):
            cap.deploy(Decimal("101"))

    def test_deploy_zero_raises(self):
        cap = CapitalTracker(Decimal("100"))
        with self.assertRaises(ValueError):
            cap.deploy(Decimal("0"))

    def test_deploy_negative_raises(self):
        cap = CapitalTracker(Decimal("100"))
        with self.assertRaises(ValueError):
            cap.deploy(Decimal("-10"))


class TestCapitalRelease(unittest.TestCase):
    def test_release_increases_free(self):
        cap = CapitalTracker(Decimal("100"))
        cap.deploy(Decimal("40"))
        cap.release(Decimal("40"))
        self.assertEqual(cap.deployed, Decimal("0"))
        self.assertEqual(cap.free, Decimal("100"))

    def test_release_partial(self):
        cap = CapitalTracker(Decimal("100"))
        cap.deploy(Decimal("40"))
        cap.release(Decimal("20"))
        self.assertEqual(cap.deployed, Decimal("20"))

    def test_release_capped_at_deployed(self):
        """Releasing more than deployed clamps to deployed amount."""
        cap = CapitalTracker(Decimal("100"))
        cap.deploy(Decimal("30"))
        cap.release(Decimal("50"))  # more than deployed
        self.assertEqual(cap.deployed, Decimal("0"))

    def test_release_zero_raises(self):
        cap = CapitalTracker(Decimal("100"))
        with self.assertRaises(ValueError):
            cap.release(Decimal("0"))


class TestCapitalPnL(unittest.TestCase):
    def test_profit_increases_total(self):
        cap = CapitalTracker(Decimal("100"))
        cap.add_pnl(Decimal("10"))
        self.assertEqual(cap.total, Decimal("110"))
        self.assertEqual(cap.free, Decimal("110"))

    def test_loss_decreases_total(self):
        cap = CapitalTracker(Decimal("100"))
        cap.add_pnl(Decimal("-15"))
        self.assertEqual(cap.total, Decimal("85"))

    def test_deploy_release_pnl_flow(self):
        """Full cycle: deploy -> release -> add profit."""
        cap = CapitalTracker(Decimal("500"))
        cap.deploy(Decimal("42.50"))
        self.assertEqual(cap.free, Decimal("457.50"))

        cap.release(Decimal("42.50"))
        cap.add_pnl(Decimal("7.50"))
        self.assertEqual(cap.total, Decimal("507.50"))
        self.assertEqual(cap.free, Decimal("507.50"))
        self.assertEqual(cap.deployed, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
