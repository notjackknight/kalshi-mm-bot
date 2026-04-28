"""
Tests for the Polymarket feed — multi-asset market discovery.

Tests slug generation, hourly slug formatting, CryptoMarket creation,
backward compatibility (BtcMarket alias), and PolymarketFeed discovery
with mocked Gamma API responses.
"""

import asyncio
import json
import os
import sys
import time
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.feeds.polymarket_feed import (
    CryptoMarket,
    BtcMarket,
    MarketToken,
    TokenBook,
    OrderBook,
    PolymarketFeed,
    generate_window_slugs,
    _align_to_interval,
    _align_to_15m,
    _format_hourly_slug,
    _parse_end_time,
    ASSET_FULL_NAMES,
    RESOLUTION_SOURCES,
    WINDOW_DURATIONS,
)


class TestBtcMarketBackwardCompat(unittest.TestCase):
    """BtcMarket must remain usable as an alias for CryptoMarket."""

    def test_btcmarket_is_cryptomarket(self):
        self.assertIs(BtcMarket, CryptoMarket)

    def test_btcmarket_creates_with_old_fields(self):
        """Existing code that constructs BtcMarket without asset/timeframe still works."""
        mkt = BtcMarket(
            condition_id="cid_test",
            question="Bitcoin Up or Down - test",
            window_open_time=datetime(2026, 3, 8, 12, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 3, 8, 12, 15, tzinfo=timezone.utc),
            slug="btc-updown-15m-123456",
            up_token=MarketToken(token_id="up", outcome="Up", price=Decimal("0.5")),
            down_token=MarketToken(token_id="down", outcome="Down", price=Decimal("0.5")),
        )
        # Defaults for new fields
        self.assertEqual(mkt.asset, "btc")
        self.assertEqual(mkt.timeframe, "15m")
        self.assertEqual(mkt.resolution_source, "chainlink")

    def test_cryptomarket_with_all_fields(self):
        mkt = CryptoMarket(
            condition_id="cid_eth",
            question="Ethereum Up or Down - test",
            window_open_time=datetime(2026, 3, 8, 12, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 3, 8, 12, 15, tzinfo=timezone.utc),
            slug="eth-updown-15m-123456",
            up_token=MarketToken(token_id="up", outcome="Up", price=Decimal("0.5")),
            down_token=MarketToken(token_id="down", outcome="Down", price=Decimal("0.5")),
            asset="eth",
            timeframe="15m",
            resolution_source="chainlink",
        )
        self.assertEqual(mkt.asset, "eth")
        self.assertEqual(mkt.timeframe, "15m")


class TestAlignToInterval(unittest.TestCase):

    def test_align_5m(self):
        dt = datetime(2026, 3, 8, 12, 37, 45, tzinfo=timezone.utc)
        aligned = _align_to_interval(dt, 5)
        self.assertEqual(aligned.minute, 35)
        self.assertEqual(aligned.second, 0)

    def test_align_15m(self):
        dt = datetime(2026, 3, 8, 12, 37, 45, tzinfo=timezone.utc)
        aligned = _align_to_interval(dt, 15)
        self.assertEqual(aligned.minute, 30)

    def test_align_60m(self):
        dt = datetime(2026, 3, 8, 12, 37, 45, tzinfo=timezone.utc)
        aligned = _align_to_interval(dt, 60)
        self.assertEqual(aligned.minute, 0)
        self.assertEqual(aligned.hour, 12)

    def test_align_15m_backward_compat(self):
        """_align_to_15m still works."""
        dt = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        self.assertEqual(_align_to_15m(dt).minute, 15)

    def test_align_on_boundary(self):
        dt = datetime(2026, 3, 8, 12, 30, 0, tzinfo=timezone.utc)
        aligned = _align_to_interval(dt, 15)
        self.assertEqual(aligned.minute, 30)


class TestHourlySlugFormat(unittest.TestCase):

    def test_btc_afternoon(self):
        # 18:00 UTC in March → EDT = 14:00 = 2pm
        dt = datetime(2026, 3, 8, 18, 0, tzinfo=timezone.utc)
        slug = _format_hourly_slug("btc", dt)
        self.assertEqual(slug, "bitcoin-up-or-down-march-8-2pm-et")

    def test_eth_morning(self):
        # 14:00 UTC in March → EDT = 10:00 = 10am
        dt = datetime(2026, 3, 8, 14, 0, tzinfo=timezone.utc)
        slug = _format_hourly_slug("eth", dt)
        self.assertEqual(slug, "ethereum-up-or-down-march-8-10am-et")

    def test_sol_noon(self):
        # 16:00 UTC in March → EDT = 12:00 = 12pm
        dt = datetime(2026, 3, 8, 16, 0, tzinfo=timezone.utc)
        slug = _format_hourly_slug("sol", dt)
        self.assertEqual(slug, "solana-up-or-down-march-8-12pm-et")

    def test_xrp_uses_short_name(self):
        dt = datetime(2026, 3, 8, 18, 0, tzinfo=timezone.utc)
        slug = _format_hourly_slug("xrp", dt)
        self.assertEqual(slug, "xrp-up-or-down-march-8-2pm-et")

    def test_no_leading_zero_on_day(self):
        # Day 3 should be "3" not "03"
        dt = datetime(2026, 3, 3, 18, 0, tzinfo=timezone.utc)
        slug = _format_hourly_slug("btc", dt)
        self.assertIn("-3-", slug)
        self.assertNotIn("-03-", slug)

    def test_winter_time_est(self):
        # January → EST (UTC-5): 18:00 UTC = 1pm ET
        dt = datetime(2026, 1, 15, 18, 0, tzinfo=timezone.utc)
        slug = _format_hourly_slug("btc", dt)
        self.assertEqual(slug, "bitcoin-up-or-down-january-15-1pm-et")


class TestGenerateWindowSlugs(unittest.TestCase):

    def test_btc_15m_only(self):
        """Original single-asset behavior: only BTC 15m."""
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        slugs = generate_window_slugs(now, assets=["btc"], timeframes=["15m"])
        # range(-1, 6) = 7 windows: -15m through +75m in 15m steps
        self.assertEqual(len(slugs), 7)
        for slug, ws, asset, tf in slugs:
            self.assertTrue(slug.startswith("btc-updown-15m-"))
            self.assertEqual(asset, "btc")
            self.assertEqual(tf, "15m")

    def test_all_12_combos(self):
        """All 4 assets x 3 timeframes produce slugs."""
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        assets = ["btc", "eth", "sol", "xrp"]
        timeframes = ["5m", "15m", "1h"]
        slugs = generate_window_slugs(now, assets=assets, timeframes=timeframes)
        # Check we have slugs for each combo
        seen_combos = set()
        for slug, ws, asset, tf in slugs:
            seen_combos.add((asset, tf))
        self.assertEqual(len(seen_combos), 12)

    def test_5m_slug_format(self):
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        slugs = generate_window_slugs(now, assets=["eth"], timeframes=["5m"])
        for slug, ws, asset, tf in slugs:
            self.assertTrue(slug.startswith("eth-updown-5m-"), f"Bad slug: {slug}")
            self.assertEqual(asset, "eth")
            self.assertEqual(tf, "5m")

    def test_hourly_slug_format(self):
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        slugs = generate_window_slugs(now, assets=["sol"], timeframes=["1h"])
        for slug, ws, asset, tf in slugs:
            self.assertTrue(slug.startswith("solana-up-or-down-"), f"Bad slug: {slug}")
            self.assertEqual(asset, "sol")
            self.assertEqual(tf, "1h")

    def test_5m_window_count(self):
        """5m generates 14 windows (-1 through +12)."""
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        slugs = generate_window_slugs(now, assets=["btc"], timeframes=["5m"])
        self.assertEqual(len(slugs), 14)

    def test_15m_window_count(self):
        """15m generates 7 windows (-1 through +5)."""
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        slugs = generate_window_slugs(now, assets=["btc"], timeframes=["15m"])
        self.assertEqual(len(slugs), 7)

    def test_1h_window_count(self):
        """1h generates 4 windows (-1 through +2)."""
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        slugs = generate_window_slugs(now, assets=["btc"], timeframes=["1h"])
        self.assertEqual(len(slugs), 4)

    def test_slug_uniqueness(self):
        """All generated slugs should be unique."""
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        slugs = generate_window_slugs(
            now, assets=["btc", "eth", "sol", "xrp"],
            timeframes=["5m", "15m", "1h"],
        )
        slug_strs = [s[0] for s in slugs]
        self.assertEqual(len(slug_strs), len(set(slug_strs)))

    def test_windows_are_chronological(self):
        """Within each asset/timeframe combo, windows should be in order."""
        now = datetime(2026, 3, 8, 12, 22, tzinfo=timezone.utc)
        for asset in ["btc", "eth"]:
            for tf in ["5m", "15m", "1h"]:
                slugs = generate_window_slugs(now, assets=[asset], timeframes=[tf])
                times = [ws for _, ws, _, _ in slugs]
                self.assertEqual(times, sorted(times), f"Not sorted: {asset}/{tf}")


class TestResolutionSources(unittest.TestCase):

    def test_5m_uses_chainlink(self):
        self.assertEqual(RESOLUTION_SOURCES["5m"], "chainlink")

    def test_15m_uses_chainlink(self):
        self.assertEqual(RESOLUTION_SOURCES["15m"], "chainlink")

    def test_1h_uses_binance(self):
        self.assertEqual(RESOLUTION_SOURCES["1h"], "binance")


class TestParseEndTime(unittest.TestCase):

    def test_z_suffix(self):
        dt = _parse_end_time("2026-03-08T13:30:00Z")
        self.assertEqual(dt.hour, 13)
        self.assertEqual(dt.minute, 30)

    def test_invalid_returns_none(self):
        self.assertIsNone(_parse_end_time("not-a-date"))
        self.assertIsNone(_parse_end_time(None))


class TestPolymarketFeedInit(unittest.TestCase):

    def test_default_assets_and_timeframes(self):
        feed = PolymarketFeed()
        self.assertEqual(feed._assets, ["btc"])
        self.assertEqual(feed._timeframes, ["15m", "1h"])

    def test_custom_assets(self):
        feed = PolymarketFeed(assets=["btc"], timeframes=["15m"])
        self.assertEqual(feed._assets, ["btc"])
        self.assertEqual(feed._timeframes, ["15m"])

    def test_empty_markets_initially(self):
        feed = PolymarketFeed()
        self.assertEqual(feed.active_market_count, 0)
        self.assertEqual(feed.markets, {})


class TestPolymarketFeedDiscovery(unittest.TestCase):
    """Test discovery with mocked HTTP responses."""

    def _make_gamma_response(self, slug, condition_id, asset="btc", end_date="2026-03-08T13:30:00Z"):
        """Create a mock Gamma API response."""
        return [{
            "conditionId": condition_id,
            "question": f"{asset.upper()} Up or Down - test",
            "slug": slug,
            "endDate": end_date,
            "clobTokenIds": json.dumps(["up_token_123", "down_token_456"]),
            "outcomes": json.dumps(["Up", "Down"]),
            "outcomePrices": json.dumps(["0.55", "0.45"]),
        }]

    def test_fetch_market_by_slug_creates_cryptomarket(self):
        """_fetch_market_by_slug returns a CryptoMarket with correct fields."""
        async def _run():
            feed = PolymarketFeed(assets=["eth"], timeframes=["15m"])
            feed._session = MagicMock()

            response_data = self._make_gamma_response(
                "eth-updown-15m-123456", "cid_eth_001", "eth"
            )

            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value=response_data)
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)
            feed._session.get = MagicMock(return_value=mock_resp)

            window_start = datetime(2026, 3, 8, 12, 0, tzinfo=timezone.utc)
            mkt = await feed._fetch_market_by_slug(
                "eth-updown-15m-123456", window_start, "eth", "15m"
            )

            self.assertIsNotNone(mkt)
            self.assertIsInstance(mkt, CryptoMarket)
            self.assertEqual(mkt.asset, "eth")
            self.assertEqual(mkt.timeframe, "15m")
            self.assertEqual(mkt.resolution_source, "chainlink")
            self.assertEqual(mkt.condition_id, "cid_eth_001")
            self.assertEqual(mkt.up_token.outcome, "Up")
            self.assertEqual(mkt.down_token.outcome, "Down")

        asyncio.run(_run())

    def test_fetch_market_hourly_gets_binance_resolution(self):
        """Hourly markets should have resolution_source='binance'."""
        async def _run():
            feed = PolymarketFeed(assets=["btc"], timeframes=["1h"])
            feed._session = MagicMock()

            response_data = self._make_gamma_response(
                "bitcoin-up-or-down-march-8-1pm-et", "cid_btc_1h",
            )

            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value=response_data)
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)
            feed._session.get = MagicMock(return_value=mock_resp)

            window_start = datetime(2026, 3, 8, 18, 0, tzinfo=timezone.utc)
            mkt = await feed._fetch_market_by_slug(
                "bitcoin-up-or-down-march-8-1pm-et", window_start, "btc", "1h"
            )

            self.assertIsNotNone(mkt)
            self.assertEqual(mkt.resolution_source, "binance")
            self.assertEqual(mkt.timeframe, "1h")

        asyncio.run(_run())

    def test_fetch_market_404_returns_none(self):
        async def _run():
            feed = PolymarketFeed()
            feed._session = MagicMock()

            mock_resp = AsyncMock()
            mock_resp.status = 404
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)
            feed._session.get = MagicMock(return_value=mock_resp)

            window_start = datetime(2026, 3, 8, 12, 0, tzinfo=timezone.utc)
            mkt = await feed._fetch_market_by_slug(
                "btc-updown-15m-999999", window_start, "btc", "15m"
            )
            self.assertIsNone(mkt)

        asyncio.run(_run())

    def test_fetch_market_empty_response_returns_none(self):
        async def _run():
            feed = PolymarketFeed()
            feed._session = MagicMock()

            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value=[])
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)
            feed._session.get = MagicMock(return_value=mock_resp)

            mkt = await feed._fetch_market_by_slug(
                "btc-updown-15m-999999",
                datetime(2026, 3, 8, 12, 0, tzinfo=timezone.utc),
                "btc", "15m",
            )
            self.assertIsNone(mkt)

        asyncio.run(_run())


class TestActiveMarketGrouping(unittest.TestCase):

    def _make_market(self, cid, asset, timeframe):
        return CryptoMarket(
            condition_id=cid,
            question=f"{asset} test",
            window_open_time=datetime(2026, 3, 8, 12, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 3, 8, 12, 15, tzinfo=timezone.utc),
            slug=f"{asset}-test-{cid}",
            up_token=MarketToken(token_id="up", outcome="Up", price=Decimal("0.5")),
            down_token=MarketToken(token_id="down", outcome="Down", price=Decimal("0.5")),
            asset=asset,
            timeframe=timeframe,
        )

    def test_group_by_asset(self):
        feed = PolymarketFeed()
        feed._markets = {
            "c1": self._make_market("c1", "btc", "15m"),
            "c2": self._make_market("c2", "btc", "5m"),
            "c3": self._make_market("c3", "eth", "15m"),
        }
        by_asset = feed.active_markets_by_asset()
        self.assertEqual(len(by_asset["btc"]), 2)
        self.assertEqual(len(by_asset["eth"]), 1)

    def test_group_by_timeframe(self):
        feed = PolymarketFeed()
        feed._markets = {
            "c1": self._make_market("c1", "btc", "15m"),
            "c2": self._make_market("c2", "eth", "15m"),
            "c3": self._make_market("c3", "btc", "5m"),
        }
        by_tf = feed.active_markets_by_timeframe()
        self.assertEqual(len(by_tf["15m"]), 2)
        self.assertEqual(len(by_tf["5m"]), 1)


class TestAssetFullNames(unittest.TestCase):

    def test_all_assets_have_full_names(self):
        for asset in ["btc", "eth", "sol", "xrp"]:
            self.assertIn(asset, ASSET_FULL_NAMES)

    def test_xrp_stays_xrp(self):
        self.assertEqual(ASSET_FULL_NAMES["xrp"], "xrp")

    def test_btc_is_bitcoin(self):
        self.assertEqual(ASSET_FULL_NAMES["btc"], "bitcoin")


class TestWindowDurations(unittest.TestCase):

    def test_5m_is_5(self):
        self.assertEqual(WINDOW_DURATIONS["5m"], 5)

    def test_15m_is_15(self):
        self.assertEqual(WINDOW_DURATIONS["15m"], 15)

    def test_1h_is_60(self):
        self.assertEqual(WINDOW_DURATIONS["1h"], 60)


if __name__ == "__main__":
    unittest.main()
