"""
Kalshi market discovery and order book feed.

Discovers active crypto markets via REST API:
    GET /trade-api/v2/markets?series_ticker=KXBTC15M&status=open

Polls order books for discovered markets:
    GET /trade-api/v2/markets/{ticker}/orderbook

Key differences from Polymarket:
- Single market per binary outcome (YES/NO), not two separate tokens (Up/Down)
- Book returns only bids for YES and NO sides; asks are implied:
    YES ask = 1.00 - NO best bid
    NO ask = 1.00 - YES best bid
- Arrays sorted ascending — last element = best bid
- No slug generation needed — simple series_ticker query
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Dict, List, Optional

import aiohttp

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config.settings import (
    KALSHI_BASE_URL,
    KALSHI_DEMO_URL,
    KALSHI_USE_DEMO,
    KALSHI_DISCOVERY_INTERVAL_S,
    KALSHI_SERIES_TICKERS,
    ORDERBOOK_POLL_INTERVAL_S,
    SCANNER_ASSETS,
    SCANNER_TIMEFRAMES,
)
from src.auth.kalshi_auth import KalshiAuth

logger = logging.getLogger(__name__)

ZERO = Decimal("0")
ONE = Decimal("1.00")


# ---------------------------------------------------------------------------
# Data classes — Kalshi market model
# ---------------------------------------------------------------------------

@dataclass
class MarketBook:
    """Order book snapshot for a Kalshi market.

    Kalshi returns bids only for YES and NO sides. Asks are implied:
        yes_best_ask = 1.00 - no_best_bid
        no_best_ask = 1.00 - yes_best_bid
    """
    yes_best_bid: Optional[Decimal] = None
    yes_best_bid_size: Optional[Decimal] = None
    no_best_bid: Optional[Decimal] = None
    no_best_bid_size: Optional[Decimal] = None

    @property
    def yes_best_ask(self) -> Optional[Decimal]:
        """Implied YES ask from NO best bid."""
        if self.no_best_bid is not None:
            return ONE - self.no_best_bid
        return None

    @property
    def no_best_ask(self) -> Optional[Decimal]:
        """Implied NO ask from YES best bid."""
        if self.yes_best_bid is not None:
            return ONE - self.yes_best_bid
        return None


@dataclass
class TokenBook:
    """Order book view for one side (YES or NO), compatible with SpreadCalculator.

    Maps Kalshi's single-book model into the BookSide interface that
    the spread calculator and engine expect.
    """
    best_bid: Optional[Decimal] = None
    best_bid_size: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    best_ask_size: Optional[Decimal] = None


@dataclass
class MarketToken:
    """Represents one side (YES/NO) of a Kalshi market.

    Compatible with the engine's expectation of up_token/down_token,
    but using the same ticker for both since Kalshi has a single market.
    """
    token_id: str       # ticker (same for both sides on Kalshi)
    outcome: str        # "yes" or "no"
    price: Decimal      # last known price


@dataclass
class KalshiMarket:
    """A binary crypto market on Kalshi."""
    ticker: str                     # e.g., "KXBTC15M-26JAN060745"
    event_ticker: str               # e.g., "KXBTC15M-26JAN060745" (same as ticker for these)
    condition_id: str               # alias for compatibility (= ticker)
    question: str                   # market title
    window_open_time: datetime      # start of the window
    end_time: datetime              # market close/resolution time
    floor_strike: Optional[Decimal] # BTC strike price for resolution
    asset: str = "btc"
    timeframe: str = "15m"
    resolution_source: str = "cf_benchmarks"
    status: str = "open"
    result: Optional[str] = None    # "yes", "no", or None if unresolved
    fee_multiplier: Decimal = Decimal("0.07")

    # Compatibility aliases for engine (maps Up/Down → YES/NO)
    up_token: MarketToken = field(default_factory=lambda: MarketToken("", "yes", ZERO))
    down_token: MarketToken = field(default_factory=lambda: MarketToken("", "no", ZERO))

    # Order book (single book, two views)
    _book: MarketBook = field(default_factory=MarketBook)
    up_book: TokenBook = field(default_factory=TokenBook)
    down_book: TokenBook = field(default_factory=TokenBook)

    last_updated: float = 0.0
    slug: str = ""  # compatibility — uses ticker as slug

    def update_book_views(self):
        """Update the up_book/down_book TokenBook views from the MarketBook.

        Maps Kalshi YES→Up and NO→Down for engine compatibility.
        """
        b = self._book
        # YES side → "Up" book
        self.up_book.best_bid = b.yes_best_bid
        self.up_book.best_bid_size = b.yes_best_bid_size
        self.up_book.best_ask = b.yes_best_ask
        self.up_book.best_ask_size = b.no_best_bid_size  # implied from NO bids

        # NO side → "Down" book
        self.down_book.best_bid = b.no_best_bid
        self.down_book.best_bid_size = b.no_best_bid_size
        self.down_book.best_ask = b.no_best_ask
        self.down_book.best_ask_size = b.yes_best_bid_size  # implied from YES bids


# For engine compatibility
CryptoMarket = KalshiMarket


# ---------------------------------------------------------------------------
# KalshiFeed — market discovery + book polling
# ---------------------------------------------------------------------------

class KalshiFeed:
    """
    Discovers Kalshi crypto markets and polls their order books.

    Usage:
        auth = KalshiAuth()
        feed = KalshiFeed(auth)
        await feed.start()
        feed.markets  # dict[ticker -> KalshiMarket]
    """

    def __init__(
        self,
        auth: Optional[KalshiAuth] = None,
        assets: Optional[List[str]] = None,
        timeframes: Optional[List[str]] = None,
        use_demo: bool = KALSHI_USE_DEMO,
    ):
        self._auth = auth
        self._use_demo = use_demo
        self._base_url = KALSHI_DEMO_URL if use_demo else KALSHI_BASE_URL
        self._session: Optional[aiohttp.ClientSession] = None
        self._running = False
        self._markets: Dict[str, KalshiMarket] = {}
        self._discovery_task: Optional[asyncio.Task] = None
        self._book_task: Optional[asyncio.Task] = None
        self._assets = assets or list(SCANNER_ASSETS)
        self._timeframes = timeframes or list(SCANNER_TIMEFRAMES)
        # Cache series fee multipliers
        self._fee_multipliers: Dict[str, Decimal] = {}
        # Simple rate limiter: track last request time
        self._last_request_time: float = 0.0
        self._min_request_interval: float = 1.0 / 20  # 20 reads/s

    @property
    def markets(self) -> Dict[str, KalshiMarket]:
        return dict(self._markets)

    @property
    def active_market_count(self) -> int:
        return len(self._markets)

    def active_markets_by_asset(self) -> Dict[str, List[KalshiMarket]]:
        by_asset: Dict[str, List[KalshiMarket]] = {}
        for mkt in self._markets.values():
            by_asset.setdefault(mkt.asset, []).append(mkt)
        return by_asset

    def active_markets_by_timeframe(self) -> Dict[str, List[KalshiMarket]]:
        by_tf: Dict[str, List[KalshiMarket]] = {}
        for mkt in self._markets.values():
            by_tf.setdefault(mkt.timeframe, []).append(mkt)
        return by_tf

    async def start(self):
        """Start discovery + order book polling loops."""
        self._running = True
        self._session = aiohttp.ClientSession()
        logger.info(
            "KalshiFeed starting (assets=%s, timeframes=%s, demo=%s)",
            self._assets, self._timeframes, self._use_demo,
        )

        # Run initial discovery
        await self._discover_markets()

        self._discovery_task = asyncio.create_task(self._discovery_loop())
        self._book_task = asyncio.create_task(self._book_poll_loop())

        await asyncio.gather(
            self._discovery_task, self._book_task, return_exceptions=True,
        )
        logger.info("KalshiFeed stopped")

    async def stop(self):
        self._running = False
        for t in [self._discovery_task, self._book_task]:
            if t:
                t.cancel()
        if self._session:
            await self._session.close()

    # ------------------------------------------------------------------
    # Authenticated request helper
    # ------------------------------------------------------------------

    async def _request(self, method: str, path: str, params: Optional[dict] = None) -> dict:
        """Make an authenticated request to Kalshi API."""
        # Simple rate limiting — wait if we're going too fast
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_request_interval:
            await asyncio.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.time()

        url = f"{self._base_url}{path}"
        headers = {}
        if self._auth:
            headers = self._auth.sign_request(method.upper(), path)

        kwargs = {"headers": headers}
        if params:
            kwargs["params"] = params

        async with self._session.request(method, url, **kwargs) as resp:
            if resp.status != 200:
                logger.debug("Kalshi API %s %s -> %d", method, path, resp.status)
                return {}
            return await resp.json()

    # ------------------------------------------------------------------
    # Market Discovery
    # ------------------------------------------------------------------

    async def _discovery_loop(self):
        while self._running:
            await asyncio.sleep(KALSHI_DISCOVERY_INTERVAL_S)
            try:
                await self._discover_markets()
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Kalshi market discovery failed")

    async def _discover_markets(self):
        """Discover open markets for all configured asset/timeframe combos."""
        now = datetime.now(timezone.utc)
        found = 0

        for asset in self._assets:
            for tf in self._timeframes:
                series_key = (asset, tf)
                series_ticker = KALSHI_SERIES_TICKERS.get(series_key)
                if not series_ticker:
                    continue

                # Fetch fee multiplier for this series (cached)
                if series_ticker not in self._fee_multipliers:
                    await self._fetch_fee_multiplier(series_ticker)

                try:
                    markets = await self._fetch_markets(
                        series_ticker, asset, tf,
                    )
                    for mkt in markets:
                        if mkt.ticker not in self._markets:
                            self._markets[mkt.ticker] = mkt
                            found += 1
                        elif mkt.result and not self._markets[mkt.ticker].result:
                            # Update resolution result from API
                            self._markets[mkt.ticker].result = mkt.result
                            self._markets[mkt.ticker].status = mkt.status
                except Exception:
                    logger.debug("Failed to fetch markets for %s", series_ticker)

        # Prune expired/closed markets — keep a 5-minute grace period
        # after expiry so FillMonitor can still resolve them.
        grace = timedelta(minutes=5)
        expired = [
            ticker for ticker, mkt in self._markets.items()
            if (mkt.end_time + grace < now) or mkt.status not in ("open", "active", "closed")
        ]
        for ticker in expired:
            del self._markets[ticker]

        # Log summary
        by_key = {}
        for mkt in self._markets.values():
            key = f"{mkt.asset}/{mkt.timeframe}"
            by_key[key] = by_key.get(key, 0) + 1

        logger.info(
            "Kalshi discovery: %d new, %d expired, %d active %s",
            found, len(expired), len(self._markets), dict(by_key) if by_key else "",
        )

    async def _fetch_fee_multiplier(self, series_ticker: str):
        """Fetch and cache the fee multiplier for a series."""
        try:
            resp = await self._request(
                "GET", f"/trade-api/v2/series/{series_ticker}",
            )
            series = resp.get("series", resp)
            fm = series.get("fee_multiplier", 0.07)
            self._fee_multipliers[series_ticker] = Decimal(str(fm))
            logger.info(
                "Fee multiplier for %s: %s", series_ticker, fm,
            )
        except Exception:
            self._fee_multipliers[series_ticker] = Decimal("0.07")
            logger.debug("Using default fee_multiplier for %s", series_ticker)

    async def _fetch_markets(
        self,
        series_ticker: str,
        asset: str,
        timeframe: str,
    ) -> List[KalshiMarket]:
        """Fetch open markets for a series."""
        # Fetch open and recently-settled markets (need settled for resolution data)
        resp = await self._request(
            "GET",
            "/trade-api/v2/markets",
            params={
                "series_ticker": series_ticker,
                "limit": 100,
            },
        )

        raw_markets = resp.get("markets", [])
        results = []
        fee_mult = self._fee_multipliers.get(series_ticker, Decimal("0.07"))

        for m in raw_markets:
            ticker = m.get("ticker", "")
            if not ticker:
                continue

            # Parse timestamps
            close_time = self._parse_time(m.get("close_time", ""))
            open_time = self._parse_time(m.get("open_time", ""))
            if not close_time:
                continue

            # Extract strike price if available
            floor_strike = None
            if m.get("floor_strike") is not None:
                floor_strike = Decimal(str(m["floor_strike"]))

            # Build market
            market = KalshiMarket(
                ticker=ticker,
                event_ticker=m.get("event_ticker", ticker),
                condition_id=ticker,  # compatibility alias
                question=m.get("title", m.get("subtitle", "")),
                window_open_time=open_time or close_time,
                end_time=close_time,
                floor_strike=floor_strike,
                asset=asset,
                timeframe=timeframe,
                resolution_source="cf_benchmarks",
                status=m.get("status", "open"),
                result=m.get("result"),
                fee_multiplier=fee_mult,
                slug=ticker,
            )

            # Set up token compatibility (both point to same ticker)
            # API uses *_dollars suffix for dollar-denominated fields
            market.up_token = MarketToken(
                token_id=ticker,
                outcome="yes",
                price=Decimal(str(m.get("yes_ask_dollars", m.get("yes_ask", "0.50")))),
            )
            market.down_token = MarketToken(
                token_id=ticker,
                outcome="no",
                price=Decimal(str(m.get("no_ask_dollars", m.get("no_ask", "0.50")))),
            )

            results.append(market)

        return results

    # ------------------------------------------------------------------
    # Order Book Polling
    # ------------------------------------------------------------------

    async def _book_poll_loop(self):
        while self._running:
            try:
                tasks = [
                    self._update_book(mkt)
                    for mkt in list(self._markets.values())
                ]
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Book poll failed")
            await asyncio.sleep(ORDERBOOK_POLL_INTERVAL_S)

    async def _update_book(self, market: KalshiMarket):
        """Fetch orderbook for a market and update its book views."""
        try:
            resp = await self._request(
                "GET",
                f"/trade-api/v2/markets/{market.ticker}/orderbook",
                params={"depth": 10},
            )
        except Exception:
            logger.debug("Book fetch failed for %s", market.ticker)
            return

        if not resp:
            return

        book = market._book

        # Kalshi returns orderbook in two possible formats:
        # 1. orderbook_fp.yes_dollars / no_dollars (dollar strings like "0.49")
        # 2. yes / no (integer cent arrays like [49, 100])
        ob = resp.get("orderbook_fp", resp)
        yes_bids = ob.get("yes_dollars", ob.get("yes", []))
        no_bids = ob.get("no_dollars", ob.get("no", []))

        # Parse YES bids (sorted ascending — last = best)
        if yes_bids:
            best = yes_bids[-1]  # last element = best bid
            price = Decimal(str(best[0]))
            # If price > 1, it's in cents — convert to dollars
            if price > 1:
                price = price / Decimal("100")
            book.yes_best_bid = price
            book.yes_best_bid_size = Decimal(str(best[1]))
        else:
            book.yes_best_bid = None
            book.yes_best_bid_size = None

        # Parse NO bids (sorted ascending — last = best)
        if no_bids:
            best = no_bids[-1]
            price = Decimal(str(best[0]))
            if price > 1:
                price = price / Decimal("100")
            book.no_best_bid = price
            book.no_best_bid_size = Decimal(str(best[1]))
        else:
            book.no_best_bid = None
            book.no_best_bid_size = None

        market.update_book_views()
        market.last_updated = time.time()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_time(time_str: str) -> Optional[datetime]:
        """Parse an ISO timestamp from Kalshi API."""
        if not time_str:
            return None
        try:
            s = time_str.replace("Z", "+00:00")
            return datetime.fromisoformat(s)
        except (ValueError, TypeError):
            return None


# Backward compatibility alias
PolymarketFeed = KalshiFeed


# ---------------------------------------------------------------------------
# Quick manual test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    async def _main():
        # For testing without auth, just discover (will fail on authenticated endpoints)
        feed = KalshiFeed(auth=None)
        task = asyncio.create_task(feed.start())

        await asyncio.sleep(10)

        print(f"\n{'='*100}")
        print(f"Active markets: {feed.active_market_count}")
        for ticker, mkt in sorted(feed.markets.items()):
            time_left = (mkt.end_time - datetime.now(timezone.utc)).total_seconds()
            ub = mkt.up_book
            db = mkt.down_book
            print(
                f"  [{mkt.asset.upper()}/{mkt.timeframe}] {ticker} | "
                f"YES: bid={ub.best_bid or '-':<6} ask={ub.best_ask or '-':<6} | "
                f"NO: bid={db.best_bid or '-':<6} ask={db.best_ask or '-':<6} | "
                f"ends in {time_left:.0f}s"
            )
        print(f"{'='*100}\n")

        await feed.stop()
        await task

    asyncio.run(_main())
