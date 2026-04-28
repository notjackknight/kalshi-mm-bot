"""
Polymarket market discovery and order book feed.

Discovers active crypto Up/Down markets via Gamma API slug-based lookup for
multiple assets (BTC, ETH, SOL, XRP) across multiple timeframes (5m, 15m,
hourly). Polls CLOB order books for discovered markets.

Slug patterns:
  5m:     {asset}-updown-5m-{unix_ts}       (windows every 5 min)
  15m:    {asset}-updown-15m-{unix_ts}       (windows at :00, :15, :30, :45)
  hourly: {full_name}-up-or-down-{month}-{day}-{hour}{ampm}-et

Resolution sources:
  5m/15m:  Chainlink {ASSET}/USD
  hourly:  Binance {ASSET}/USDT 1H candle
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

import aiohttp

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import (
    POLYMARKET_CLOB_URL,
    POLYMARKET_GAMMA_URL,
    GAMMA_POLL_INTERVAL_S,
    ORDERBOOK_POLL_INTERVAL_S,
    SCANNER_ASSETS,
    SCANNER_TIMEFRAMES,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Asset / timeframe configuration
# ---------------------------------------------------------------------------

# Maps asset ticker to the full name used in hourly slug patterns
ASSET_FULL_NAMES = {
    "btc": "bitcoin",
    "eth": "ethereum",
    "sol": "solana",
    "xrp": "xrp",  # XRP uses short name even for hourly
}

# Resolution sources per timeframe
RESOLUTION_SOURCES = {
    "5m":  "chainlink",   # Chainlink {ASSET}/USD data stream
    "15m": "chainlink",
    "1h":  "binance",     # Binance {ASSET}/USDT 1H candle
}

# Window durations in minutes
WINDOW_DURATIONS = {
    "5m": 5,
    "15m": 15,
    "1h": 60,
}

# How many windows to look ahead (in units of window duration)
WINDOW_LOOKAHEAD = {
    "5m": 13,    # -1 through +12 windows (cover ~60m ahead)
    "15m": 6,    # -1 through +4 windows (cover ~60m ahead)
    "1h": 3,     # -1 through +2 windows (cover ~2h ahead)
}


@dataclass
class MarketToken:
    """One side (Up/Down) of a binary market."""
    token_id: str
    outcome: str          # "Up" or "Down"
    price: Decimal        # last known price


@dataclass
class TokenBook:
    """Order book snapshot for one token."""
    best_bid: Optional[Decimal] = None
    best_bid_size: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    best_ask_size: Optional[Decimal] = None


@dataclass
class CryptoMarket:
    """A crypto Up/Down market on Polymarket (any asset, any timeframe)."""
    condition_id: str
    question: str
    window_open_time: datetime   # start of the window (from slug timestamp)
    end_time: datetime           # end of the window (resolution time)
    slug: str
    up_token: MarketToken
    down_token: MarketToken
    asset: str = "btc"           # ticker: btc, eth, sol, xrp
    timeframe: str = "15m"       # 5m, 15m, 1h
    resolution_source: str = "chainlink"  # chainlink or binance
    up_book: TokenBook = field(default_factory=TokenBook)
    down_book: TokenBook = field(default_factory=TokenBook)
    last_updated: float = 0.0   # time.time() of last book update


# Backward compatibility — existing code imports BtcMarket
BtcMarket = CryptoMarket


@dataclass
class OrderBook:
    """Snapshot of one side of an order book."""
    bids: list = field(default_factory=list)   # [(price, size), ...]
    asks: list = field(default_factory=list)


def _parse_end_time(end_date_str: str) -> Optional[datetime]:
    """Parse ISO endDate from Gamma API."""
    try:
        s = end_date_str.replace("Z", "+00:00")
        return datetime.fromisoformat(s)
    except (ValueError, TypeError, AttributeError):
        return None


def _align_to_interval(dt: datetime, interval_min: int) -> datetime:
    """Align a datetime down to the nearest interval boundary."""
    total_minutes = dt.hour * 60 + dt.minute
    aligned_minutes = (total_minutes // interval_min) * interval_min
    return dt.replace(
        hour=aligned_minutes // 60,
        minute=aligned_minutes % 60,
        second=0,
        microsecond=0,
    )


def _align_to_15m(dt: datetime) -> datetime:
    """Align a datetime down to the nearest 15-minute boundary."""
    return _align_to_interval(dt, 15)


def _format_hourly_slug(asset: str, window_start: datetime) -> str:
    """
    Generate the human-readable hourly slug.

    Format: {full_name}-up-or-down-{month}-{day}-{hour}{ampm}-et
    Times are in US Eastern (ET). The Gamma API uses ET for hourly slugs.
    """
    # Convert UTC to US Eastern (UTC-5 for EST, UTC-4 for EDT)
    # Approximate: March-November is EDT (UTC-4), rest is EST (UTC-5)
    month = window_start.month
    if 3 <= month <= 11:
        et_offset = timedelta(hours=-4)  # EDT
    else:
        et_offset = timedelta(hours=-5)  # EST
    et_time = window_start + et_offset

    full_name = ASSET_FULL_NAMES[asset]
    month_name = et_time.strftime("%B").lower()  # "march"
    day = et_time.day                             # no leading zero
    hour_12 = et_time.strftime("%I").lstrip("0")  # "1", "12"
    ampm = et_time.strftime("%p").lower()          # "am", "pm"

    return f"{full_name}-up-or-down-{month_name}-{day}-{hour_12}{ampm}-et"


def generate_window_slugs(
    now: datetime,
    assets: Optional[list[str]] = None,
    timeframes: Optional[list[str]] = None,
) -> list[tuple[str, datetime, str, str]]:
    """
    Generate slugs for current and upcoming windows across assets/timeframes.

    Returns list of (slug, window_start_time, asset, timeframe) tuples.

    Args:
        now: Current UTC time.
        assets: List of asset tickers (default: SCANNER_ASSETS from settings).
        timeframes: List of timeframe codes (default: SCANNER_TIMEFRAMES from settings).
    """
    if assets is None:
        assets = SCANNER_ASSETS
    if timeframes is None:
        timeframes = SCANNER_TIMEFRAMES

    slugs = []

    for asset in assets:
        for tf in timeframes:
            interval_min = WINDOW_DURATIONS[tf]
            base = _align_to_interval(now, interval_min)
            n_windows = WINDOW_LOOKAHEAD.get(tf, 6)

            for i in range(-1, n_windows):
                window_start = base + timedelta(minutes=i * interval_min)

                if tf == "1h":
                    slug = _format_hourly_slug(asset, window_start)
                else:
                    unix_ts = int(window_start.timestamp())
                    slug = f"{asset}-updown-{tf}-{unix_ts}"

                slugs.append((slug, window_start, asset, tf))

    return slugs


class PolymarketFeed:
    """
    Discovers crypto Up/Down markets and polls their order books.

    Supports multiple assets (BTC, ETH, SOL, XRP) and timeframes (5m, 15m, 1h).

    Usage:
        feed = PolymarketFeed()
        await feed.start()   # runs until stop() is called
        feed.markets          # dict[condition_id -> CryptoMarket]
    """

    def __init__(
        self,
        assets: Optional[list[str]] = None,
        timeframes: Optional[list[str]] = None,
    ):
        self._session: Optional[aiohttp.ClientSession] = None
        self._running = False
        self._markets: dict[str, CryptoMarket] = {}
        self._discovery_task: Optional[asyncio.Task] = None
        self._book_task: Optional[asyncio.Task] = None
        self._assets = assets or SCANNER_ASSETS
        self._timeframes = timeframes or SCANNER_TIMEFRAMES

    # -- Public API ----------------------------------------------------------

    @property
    def markets(self) -> dict[str, CryptoMarket]:
        return dict(self._markets)

    @property
    def active_market_count(self) -> int:
        return len(self._markets)

    def active_markets_by_asset(self) -> dict[str, list[CryptoMarket]]:
        """Group active markets by asset ticker."""
        by_asset: dict[str, list[CryptoMarket]] = {}
        for mkt in self._markets.values():
            by_asset.setdefault(mkt.asset, []).append(mkt)
        return by_asset

    def active_markets_by_timeframe(self) -> dict[str, list[CryptoMarket]]:
        """Group active markets by timeframe."""
        by_tf: dict[str, list[CryptoMarket]] = {}
        for mkt in self._markets.values():
            by_tf.setdefault(mkt.timeframe, []).append(mkt)
        return by_tf

    async def start(self):
        """Start discovery + order book polling loops."""
        self._running = True
        self._session = aiohttp.ClientSession(
            headers={"User-Agent": "PolymarketLatencyBot/0.1"}
        )
        logger.info(
            "PolymarketFeed starting (assets=%s, timeframes=%s)",
            self._assets, self._timeframes,
        )

        # Run initial discovery before starting loops
        await self._discover_markets()

        self._discovery_task = asyncio.create_task(self._discovery_loop())
        self._book_task = asyncio.create_task(self._book_poll_loop())

        await asyncio.gather(self._discovery_task, self._book_task, return_exceptions=True)
        logger.info("PolymarketFeed stopped")

    async def stop(self):
        self._running = False
        for t in [self._discovery_task, self._book_task]:
            if t:
                t.cancel()
        if self._session:
            await self._session.close()

    # -- Market Discovery ----------------------------------------------------

    async def _discovery_loop(self):
        while self._running:
            await asyncio.sleep(GAMMA_POLL_INTERVAL_S)
            try:
                await self._discover_markets()
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Market discovery failed")

    async def _discover_markets(self):
        """
        Discover Up/Down markets across all configured assets and timeframes
        by generating expected slugs and querying the Gamma API for each.
        """
        now = datetime.now(timezone.utc)
        slugs = generate_window_slugs(now, self._assets, self._timeframes)
        found = 0

        for slug, window_start, asset, timeframe in slugs:
            # Skip if we already have this market (by slug match)
            if any(m.slug == slug for m in self._markets.values()):
                continue

            try:
                market = await self._fetch_market_by_slug(
                    slug, window_start, asset, timeframe
                )
                if market is not None:
                    self._markets[market.condition_id] = market
                    found += 1
            except Exception:
                logger.debug("Failed to fetch market for slug %s", slug)

        # Prune expired markets
        expired = [cid for cid, mkt in self._markets.items() if mkt.end_time < now]
        for cid in expired:
            del self._markets[cid]

        # Log summary by asset/timeframe
        by_asset = {}
        for mkt in self._markets.values():
            key = f"{mkt.asset}/{mkt.timeframe}"
            by_asset[key] = by_asset.get(key, 0) + 1

        logger.info(
            "Discovery: %d new, %d expired, %d active %s",
            found, len(expired), len(self._markets),
            dict(by_asset) if by_asset else "",
        )

    async def _fetch_market_by_slug(
        self, slug: str, window_start: datetime, asset: str, timeframe: str,
    ) -> Optional[CryptoMarket]:
        """Fetch a single market from Gamma API by slug."""
        url = f"{POLYMARKET_GAMMA_URL}/markets?slug={slug}"
        async with self._session.get(url) as resp:
            if resp.status != 200:
                return None
            raw_markets = await resp.json()

        if not raw_markets:
            return None

        # Gamma returns a list; take the first (and usually only) match
        m = raw_markets[0] if isinstance(raw_markets, list) else raw_markets

        condition_id = m.get("conditionId", "")
        if not condition_id:
            return None

        end_time = _parse_end_time(m.get("endDate"))
        if not end_time:
            return None

        token_ids = json.loads(m.get("clobTokenIds", "[]"))
        outcomes = json.loads(m.get("outcomes", "[]"))
        prices = json.loads(m.get("outcomePrices", "[]"))

        if len(token_ids) != 2 or len(outcomes) != 2 or len(prices) != 2:
            return None

        # Find Up and Down indices
        up_idx = outcomes.index("Up") if "Up" in outcomes else 0
        down_idx = 1 - up_idx

        return CryptoMarket(
            condition_id=condition_id,
            question=m.get("question", ""),
            window_open_time=window_start,
            end_time=end_time,
            slug=m.get("slug", slug),
            up_token=MarketToken(
                token_id=token_ids[up_idx],
                outcome="Up",
                price=Decimal(str(prices[up_idx])),
            ),
            down_token=MarketToken(
                token_id=token_ids[down_idx],
                outcome="Down",
                price=Decimal(str(prices[down_idx])),
            ),
            asset=asset,
            timeframe=timeframe,
            resolution_source=RESOLUTION_SOURCES.get(timeframe, "chainlink"),
        )

    # -- Order Book Polling --------------------------------------------------

    async def _book_poll_loop(self):
        while self._running:
            try:
                tasks = []
                for market in list(self._markets.values()):
                    tasks.append(self._update_book(market, market.up_token, market.up_book))
                    tasks.append(self._update_book(market, market.down_token, market.down_book))
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Book poll failed")
            await asyncio.sleep(ORDERBOOK_POLL_INTERVAL_S)

    async def _update_book(self, market: CryptoMarket, token: MarketToken, book: TokenBook):
        url = f"{POLYMARKET_CLOB_URL}/book?token_id={token.token_id}"
        try:
            async with self._session.get(url) as resp:
                if resp.status != 200:
                    return
                data = await resp.json()
        except Exception:
            logger.debug("Book fetch failed for %s", market.slug)
            return

        bids = data.get("bids", [])
        asks = data.get("asks", [])

        if bids:
            best_bid = max(bids, key=lambda x: float(x["price"]))
            book.best_bid = Decimal(best_bid["price"])
            book.best_bid_size = Decimal(best_bid["size"])
        else:
            book.best_bid = None
            book.best_bid_size = None

        if asks:
            best_ask = min(asks, key=lambda x: float(x["price"]))
            book.best_ask = Decimal(best_ask["price"])
            book.best_ask_size = Decimal(best_ask["size"])
        else:
            book.best_ask = None
            book.best_ask_size = None

        market.last_updated = time.time()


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
        feed = PolymarketFeed()

        task = asyncio.create_task(feed.start())

        # Wait for discovery + one book poll
        await asyncio.sleep(10)

        print(f"\n{'='*100}")
        print(f"Active markets: {feed.active_market_count}")
        by_asset = feed.active_markets_by_asset()
        for asset, mkts in sorted(by_asset.items()):
            print(f"  {asset.upper()}: {len(mkts)} markets")
        print(f"{'='*100}")
        for mkt in sorted(feed.markets.values(), key=lambda m: (m.asset, m.timeframe, m.end_time)):
            time_left = (mkt.end_time - datetime.now(timezone.utc)).total_seconds()
            ub = mkt.up_book
            db = mkt.down_book
            print(
                f"  [{mkt.asset.upper()}/{mkt.timeframe}] {mkt.slug} | "
                f"Up: bid={ub.best_bid or '-':<6} ask={ub.best_ask or '-':<6} | "
                f"Down: bid={db.best_bid or '-':<6} ask={db.best_ask or '-':<6} | "
                f"ends in {time_left:.0f}s | src={mkt.resolution_source}"
            )
        print(f"{'='*100}\n")

        await feed.stop()
        await task

    asyncio.run(_main())
