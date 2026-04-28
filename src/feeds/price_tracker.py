"""
Price tracker — bridges Binance price feed with Polymarket markets.

For each active BTC 15-minute Up/Down market, tracks:
- Opening BTC price (captured when market window starts or when first tracked)
- Current BTC return since window open
- % of market time window elapsed
- Whether BTC is currently up or down from window open price

This is the data layer the decision engine consumes.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import PRICE_FEED_STALE_THRESHOLD_S

logger = logging.getLogger(__name__)


@dataclass
class MarketSnapshot:
    """Live state for one market from the tracker's perspective."""
    condition_id: str
    market_open_time: datetime       # when the 15m window started
    market_end_time: datetime        # when the market resolves
    open_price: Decimal              # BTC price at window open
    open_price_time: float           # time.time() when open_price was captured
    current_price: Decimal = Decimal("0")
    current_return: Decimal = Decimal("0")  # (current - open) / open
    time_elapsed_pct: Decimal = Decimal("0")  # 0.0 to 1.0
    btc_is_up: bool = False          # True if current_price >= open_price
    last_updated: float = 0.0


class PriceTracker:
    """
    Consumes Binance prices + Polymarket markets, produces MarketSnapshots.

    Usage:
        tracker = PriceTracker()

        # Call on every Binance trade:
        await tracker.on_price(price, timestamp_ms, qty)

        # Call after each Polymarket discovery cycle:
        tracker.sync_markets(polymarket_feed.markets)

        # Read state:
        for snap in tracker.snapshots.values():
            print(snap.current_return, snap.time_elapsed_pct)
    """

    def __init__(self):
        self._snapshots: dict[str, MarketSnapshot] = {}
        self._current_price: Optional[Decimal] = None
        self._last_price_time: float = 0.0
        self._price_count: int = 0

    # -- Public API ----------------------------------------------------------

    @property
    def snapshots(self) -> dict[str, MarketSnapshot]:
        return dict(self._snapshots)

    @property
    def current_price(self) -> Optional[Decimal]:
        return self._current_price

    @property
    def is_price_healthy(self) -> bool:
        if self._last_price_time == 0.0:
            return False
        return (time.time() - self._last_price_time) < PRICE_FEED_STALE_THRESHOLD_S

    async def on_price(self, price: Decimal, timestamp_ms: int, qty: Decimal):
        """Called on every Binance aggTrade. Updates all snapshots."""
        self._current_price = price
        self._last_price_time = time.time()
        self._price_count += 1

        now = datetime.now(timezone.utc)

        for snap in self._snapshots.values():
            snap.current_price = price

            # Return = (current - open) / open
            if snap.open_price != 0:
                snap.current_return = (price - snap.open_price) / snap.open_price

            # BTC is up if current >= open (for Up/Down resolution)
            snap.btc_is_up = price >= snap.open_price

            # Time elapsed % within the market window
            window_seconds = (snap.market_end_time - snap.market_open_time).total_seconds()
            if window_seconds > 0:
                elapsed = (now - snap.market_open_time).total_seconds()
                snap.time_elapsed_pct = Decimal(str(
                    min(max(elapsed / window_seconds, 0.0), 1.0)
                )).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

            snap.last_updated = self._last_price_time

    def sync_markets(self, markets: dict):
        """
        Sync with PolymarketFeed.markets. Adds new markets, removes gone ones.

        For new markets, captures the current BTC price as the opening price.
        markets: dict[condition_id -> CryptoMarket]
        """
        # Add new markets
        for cid, mkt in markets.items():
            if cid in self._snapshots:
                continue

            if self._current_price is None:
                logger.warning("Cannot track %s — no BTC price yet", mkt.slug)
                continue

            snap = MarketSnapshot(
                condition_id=cid,
                market_open_time=mkt.window_open_time,
                market_end_time=mkt.end_time,
                open_price=self._current_price,
                open_price_time=time.time(),
                current_price=self._current_price,
                btc_is_up=True,  # price == open at start
            )
            self._snapshots[cid] = snap
            logger.info(
                "Tracking %s: open_price=$%s, window=%s->%s",
                mkt.slug, self._current_price,
                mkt.window_open_time.strftime("%H:%M"),
                mkt.end_time.strftime("%H:%M"),
            )

        # Remove markets that are no longer active
        gone = set(self._snapshots) - set(markets)
        for cid in gone:
            snap = self._snapshots.pop(cid)
            logger.info(
                "Stopped tracking (removed from active markets), open_price=$%s",
                snap.open_price,
            )


# ---------------------------------------------------------------------------
# Quick manual test — runs both feeds + tracker for 15s
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio
    from feeds.binance_feed import BinanceFeed
    from feeds.polymarket_feed import PolymarketFeed

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    async def _main():
        tracker = PriceTracker()
        binance = BinanceFeed(on_price=tracker.on_price)
        poly = PolymarketFeed()

        binance_task = asyncio.create_task(binance.start())
        poly_task = asyncio.create_task(poly.start())

        # Wait for both feeds to have data
        await asyncio.sleep(5)
        tracker.sync_markets(poly.markets)

        # Let prices flow for a bit
        await asyncio.sleep(10)

        # Sync again (in case new markets appeared)
        tracker.sync_markets(poly.markets)

        print(f"\n{'='*90}")
        print(f"Price Tracker — BTC=${tracker.current_price}  healthy={tracker.is_price_healthy}")
        print(f"{'='*90}")

        for snap in sorted(tracker.snapshots.values(), key=lambda s: s.market_end_time):
            direction = "UP" if snap.btc_is_up else "DOWN"
            ret_pct = snap.current_return * 100
            window_s = (snap.market_end_time - snap.market_open_time).total_seconds()
            elapsed_s = (datetime.now(timezone.utc) - snap.market_open_time).total_seconds()
            print(
                f"  open=${snap.open_price:>12} -> now=${snap.current_price:>12} | "
                f"return={ret_pct:+.4f}% | "
                f"elapsed={snap.time_elapsed_pct} ({elapsed_s:.0f}s / {window_s:.0f}s) | "
                f"{direction}"
            )

        print(f"{'='*90}\n")

        await binance.stop()
        await poly.stop()
        await binance_task
        await poly_task

    asyncio.run(_main())
