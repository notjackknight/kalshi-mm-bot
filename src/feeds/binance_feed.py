"""
Binance aggTrade WebSocket feed for real-time BTC/USDT prices.

Provides:
- Fallback chain: global Binance data endpoint -> Binance.US
- Auto-reconnect with exponential backoff
- Health check (is the feed stale?)
- Callback-based price updates
- Clean async shutdown
"""

import asyncio
import json
import logging
import time
from decimal import Decimal
from typing import Callable, Awaitable, Optional

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import (
    BINANCE_WS_URLS,
    BINANCE_HEARTBEAT_TIMEOUT_S,
    BINANCE_RECONNECT_DELAY_S,
    BINANCE_MAX_RECONNECT_DELAY_S,
    PRICE_FEED_STALE_THRESHOLD_S,
)

logger = logging.getLogger(__name__)

PriceCallback = Callable[[Decimal, int, Decimal], Awaitable[None]]


class BinanceFeed:
    """Async Binance aggTrade WebSocket consumer with endpoint fallback."""

    def __init__(self, on_price: Optional[PriceCallback] = None):
        self._on_price = on_price
        self._ws = None
        self._running = False
        self._last_trade_time: float = 0.0
        self._last_price: Optional[Decimal] = None
        self._last_timestamp_ms: int = 0
        self._trade_count: int = 0
        self._reconnect_delay: float = BINANCE_RECONNECT_DELAY_S
        self._active_url: Optional[str] = None
        self._reconnect_count: int = 0

    # -- Public API ----------------------------------------------------------

    @property
    def last_price(self) -> Optional[Decimal]:
        return self._last_price

    @property
    def last_timestamp_ms(self) -> int:
        return self._last_timestamp_ms

    @property
    def trade_count(self) -> int:
        return self._trade_count

    @property
    def is_healthy(self) -> bool:
        if self._last_trade_time == 0.0:
            return False
        return (time.time() - self._last_trade_time) < PRICE_FEED_STALE_THRESHOLD_S

    async def start(self):
        """Start the feed loop. Blocks until stop() is called.

        Reconnects automatically on any WebSocket or network failure with
        exponential backoff (capped at BINANCE_MAX_RECONNECT_DELAY_S).
        """
        self._running = True
        while self._running:
            for url in BINANCE_WS_URLS:
                if not self._running:
                    break
                try:
                    self._active_url = url
                    logger.info("Connecting to %s", url)
                    await self._connect_and_consume(url)
                except (ConnectionError, OSError, WebSocketException) as e:
                    logger.warning("Failed on %s: %s: %s", url, type(e).__name__, e)
                    continue
                except asyncio.CancelledError:
                    self._running = False
                    break
                except Exception as e:
                    # Catch-all for unexpected errors — log and try next endpoint
                    logger.error("Unexpected error on %s: %s: %s", url, type(e).__name__, e)
                    continue

            if not self._running:
                break
            self._reconnect_count += 1
            logger.warning(
                "All endpoints failed — reconnect #%d in %.1fs",
                self._reconnect_count, self._reconnect_delay,
            )
            await asyncio.sleep(self._reconnect_delay)
            self._reconnect_delay = min(
                self._reconnect_delay * 2,
                BINANCE_MAX_RECONNECT_DELAY_S,
            )
        logger.info("BinanceFeed stopped (reconnects=%d)", self._reconnect_count)

    async def stop(self):
        """Gracefully shut down the feed."""
        self._running = False
        if self._ws:
            await self._ws.close()

    # -- Internals -----------------------------------------------------------

    async def _connect_and_consume(self, url: str):
        async with connect(url) as ws:
            self._ws = ws
            self._reconnect_delay = BINANCE_RECONNECT_DELAY_S
            logger.info("Connected — receiving trades from %s", url)

            while self._running:
                try:
                    raw = await asyncio.wait_for(
                        ws.recv(), timeout=BINANCE_HEARTBEAT_TIMEOUT_S
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "No message for %ds on %s — trying next endpoint",
                        BINANCE_HEARTBEAT_TIMEOUT_S, url,
                    )
                    return
                except WebSocketException as e:
                    logger.warning("WebSocket closed on %s: %s", url, e)
                    return  # trigger reconnect via outer loop
                except Exception:
                    if not self._running:
                        return
                    raise

                await self._handle_message(raw)

    async def _handle_message(self, raw: str):
        data = json.loads(raw)

        price = Decimal(data["p"])
        qty = Decimal(data["q"])
        timestamp_ms = int(data["T"])

        self._last_price = price
        self._last_timestamp_ms = timestamp_ms
        self._last_trade_time = time.time()
        self._trade_count += 1

        if self._on_price:
            await self._on_price(price, timestamp_ms, qty)


# ---------------------------------------------------------------------------
# Quick manual test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    trades_seen = 0

    async def _print_price(price: Decimal, ts_ms: int, qty: Decimal):
        global trades_seen
        trades_seen += 1
        print(f"  BTC/USDT  ${price:>12}  qty={qty:<12}  ts={ts_ms}  (#{trades_seen})")

    async def _main():
        feed = BinanceFeed(on_price=_print_price)
        task = asyncio.create_task(feed.start())

        await asyncio.sleep(15)
        print(f"\n--- Summary: {feed.trade_count} trades, last={feed.last_price}, healthy={feed.is_healthy} ---")
        await feed.stop()
        await task

    asyncio.run(_main())
