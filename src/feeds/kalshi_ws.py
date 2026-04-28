"""
Kalshi WebSocket client — real-time data feeds.

Subscribes to:
- orderbook_delta: Initial snapshot + incremental deltas per price level
- fill: Real-time fill notifications
- user_orders: Order lifecycle events
- market_lifecycle_v2: Market status transitions (determination, settlement)
- ticker: Last price, best bid/ask, volume

Authentication: passes KALSHI-ACCESS-KEY, KALSHI-ACCESS-SIGNATURE,
KALSHI-ACCESS-TIMESTAMP headers during WebSocket handshake.
"""

import asyncio
import json
import logging
import time
from decimal import Decimal
from typing import Callable, Dict, List, Optional, Set

import websockets

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config.settings import KALSHI_WS_URL, KALSHI_DEMO_WS_URL, KALSHI_USE_DEMO
from src.auth.kalshi_auth import KalshiAuth

logger = logging.getLogger(__name__)


class KalshiWebSocket:
    """
    Authenticated WebSocket client for Kalshi real-time data.

    Supports subscribing to multiple channels and dispatching messages
    to registered callbacks.

    Usage:
        auth = KalshiAuth()
        ws = KalshiWebSocket(auth)
        ws.on_fill = my_fill_handler
        ws.on_orderbook = my_book_handler
        await ws.start(tickers=["KXBTC15M-26JAN060745"])
    """

    def __init__(
        self,
        auth: Optional[KalshiAuth] = None,
        use_demo: bool = KALSHI_USE_DEMO,
    ):
        self._auth = auth
        self._ws_url = KALSHI_DEMO_WS_URL if use_demo else KALSHI_WS_URL
        self._ws = None
        self._running = False
        self._subscribed_tickers: Set[str] = set()

        # Callbacks
        self.on_fill: Optional[Callable[[dict], None]] = None
        self.on_orderbook: Optional[Callable[[dict], None]] = None
        self.on_order_update: Optional[Callable[[dict], None]] = None
        self.on_market_lifecycle: Optional[Callable[[dict], None]] = None
        self.on_ticker: Optional[Callable[[dict], None]] = None

        # Reconnect settings
        self._reconnect_delay = 1
        self._max_reconnect_delay = 30
        self._reconnect_count = 0

    @property
    def connected(self) -> bool:
        return self._ws is not None and self._ws.open

    async def start(self, tickers: Optional[List[str]] = None):
        """Connect and start receiving messages."""
        self._running = True
        if tickers:
            self._subscribed_tickers = set(tickers)

        while self._running:
            try:
                await self._connect_and_consume()
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._reconnect_count += 1
                delay = min(
                    self._reconnect_delay * (2 ** min(self._reconnect_count, 5)),
                    self._max_reconnect_delay,
                )
                logger.warning(
                    "Kalshi WS disconnected (%s), reconnecting in %.1fs (attempt %d)",
                    e, delay, self._reconnect_count,
                )
                await asyncio.sleep(delay)

    async def stop(self):
        """Disconnect gracefully."""
        self._running = False
        if self._ws:
            await self._ws.close()
            self._ws = None

    async def subscribe(self, tickers: List[str], channels: Optional[List[str]] = None):
        """Subscribe to channels for the given tickers."""
        if channels is None:
            channels = ["orderbook_delta", "fill", "ticker"]

        self._subscribed_tickers.update(tickers)

        if not self.connected:
            return

        msg = {
            "id": int(time.time() * 1000),
            "cmd": "subscribe",
            "params": {
                "channels": channels,
                "market_tickers": tickers,
            },
        }
        await self._ws.send(json.dumps(msg))
        logger.info("Kalshi WS subscribed to %s for %d tickers", channels, len(tickers))

    async def unsubscribe(self, tickers: List[str]):
        """Unsubscribe from all channels for the given tickers."""
        self._subscribed_tickers -= set(tickers)

        if not self.connected:
            return

        msg = {
            "id": int(time.time() * 1000),
            "cmd": "unsubscribe",
            "params": {
                "market_tickers": tickers,
            },
        }
        await self._ws.send(json.dumps(msg))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _connect_and_consume(self):
        """Connect, authenticate, subscribe, and consume messages."""
        # Build auth headers
        headers = {}
        if self._auth:
            # WebSocket auth uses the same signing but with a special path
            headers = self._auth.sign_request("GET", "/trade-api/ws/v2")

        ws_url = f"{self._ws_url}/trade-api/ws/v2"
        async with websockets.connect(ws_url, extra_headers=headers) as ws:
            self._ws = ws
            self._reconnect_count = 0
            logger.info("Kalshi WebSocket connected to %s", ws_url)

            # Subscribe to channels for tracked tickers
            if self._subscribed_tickers:
                await self.subscribe(
                    list(self._subscribed_tickers),
                    channels=["orderbook_delta", "fill", "ticker", "market_lifecycle_v2"],
                )

            # Consume messages
            async for raw_msg in ws:
                try:
                    msg = json.loads(raw_msg)
                    self._dispatch(msg)
                except json.JSONDecodeError:
                    logger.debug("Kalshi WS: non-JSON message: %s", raw_msg[:100])

    def _dispatch(self, msg: dict):
        """Route a message to the appropriate callback."""
        msg_type = msg.get("type", "")
        channel = msg.get("channel", "")

        if channel == "fill" or msg_type == "fill":
            if self.on_fill:
                self.on_fill(msg)
        elif channel == "orderbook_delta" or msg_type == "orderbook_snapshot" or msg_type == "orderbook_delta":
            if self.on_orderbook:
                self.on_orderbook(msg)
        elif channel == "user_orders" or msg_type == "order_update":
            if self.on_order_update:
                self.on_order_update(msg)
        elif channel == "market_lifecycle_v2" or msg_type == "market_lifecycle":
            if self.on_market_lifecycle:
                self.on_market_lifecycle(msg)
        elif channel == "ticker" or msg_type == "ticker":
            if self.on_ticker:
                self.on_ticker(msg)
        elif msg_type in ("subscribed", "unsubscribed", "error"):
            logger.debug("Kalshi WS control: %s", msg)
        else:
            logger.debug("Kalshi WS unknown message type: %s", msg_type)
