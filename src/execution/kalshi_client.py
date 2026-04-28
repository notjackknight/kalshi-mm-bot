"""
Kalshi REST API client — order placement, cancellation, amendment, and queries.

Implements the ClobOrderClient Protocol for Kalshi's API, supporting:
- Post-only limit orders (guaranteed maker fills)
- Native order amendment (no cancel+replace needed)
- Batch order creation and cancellation
- Demo vs production URL switching

All prices are Decimal (dollar strings). Sizes are integer contract counts.
"""

import asyncio
import json
import logging
import time
from decimal import Decimal
from typing import Dict, List, Optional
from urllib.parse import urlparse

import aiohttp

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.auth.kalshi_auth import KalshiAuth
from config.settings import KALSHI_BASE_URL, KALSHI_READ_RATE_LIMIT, KALSHI_WRITE_RATE_LIMIT

logger = logging.getLogger(__name__)


class _TokenBucket:
    """Simple async token bucket rate limiter."""

    def __init__(self, rate: float, burst: Optional[int] = None):
        """
        Args:
            rate: Tokens per second (e.g. 20 for 20 req/s).
            burst: Max tokens (defaults to rate).
        """
        self._rate = rate
        self._burst = burst or int(rate)
        self._tokens = float(self._burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self):
        """Wait until a token is available, then consume one."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
            self._last_refill = now

            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / self._rate
                await asyncio.sleep(wait)
                self._tokens = 0.0
                self._last_refill = time.monotonic()
            else:
                self._tokens -= 1.0

# Map Kalshi status strings to our internal status vocabulary
_STATUS_MAP = {
    "resting": "LIVE",
    "canceled": "CANCELLED",
    "executed": "MATCHED",
    "pending": "LIVE",
}


class KalshiClient:
    """
    Async REST client for Kalshi's trade API.

    Implements the ClobOrderClient Protocol expected by OrderManager:
        - place_limit_order(ticker, side, price, size) -> dict
        - cancel_order(order_id) -> dict
        - get_order(order_id) -> dict

    Plus Kalshi-specific extras:
        - amend_order(order_id, price, count) -> dict
        - batch_create_orders(orders) -> dict
        - batch_cancel_orders(order_ids) -> dict
        - get_orderbook(ticker) -> dict
        - get_markets(series_ticker, status) -> list
    """

    def __init__(
        self,
        auth: KalshiAuth,
        base_url: str = KALSHI_BASE_URL,
        session: Optional[aiohttp.ClientSession] = None,
    ):
        self._auth = auth
        self._base_url = base_url.rstrip("/")
        self._session = session
        self._owns_session = session is None
        # Rate limiters (Kalshi Basic tier: 20 reads/s, 10 writes/s)
        self._read_limiter = _TokenBucket(rate=KALSHI_READ_RATE_LIMIT)
        self._write_limiter = _TokenBucket(rate=KALSHI_WRITE_RATE_LIMIT)

    async def _ensure_session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._owns_session = True

    async def close(self):
        if self._owns_session and self._session and not self._session.closed:
            await self._session.close()

    # ------------------------------------------------------------------
    # Core HTTP
    # ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        body: Optional[dict] = None,
        params: Optional[dict] = None,
    ) -> dict:
        """Make an authenticated request to the Kalshi API."""
        await self._ensure_session()

        # Rate limit: reads (GET) vs writes (POST/PUT/DELETE)
        if method.upper() == "GET":
            await self._read_limiter.acquire()
        else:
            await self._write_limiter.acquire()

        url = f"{self._base_url}{path}"
        headers = self._auth.sign_request(method.upper(), path)

        kwargs = {"headers": headers}
        if body is not None:
            kwargs["json"] = body
        if params is not None:
            kwargs["params"] = params

        async with self._session.request(method.upper(), url, **kwargs) as resp:
            text = await resp.text()
            if resp.status >= 400:
                logger.error(
                    "Kalshi API error: %s %s -> %d: %s",
                    method, path, resp.status, text[:500],
                )
                return {"error": text, "status_code": resp.status}
            if not text:
                return {}
            return json.loads(text)

    # ------------------------------------------------------------------
    # ClobOrderClient Protocol implementation
    # ------------------------------------------------------------------

    async def place_limit_order(
        self,
        ticker: str,
        side: str,
        price: Decimal,
        size: Decimal,
        *,
        post_only: bool = True,
    ) -> dict:
        """
        Place a limit order on Kalshi.

        Args:
            ticker: Market ticker (e.g., "KXBTC15M-26JAN060745").
            side: "yes" or "no".
            price: Price in dollars (e.g., Decimal("0.45")).
            size: Number of contracts (integer).
            post_only: If True, reject if order would cross (default True).

        Returns:
            Dict with "orderID", "status" keys matching ClobOrderClient protocol.
        """
        # Convert price to integer cents for Kalshi API
        price_cents = int(price * 100)

        body = {
            "ticker": ticker,
            "action": "buy",
            "side": side,
            "type": "limit",
            "count": int(size),
            "yes_price": price_cents if side == "yes" else None,
            "no_price": price_cents if side == "no" else None,
        }

        if post_only:
            body["post_only"] = True

        # Remove None values
        body = {k: v for k, v in body.items() if v is not None}

        resp = await self._request("POST", "/trade-api/v2/portfolio/orders", body=body)

        if "error" in resp:
            return {
                "orderID": "",
                "status": "REJECTED",
                "reason": resp.get("error", ""),
            }

        order = resp.get("order", resp)
        order_id = order.get("order_id", order.get("id", ""))
        status = _STATUS_MAP.get(order.get("status", ""), order.get("status", ""))

        return {
            "orderID": order_id,
            "status": status,
            "price": str(price),
            "size": str(size),
            "filledSize": str(order.get("filled_count", 0)),
            "remainingSize": str(order.get("remaining_count", int(size))),
        }

    async def cancel_order(self, order_id: str) -> dict:
        """Cancel an open order."""
        resp = await self._request(
            "DELETE",
            f"/trade-api/v2/portfolio/orders/{order_id}",
        )

        if "error" in resp:
            return {"orderID": order_id, "status": "NOT_FOUND"}

        return {"orderID": order_id, "status": "CANCELLED"}

    async def get_order(self, order_id: str) -> dict:
        """Get current order state."""
        resp = await self._request(
            "GET",
            f"/trade-api/v2/portfolio/orders/{order_id}",
        )

        if "error" in resp:
            return {
                "orderID": order_id,
                "status": "NOT_FOUND",
                "filledSize": "0",
                "remainingSize": "0",
            }

        order = resp.get("order", resp)
        status = _STATUS_MAP.get(order.get("status", ""), order.get("status", ""))
        filled = order.get("filled_count", 0)
        remaining = order.get("remaining_count", 0)

        return {
            "orderID": order_id,
            "status": status,
            "filledSize": str(filled),
            "remainingSize": str(remaining),
        }

    # ------------------------------------------------------------------
    # Kalshi-specific: amend order (no cancel+replace needed)
    # ------------------------------------------------------------------

    async def amend_order(
        self,
        order_id: str,
        *,
        price: Optional[Decimal] = None,
        count: Optional[int] = None,
    ) -> dict:
        """
        Amend an existing order's price and/or size in-place.

        This preserves queue position (for size decreases) and is more
        efficient than cancel+replace.
        """
        body = {}
        if price is not None:
            body["price"] = int(price * 100)  # cents
        if count is not None:
            body["count"] = count

        resp = await self._request(
            "POST",
            f"/trade-api/v2/portfolio/orders/{order_id}/amend",
            body=body,
        )

        if "error" in resp:
            return {"orderID": order_id, "status": "AMEND_FAILED", "reason": resp.get("error", "")}

        order = resp.get("order", resp)
        return {
            "orderID": order.get("order_id", order_id),
            "status": _STATUS_MAP.get(order.get("status", ""), "LIVE"),
        }

    # ------------------------------------------------------------------
    # Batch operations
    # ------------------------------------------------------------------

    async def batch_create_orders(self, orders: List[dict]) -> dict:
        """
        Create up to 20 orders in a single request.

        Each order dict should have: ticker, side, action, type, count, yes_price/no_price.
        """
        body = {"orders": orders[:20]}
        return await self._request(
            "POST",
            "/trade-api/v2/portfolio/orders/batched",
            body=body,
        )

    async def batch_cancel_orders(self, order_ids: List[str]) -> dict:
        """Cancel up to 20 orders in a single request."""
        body = {"ids": order_ids[:20]}
        return await self._request(
            "DELETE",
            "/trade-api/v2/portfolio/orders/batched",
            body=body,
        )

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    async def get_orderbook(self, ticker: str, depth: int = 10) -> dict:
        """
        Get the order book for a market.

        Returns:
            {"yes": [[price, size], ...], "no": [[price, size], ...]}
            Arrays sorted ascending — last element = best bid.
        """
        resp = await self._request(
            "GET",
            f"/trade-api/v2/markets/{ticker}/orderbook",
            params={"depth": depth},
        )
        return resp

    async def get_markets(
        self,
        series_ticker: str,
        status: str = "open",
        limit: int = 100,
    ) -> list:
        """
        Get markets for a series.

        Args:
            series_ticker: e.g., "KXBTC15M"
            status: "open", "closed", "settled"
            limit: Max number of markets to return.

        Returns:
            List of market dicts.
        """
        resp = await self._request(
            "GET",
            "/trade-api/v2/markets",
            params={
                "series_ticker": series_ticker,
                "status": status,
                "limit": limit,
            },
        )
        return resp.get("markets", [])

    async def get_series(self, series_ticker: str) -> dict:
        """Get series metadata (includes fee_multiplier)."""
        return await self._request(
            "GET",
            f"/trade-api/v2/series/{series_ticker}",
        )

    async def get_fills(
        self,
        ticker: Optional[str] = None,
        limit: int = 100,
    ) -> list:
        """Get recent fills for the portfolio."""
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        resp = await self._request(
            "GET",
            "/trade-api/v2/portfolio/fills",
            params=params,
        )
        return resp.get("fills", [])

    async def get_positions(self, ticker: Optional[str] = None) -> list:
        """Get current portfolio positions."""
        params = {}
        if ticker:
            params["ticker"] = ticker
        resp = await self._request(
            "GET",
            "/trade-api/v2/portfolio/positions",
            params=params,
        )
        return resp.get("market_positions", [])

    async def get_balance(self) -> Decimal:
        """Get account balance in dollars."""
        resp = await self._request("GET", "/trade-api/v2/portfolio/balance")
        # Balance is in cents
        balance_cents = resp.get("balance", 0)
        return Decimal(str(balance_cents)) / Decimal("100")
