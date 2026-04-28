"""Smoke test: authenticate to Kalshi and fetch the account balance.

Reads credentials from environment. Defaults to demo. Set
KALSHI_USE_DEMO=false in config or pass --live to use production keys.
"""
import asyncio
import os
import sys

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import KALSHI_BASE_URL, KALSHI_DEMO_URL, KALSHI_USE_DEMO
from src.auth.kalshi_auth import load_from_env


async def main():
    auth = load_from_env(use_demo=KALSHI_USE_DEMO)
    base_url = KALSHI_DEMO_URL if KALSHI_USE_DEMO else KALSHI_BASE_URL
    path = "/trade-api/v2/portfolio/balance"
    url = f"{base_url}{path}"

    headers = auth.sign_request("GET", path)
    print(f"Mode: {'demo' if KALSHI_USE_DEMO else 'live'}")
    print(f"URL: {url}")

    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=headers) as resp:
            print(f"Status: {resp.status}")
            print(f"Response: {await resp.text()}")


if __name__ == "__main__":
    asyncio.run(main())
