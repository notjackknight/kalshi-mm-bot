"""
Configurable parameters for the Kalshi Market Making Bot.

ALL monetary values use Decimal. Never use float for money.
"""

from decimal import Decimal
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Binance Price Feed
# ---------------------------------------------------------------------------
# Ordered fallback: try global data endpoints first, then Binance.US
BINANCE_WS_URLS = [
    "wss://data-stream.binance.vision/ws/btcusdt@aggTrade",  # global, no geo-block
    "wss://stream.binance.us:9443/ws/btcusdt@aggTrade",      # US-accessible
]
BINANCE_HEARTBEAT_TIMEOUT_S = 30  # reconnect if no message for this long
BINANCE_RECONNECT_DELAY_S = 1
BINANCE_MAX_RECONNECT_DELAY_S = 30

# Price feed must have received a trade within this window to be "healthy"
PRICE_FEED_STALE_THRESHOLD_S = 5


# ---------------------------------------------------------------------------
# Kalshi APIs
# ---------------------------------------------------------------------------
KALSHI_BASE_URL = "https://api.elections.kalshi.com"
KALSHI_DEMO_URL = "https://demo-api.kalshi.co"
KALSHI_WS_URL = "wss://api.elections.kalshi.com"
KALSHI_DEMO_WS_URL = "wss://demo-api.kalshi.co"

# Use demo environment (set True for demo-api.kalshi.co, False for production)
KALSHI_USE_DEMO = True

# Market discovery
KALSHI_DISCOVERY_INTERVAL_S = 30

# Multi-asset scanner: which series tickers and timeframes to discover
SCANNER_ASSETS = ["btc"]
SCANNER_TIMEFRAMES = ["15m", "1h"]  # 15m confirmed; 1h may have zero markets

# Kalshi series tickers by asset and timeframe
KALSHI_SERIES_TICKERS = {
    ("btc", "15m"): "KXBTC15M",
    ("btc", "1h"): "KXBTC1H",      # May not exist yet — feed discovers 0 markets gracefully
    ("eth", "15m"): "KXETH15M",
    ("sol", "15m"): "KXSOL15M",
}

# Rate limits (Basic tier — apply for Advanced for 30/30)
KALSHI_READ_RATE_LIMIT = 20     # requests per second
KALSHI_WRITE_RATE_LIMIT = 10    # requests per second

# Order book polling
ORDERBOOK_POLL_INTERVAL_S = 2

# Legacy Polymarket constants (kept for backward compat with tests/latency arb)
POLYMARKET_CLOB_URL = "https://clob.polymarket.com"
POLYMARKET_GAMMA_URL = "https://gamma-api.polymarket.com"
POLYMARKET_CHAIN_ID = 137
GAMMA_POLL_INTERVAL_S = 30


# ---------------------------------------------------------------------------
# Spread Calculator (Market Making)
# ---------------------------------------------------------------------------
# Reference combined cost for analytics/logging only — NOT a placement gate.
# The real strategy profits from aggregate P&L across hundreds of markets,
# not from guaranteeing each market's combined cost < $1.00.
TARGET_SPREAD = Decimal("0.97")

# Offset above best bid to get queue priority (in price units, e.g. $0.01)
BID_OFFSET = Decimal("0.01")

# --- Kalshi quadratic fee formula ---
# taker_fee = fee_multiplier * price * (1 - price)
# maker_fee = fee_multiplier * 0.25 * price * (1 - price)
# KXBTC15M confirmed fee_multiplier = 1.0 via API (2026-03-13).
# At p=0.50: taker_fee = 1.0 * 0.25 = $0.25/contract, maker_fee = $0.0625/contract.
KALSHI_FEE_MULTIPLIER = Decimal("1.0")            # confirmed via API for crypto series
KALSHI_MAKER_FEE_FRACTION = Decimal("0.25")       # maker pays 25% of taker fee

# Legacy Polymarket price-dependent fee rates (kept for backward compat)
FEE_BASE_RATE_5M = Decimal("0.0044")
FEE_BASE_RATE_15M = Decimal("0.0156")
FEE_BASE_RATE_1H = Decimal("0.0156")
MAKER_REBATE_FRACTION = Decimal("0.5")
MAKER_REBATE_BPS = Decimal("10")
TAKER_FEE_BPS = Decimal("10")

# Price bounds for bid placement
MM_MIN_BID_PRICE = Decimal("0.05")
MM_MAX_BID_PRICE = Decimal("0.95")

# Minimum order size (contracts)
MM_MIN_BOOK_SIZE = Decimal("1")  # Kalshi minimum = 1 contract

# Time remaining threshold: stop quoting when window is about to expire
MM_MIN_TIME_REMAINING_S = Decimal("30")

# Multi-level grid: orders per side per market and price gap between levels
MM_NUM_LEVELS = 3
MM_LEVEL_SPACING = Decimal("0.02")


# ---------------------------------------------------------------------------
# Confidence Model — calibrated from 30-day tick-level backtest
# (data/backtest_15m_tick.csv — 51M aggTrades, 1-second resolution)
# ---------------------------------------------------------------------------
# Minimum absolute BTC return to even consider a signal
BTC_RETURN_THRESHOLD = Decimal("0.0030")  # 0.30% — DIAGNOSTIC (was 0.50%)

# Time window for trading: only fire in the final seconds before resolution
MIN_TIME_REMAINING_S = Decimal("3")   # need time for FOK execution
MAX_TIME_REMAINING_S = Decimal("30")  # DIAGNOSTIC (was 15) — widened for observation

# Target market windows (15-minute brackets only for now)
TARGET_WINDOWS = ["15m"]

# Minimum predicted probability of winning
CONFIDENCE_THRESHOLD = Decimal("0.975")  # 97.5%

# Minimum expected value per dollar risked, after fees
MIN_EV = Decimal("0.15")  # $0.15 per $1.00

# Lookup table path (relative to project root)
CONFIDENCE_TABLE_PATH = "data/backtest_15m_tick.csv"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
ORDER_TYPE = "FOK"  # Fill-or-Kill only

# Maximum amount to risk on a single trade
MAX_TRADE_SIZE_USDC = Decimal("50.00")

# Maximum price to pay for a token (avoid buying at 0.99 for 0.01 edge)
MAX_TOKEN_PRICE = Decimal("0.95")

# Minimum price to pay (avoid dust / illiquid tokens)
MIN_TOKEN_PRICE = Decimal("0.80")

# Slippage tolerance — max deviation from quoted price
MAX_SLIPPAGE_PCT = Decimal("0.005")  # 0.5%

# Legacy flat fee rate — NOT used by MM (see FEE_BASE_RATE_* above).
FEE_RATE_BPS = Decimal("10")  # kept for legacy FOK executor


# ---------------------------------------------------------------------------
# Risk / Kill Switch (calibrated for market making)
# ---------------------------------------------------------------------------
# Cumulative loss that triggers full shutdown (Decimal USDC)
KILL_SWITCH_MAX_LOSS = Decimal("1000.00")

# Max consecutive missed fills before pausing
MAX_CONSECUTIVE_MISSED_FILLS = 5

# Max open positions at once (up to ~48 markets × 2 sides)
MAX_OPEN_POSITIONS = 100

# Daily loss limit
DAILY_LOSS_LIMIT = Decimal("500.00")

# Max trades per day (circuit breaker — reference account does 1,300+ markets/day)
MAX_TRADES_PER_DAY = 5000

# Max consecutive losses before pausing (normal in MM; aggregate P&L matters)
MAX_CONSECUTIVE_LOSSES = 20

# Max total deployed capital at any time (Decimal USDC)
MAX_DEPLOYED_CAPITAL = Decimal("10000.00")

# Max positions in one direction (all Up or all Down)
MAX_POSITIONS_PER_SIDE = 50

# Starting capital for paper trading (Decimal USDC)
INITIAL_CAPITAL = Decimal("5000.00")

# --- Market-making specific risk limits ---
# Max unhedged directional exposure across all markets (Decimal USDC)
MAX_DIRECTIONAL_EXPOSURE = Decimal("2000.00")

# Max capital allocated to a single market (Decimal USDC)
MAX_CAPITAL_PER_MARKET = Decimal("200.00")

# Per-market loss flag threshold — log warning if a single market loses more (Decimal USDC)
MAX_LOSS_PER_MARKET = Decimal("50.00")

# --- Inventory skew (adverse selection protection) ---
# When the bot has more contracts on one side than the other, skew pricing
# to attract fills on the underweight side and repel fills on the overweight side.
# Skew = (yes_qty - no_qty) / SKEW_SENSITIVITY, clamped to [-1, 1].
# YES bid is reduced by skew * SKEW_MAX_CENTS, NO bid is increased by same.
INVENTORY_SKEW_MAX_CENTS = Decimal("0.05")   # max skew at full imbalance ($0.05)
INVENTORY_SKEW_SENSITIVITY = Decimal("30")   # contracts delta for full skew
# Hard cutoff: block the overweight side entirely when imbalance exceeds this
INVENTORY_IMBALANCE_HARD_LIMIT = Decimal("50")  # contract delta to block overweight side


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Log every signal/order/fill to a structured JSON file
TRADE_LOG_FILE = "trades.jsonl"
SIGNAL_LOG_FILE = "signals.jsonl"


# ---------------------------------------------------------------------------
# Environment Variable Keys (loaded at runtime, never hardcoded)
# ---------------------------------------------------------------------------
ENV_KALSHI_API_KEY_ID = "KALSHI_API_KEY_ID"
ENV_KALSHI_PRIVATE_KEY_PATH = "KALSHI_PRIVATE_KEY_PATH"
ENV_KALSHI_DEMO_API_KEY_ID = "KALSHI_DEMO_API_KEY_ID"
ENV_KALSHI_DEMO_PRIVATE_KEY_PATH = "KALSHI_DEMO_PRIVATE_KEY_PATH"


# ---------------------------------------------------------------------------
# Operational
# ---------------------------------------------------------------------------
DRY_RUN = True  # paper-trade by default; must explicitly disable
SHUTDOWN_GRACE_PERIOD_S = 5
