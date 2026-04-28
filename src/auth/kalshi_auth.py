"""
Kalshi API authentication — RSA-PSS request signing.

Signs each request with:
    message = timestamp_ms + method + path
    signature = RSA-PSS(SHA256, message) → base64

Headers:
    KALSHI-ACCESS-KEY: <api_key_id>
    KALSHI-ACCESS-SIGNATURE: <base64_signature>
    KALSHI-ACCESS-TIMESTAMP: <timestamp_ms>
"""

import base64
import os
import time
from typing import Optional

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding


class KalshiAuth:
    """RSA-PSS authentication for Kalshi API requests."""

    def __init__(
        self,
        api_key_id: Optional[str] = None,
        private_key_path: Optional[str] = None,
        private_key_pem: Optional[bytes] = None,
    ):
        """
        Args:
            api_key_id: Kalshi API key ID. Defaults to KALSHI_API_KEY_ID env var.
            private_key_path: Path to PEM private key file. Defaults to KALSHI_PRIVATE_KEY_PATH env var.
            private_key_pem: Raw PEM bytes (alternative to file path).
        """
        self._api_key_id = api_key_id or os.environ.get("KALSHI_API_KEY_ID", "")
        if not self._api_key_id:
            raise ValueError(
                "Kalshi API key ID required. Set KALSHI_API_KEY_ID env var "
                "or pass api_key_id parameter."
            )

        if private_key_pem:
            pem_data = private_key_pem
        else:
            key_path = private_key_path or os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
            if not key_path:
                raise ValueError(
                    "Kalshi private key required. Set KALSHI_PRIVATE_KEY_PATH env var "
                    "or pass private_key_path parameter."
                )
            with open(key_path, "rb") as f:
                pem_data = f.read()

        self._private_key = serialization.load_pem_private_key(pem_data, password=None)

    @property
    def api_key_id(self) -> str:
        return self._api_key_id

    def sign_request(self, method: str, path: str, timestamp_ms: Optional[int] = None) -> dict:
        """
        Generate authentication headers for a Kalshi API request.

        Args:
            method: HTTP method (GET, POST, DELETE, etc.) — uppercase.
            path: Request path (e.g., /trade-api/v2/markets).
            timestamp_ms: Unix timestamp in milliseconds. Defaults to current time.

        Returns:
            Dict of headers to include in the request.
        """
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)

        timestamp_str = str(timestamp_ms)
        message = timestamp_str + method.upper() + path
        message_bytes = message.encode("utf-8")

        signature = self._private_key.sign(
            message_bytes,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH,
            ),
            hashes.SHA256(),
        )

        sig_b64 = base64.b64encode(signature).decode("utf-8")

        return {
            "KALSHI-ACCESS-KEY": self._api_key_id,
            "KALSHI-ACCESS-SIGNATURE": sig_b64,
            "KALSHI-ACCESS-TIMESTAMP": timestamp_str,
            "Content-Type": "application/json",
        }


def load_from_env(use_demo: bool) -> "KalshiAuth":
    """Load KalshiAuth from environment variables.

    Demo mode reads KALSHI_DEMO_API_KEY_ID and KALSHI_DEMO_PRIVATE_KEY_PATH.
    Live mode reads KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH.
    """
    if use_demo:
        api_key = os.environ.get("KALSHI_DEMO_API_KEY_ID", "")
        key_path = os.environ.get("KALSHI_DEMO_PRIVATE_KEY_PATH", "")
        if not api_key or not key_path:
            raise ValueError(
                "Demo mode requires KALSHI_DEMO_API_KEY_ID and "
                "KALSHI_DEMO_PRIVATE_KEY_PATH environment variables."
            )
    else:
        api_key = os.environ.get("KALSHI_API_KEY_ID", "")
        key_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
        if not api_key or not key_path:
            raise ValueError(
                "Live mode requires KALSHI_API_KEY_ID and "
                "KALSHI_PRIVATE_KEY_PATH environment variables."
            )
    return KalshiAuth(api_key_id=api_key, private_key_path=key_path)
