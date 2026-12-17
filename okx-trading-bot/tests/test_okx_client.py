"""Public OKX client: verify the exact requested URL via a fake transport.

Regression for the regime/spot market mismatch: the futures regime strategy
trades BTC-USDT-SWAP and must read its own daily candles, never the spot
BTC-USDT series used by the trend bot / AI context.
"""

from __future__ import annotations

import unittest
from urllib.parse import parse_qs, urlsplit

from bot.okx_client import OkxClient
from config import Config


class RecordingTransport:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> dict:
        self.urls.append(url)
        return {"code": "0", "data": [["1", "1", "1", "1", "1", "1", "1", "1", "1"]]}

    @property
    def last(self) -> tuple[str, dict[str, list[str]]]:
        split = urlsplit(self.urls[-1])
        return split.path, parse_qs(split.query)


class OkxClientDailyCandlesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.transport = RecordingTransport()
        self.client = OkxClient(Config(), transport=self.transport, sleeper=lambda _s: None)

    def test_get_swap_daily_candles_requests_btc_usdt_swap_1dutc(self) -> None:
        self.client.get_swap_daily_candles(limit=100)
        path, query = self.transport.last
        self.assertEqual(path, "/api/v5/market/candles")
        self.assertEqual(query["instId"], ["BTC-USDT-SWAP"])
        self.assertEqual(query["bar"], ["1Dutc"])
        self.assertEqual(query["limit"], ["100"])

    def test_get_daily_candles_still_requests_spot_btc_usdt_1dutc(self) -> None:
        """Unchanged: the spot getter used by the trend bot / AI context stays spot."""
        self.client.get_daily_candles(limit=100)
        path, query = self.transport.last
        self.assertEqual(path, "/api/v5/market/candles")
        self.assertEqual(query["instId"], ["BTC-USDT"])
        self.assertEqual(query["bar"], ["1Dutc"])

    def test_swap_and_spot_getters_use_different_instruments(self) -> None:
        self.client.get_daily_candles(limit=10)
        spot_inst = self.transport.last[1]["instId"]
        self.client.get_swap_daily_candles(limit=10)
        swap_inst = self.transport.last[1]["instId"]
        self.assertNotEqual(spot_inst, swap_inst)
        self.assertEqual(spot_inst, ["BTC-USDT"])
        self.assertEqual(swap_inst, ["BTC-USDT-SWAP"])

    def test_get_swap_daily_candles_validates_limit(self) -> None:
        with self.assertRaises(ValueError):
            self.client.get_swap_daily_candles(limit=0)
        with self.assertRaises(ValueError):
            self.client.get_swap_daily_candles(limit=301)


if __name__ == "__main__":
    unittest.main()
