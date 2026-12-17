"""TDD for the Lead's gap: `_attempt_entry` journaled OPEN_SENT with a blocking SQLite
INSERT (`store.event`) strictly BETWEEN the final halt/day/band/window guard and the actual
`place_ioc_limit` POST. A slow/contended journal write there (or a HALT/time jump landing
inside it) was never re-checked afterwards, so a stale/halted attempt could still be sent.

These tests intercept the LAST pre-send journal write itself (never `get_meta`) and inject
either a HALT or a +6s clock jump as a side effect of that very write. Against the unfixed
code (where the last pre-send write is `OPEN_SENT`, immediately followed by the POST with
nothing re-checked) this reproduces the gap: the POST still goes out / a false OPEN_SENT is
recorded for a voided attempt -- RED.

The fix must journal a durable `OPEN_INTENT` BEFORE the final guard, re-check halt, resample
the clock and re-validate day/band/window strictly AFTER that write returns, with no blocking
call between the guard and `place_ioc_limit`, and record `OPEN_SENT` only AFTER the actual
attempt (including rejects/uncertain outcomes) -- GREEN.

Uses the real FuturesClient/FuturesTrader/FuturesStore against FakeSwap (fake transport),
never the network.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bot.demo_client import DemoCredentials
from bot.futures_trader import (FuturesClient, FuturesSettings, FuturesStore, FuturesTrader,
                                SwapInstrument)
from config import Config
from tests.test_futures_trader import FakeSwap, FakeAnalyst, long, NOW, CT


def band(buy, sell, ts_ms, enabled=True):
    return (D(buy), D(sell), ts_ms, enabled)


# Journal-write kinds that legitimately precede a POST, across both the unfixed code (where
# OPEN_SENT itself is the last pre-send write) and the fixed code (OPEN_INTENT is).
LAST_PRE_SEND_KINDS = ("OPEN_SENT", "OPEN_INTENT")


class OpenSentJournalGapTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.okx = FakeSwap()
        self.okx.price = D("43570.4")
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        self.now = NOW
        self.client = FuturesClient(Config(mode="DEMO"), DemoCredentials("k", "s", "p"),
                                    transport=self.okx, sleeper=lambda _s: None, clock=lambda: self.now)
        self.store = FuturesStore(self.root / "futures.sqlite3")
        self.analyst = FakeAnalyst()
        self.messages: list[str] = []
        self.trader = FuturesTrader(
            client=self.client, store=self.store, settings=FuturesSettings(), analyst=self.analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            notifier=self.messages.append, clock=lambda: self.now, sleeper=lambda _s: None)

    def tick(self):
        self.okx.now_ms = int(self.now.timestamp() * 1000)
        return self.trader.step()

    def post_orders(self):
        return [c for c in self.okx.calls if c[0] == "POST" and c[1] == "/api/v5/trade/order"]

    def _intercept_last_pre_send_write(self, side_effect):
        """Patch `store.event` so that the FIRST write of a last-pre-send kind triggers
        `side_effect` right after the write itself lands, before returning to the caller --
        exactly modeling a blocking INSERT whose own duration lets the world change."""
        original_event = self.store.event
        state = {"done": False}

        def intercepted(now, kind, detail):
            original_event(now, kind, detail)
            if kind in LAST_PRE_SEND_KINDS and not state["done"]:
                state["done"] = True
                side_effect()

        self.store.event = intercepted

    # --- RED: a HALT landing inside the last pre-send journal write must still be honored ---

    def test_halt_injected_during_last_pre_send_write_blocks_the_initial_send(self) -> None:
        self._intercept_last_pre_send_write(
            lambda: self.store.record_halt(self.now, "halt injected during last pre-send write"))
        self.analyst.answers.append(long())
        self.tick()
        self.assertEqual(self.post_orders(), [])                      # no IOC ever sent
        self.assertEqual(self.store.count_events("OPEN_SENT"), 0)     # no false OPEN_SENT

    # --- RED: a +6s delay (band goes stale) landing inside that same write ------------------

    def test_delay_injected_during_last_pre_send_write_blocks_the_initial_send(self) -> None:
        def delay():
            self.now += timedelta(seconds=6)
            self.okx.now_ms = int(self.now.timestamp() * 1000)

        self._intercept_last_pre_send_write(delay)
        self.analyst.answers.append(long())
        self.tick()
        self.assertEqual(self.post_orders(), [])
        self.assertEqual(self.store.count_events("OPEN_SENT"), 0)

    # --- RED: same gap on the RETRY attempt after an unambiguous 51006 ----------------------

    def test_halt_injected_during_last_pre_send_write_blocks_the_retry(self) -> None:
        orig_call = self.okx
        state = {"n": 0}

        def flaky(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc" and state["n"] == 0:
                    state["n"] += 1
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky

        def intercept_retry_attempts_own_write():
            """Trigger on the FIRST pre-send-kind write that belongs to attempt 2 specifically
            (identified by 'попытка 2' in its own detail text) -- robust to whether the
            implementation journals one such write per attempt (fixed: OPEN_INTENT) or reuses
            the same kind pre- and post-send (unfixed: OPEN_SENT)."""
            original_event = self.store.event
            state = {"done": False}

            def intercepted(now, kind, detail):
                original_event(now, kind, detail)
                if kind in LAST_PRE_SEND_KINDS and "попытка 2" in detail and not state["done"]:
                    state["done"] = True
                    self.store.record_halt(self.now, "halt injected during retry's pre-send write")

            self.store.event = intercepted

        intercept_retry_attempts_own_write()
        self.analyst.answers.append(long())
        self.tick()
        self.assertEqual(len(self.post_orders()), 1)          # only the first, VOIDed attempt
        # Attempt 1 really was sent and really was rejected, so its own OPEN_SENT is legitimate;
        # attempt 2 (the retry) must never get one at all, since the halt voided it before send.
        with self.store._db() as db:
            open_sent_details = [r["detail"] for r in db.execute(
                "SELECT detail FROM events WHERE kind='OPEN_SENT'").fetchall()]
        self.assertFalse(any("попытка 2" in d for d in open_sent_details))
        self.assertIsNone(self.store.active_position())


if __name__ == "__main__":
    unittest.main()
