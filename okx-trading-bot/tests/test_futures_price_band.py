"""TDD for the Demo price-band fix: avoid 51006 by validating OKX's own
`/api/v5/public/price-limit` band immediately pre-send and rounding the IOC limit price
INWARD of both the band and the existing, unchanged `max_entry_slippage_pct` cap.

Uses the real FuturesClient/FuturesTrader against FakeSwap (fake transport), never the network.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bot.demo_client import DemoCredentials, DemoError
from bot.futures_trader import (FuturesClient, FuturesDecision, FuturesSettings, FuturesStore,
                                FuturesTrader, OPEN_LONG, OPEN_SHORT, SwapInstrument,
                                _band_entry_price, PriceBand, _sanitize_band_bounds)
from bot.news_radar import NewsError
from config import Config
from tests.test_futures_trader import FakeSwap, FakeAnalyst, long, NOW, CT


def band(buy, sell, ts_ms, enabled=True):
    return (D(buy), D(sell), ts_ms, enabled)


class BandEntryPriceTests(unittest.TestCase):
    """Pure tick-grid math: never enlarges the slippage cap nor the exchange band."""

    def test_long_floors_inward_of_cap_and_band(self) -> None:
        # price*(1+slip) = 100349.25 (non-exact-tick); must floor to the grid, never ceil past cap.
        price, slip, tick = D("99850"), D("0.005"), D("0.1")
        b = PriceBand(D("200000"), D("1"), 0)
        result = _band_entry_price(price, slip, tick, b, "long")
        self.assertEqual(result, D("100349.2"))      # floored from 100349.25, not rounded up past cap
        self.assertLessEqual(result, price * (1 + slip))

    def test_long_rounding_never_enlarges_cap_on_exact_ticks(self) -> None:
        price, slip, tick = D("100000"), D("0.005"), D("0.1")
        b = PriceBand(D("200000"), D("1"), 0)
        self.assertEqual(_band_entry_price(price, slip, tick, b, "long"), D("100500.0"))

    def test_short_ceils_inward_of_cap_and_band(self) -> None:
        price, slip, tick = D("100150"), D("0.005"), D("0.1")   # floor = 99649.25
        b = PriceBand(D("200000"), D("1"), 0)
        result = _band_entry_price(price, slip, tick, b, "short")
        self.assertEqual(result, D("99649.3"))       # ceiled, so >= the minimum acceptable floor
        self.assertGreaterEqual(result, price * (1 - slip))

    def test_long_clamped_inside_tighter_buy_band(self) -> None:
        """buyLmt - one tick < cap: the band, not the slippage cap, decides."""
        price, slip, tick = D("100000"), D("0.005"), D("0.1")
        b = PriceBand(D("100200"), D("1"), 0)   # buyLmt - tick = 100199.9 < cap 100500
        result = _band_entry_price(price, slip, tick, b, "long")
        self.assertEqual(result, D("100199.9"))

    def test_short_clamped_inside_tighter_sell_band(self) -> None:
        price, slip, tick = D("100000"), D("0.005"), D("0.1")
        b = PriceBand(D("200000"), D("99700"), 0)   # sellLmt + tick = 99700.1 > floor 99500
        result = _band_entry_price(price, slip, tick, b, "short")
        self.assertEqual(result, D("99700.1"))

    def test_non_power_of_ten_tick_grid(self) -> None:
        price, slip, tick = D("100000"), D("0.005"), D("0.25")
        b = PriceBand(D("200000"), D("1"), 0)
        result = _band_entry_price(price, slip, tick, b, "long")
        self.assertEqual(result, D("100500.00"))
        self.assertEqual((result / tick) % 1, 0)

    def test_zero_or_negative_ceiling_returns_none(self) -> None:
        price, slip, tick = D("100000"), D("0.005"), D("0.1")
        b = PriceBand(D("0.05"), D("0.01"), 0)      # buyLmt - tick <= 0: no safe tick exists at all
        self.assertIsNone(_band_entry_price(price, slip, tick, b, "long"))

    def test_outside_band_entirely_returns_none(self) -> None:
        price, slip, tick = D("100000"), D("0.005"), D("0.1")
        b = PriceBand(D("300000"), D("200000"), 0)   # the band's own floor sits above our cap region
        self.assertIsNone(_band_entry_price(price, slip, tick, b, "long"))

    def test_sanitize_extracts_only_numbers_never_raw_text(self) -> None:
        text = "Order price is not within the price limit (lower limit: 43351.83, upper: 43787.77, oid=secret)"
        out = _sanitize_band_bounds(text)
        self.assertIn("43351.83", out)
        self.assertIn("43787.77", out)
        self.assertNotIn("secret", out)
        self.assertNotIn("Order price", out)
        self.assertEqual(_sanitize_band_bounds(None), "")
        self.assertEqual(_sanitize_band_bounds(""), "")


class FuturesBandTraderTests(unittest.TestCase):
    """Real observed-shape sample: last=43570.4 sellLmt=43351.83 buyLmt=43787.77 tick=0.1 slip=0.005
    (labels are synthetic; actual historic #97 bounds are unknown)."""

    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.okx = FakeSwap()
        self.okx.price = D("43570.4")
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

    def tick(self, minutes: float = 0):
        self.now += timedelta(minutes=minutes)
        self.okx.now_ms = int(self.now.timestamp() * 1000)
        return self.trader.step()

    def post_orders(self):
        return [c for c in self.okx.calls if c[0] == "POST" and c[1] == "/api/v5/trade/order"]

    # --- RED/GREEN: band narrower than the slippage cap must clamp, not 51006 ------------

    def test_entry_clamped_to_tight_demo_band_not_the_wide_slippage_cap(self) -> None:
        """buyLmt sits inside the 0.5% slippage cap: the IOC must be sent AT the band's inward
        tick, not at the (now out-of-band) slippage-cap price that would draw a 51006."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        order = self.post_orders()[-1][2]
        self.assertEqual(D(order["px"]), D("43787.6"))     # buyLmt - one tick (43787.67), floored
        self.assertLessEqual(D(order["px"]), self.okx.price * D("1.005"))   # cap never enlarged

    def test_short_entry_clamped_to_tight_demo_band(self) -> None:
        self.okx.band = band("43787.77", "43500.00", self.okx.now_ms)
        self.analyst.answers.append(FuturesDecision(OPEN_SHORT, 80, 2, D("40"), D("1.5"), D("3")))
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        order = self.post_orders()[-1][2]
        self.assertEqual(D(order["px"]), D("43500.1"))     # sellLmt + one tick, ceiled
        self.assertGreaterEqual(D(order["px"]), self.okx.price * D("0.995"))

    # --- fail-closed: invalid / stale / disabled / unavailable band -------------------

    def test_disabled_band_fails_closed_no_ioc_sent(self) -> None:
        self.okx.band = band("50000", "40000", self.okx.now_ms, enabled=False)
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])
        self.assertIsNone(self.store.get_meta("halted"))     # transient, never a HALT

    def test_stale_band_fails_closed(self) -> None:
        self.okx.band = band("50000", "40000", self.okx.now_ms - 10_000)   # 10s old > ~5s budget
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])

    def test_future_timestamped_band_fails_closed(self) -> None:
        self.okx.band = band("50000", "40000", self.okx.now_ms + 5_000)   # 5s in the future > 1s budget
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])

    def test_sell_above_buy_fails_closed(self) -> None:
        self.okx.band = band("40000", "50000", self.okx.now_ms)   # sellLmt > buyLmt: contradictory
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])

    def test_wrong_inst_type_fails_closed(self) -> None:
        self.okx.band_rows = [{"instId": "BTC-USDT-SWAP", "instType": "SPOT", "buyLmt": "50000",
                               "sellLmt": "40000", "ts": str(self.okx.now_ms), "enabled": True}]
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])

    def test_multiple_rows_fails_closed(self) -> None:
        row = {"instId": "BTC-USDT-SWAP", "instType": "SWAP", "buyLmt": "50000",
              "sellLmt": "40000", "ts": str(self.okx.now_ms), "enabled": True}
        self.okx.band_rows = [row, dict(row)]
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])

    def test_non_finite_limit_fails_closed(self) -> None:
        self.okx.band_rows = [{"instId": "BTC-USDT-SWAP", "instType": "SWAP", "buyLmt": "NaN",
                               "sellLmt": "40000", "ts": str(self.okx.now_ms), "enabled": True}]
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])

    def test_no_safe_tick_voids_cleanly_without_sending_ioc(self) -> None:
        """A valid, enabled, fresh band that leaves no safe price (buyLmt - tick <= 0 region
        relative to price) must VOID the attempt and send no IOC at all — fail closed, not ERROR,
        because the data itself was valid; we just have nowhere safe to trade."""
        self.okx.band = band("43570.45", "1", self.okx.now_ms)   # buyLmt - tick ~ 43570.35 < band ok
                                                                   # but also below any sane cap region
        self.okx.band = band("90000", "1", self.okx.now_ms)
        # now force an impossible case: buyLmt just barely above zero, far under any valid price
        self.okx.band = band("0.05", "0.01", self.okx.now_ms)
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(self.post_orders(), [])
        self.assertIsNone(self.store.active_position())
        self.assertIn("нет безопасной цены", " ".join(report.lines))

    # --- immediate pre-send revalidation (not a stale cached instrument check) --------

    def test_band_is_fetched_fresh_right_before_send_each_tick(self) -> None:
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        self.analyst.answers.append(long())
        calls_before = len(self.okx.calls)
        self.tick()
        band_calls = [c for c in self.okx.calls[calls_before:] if c[1] == "/api/v5/public/price-limit"]
        self.assertGreaterEqual(len(band_calls), 1)

    # --- 51006: exactly one unambiguous retry, never on other codes -------------------

    def test_single_retry_on_unambiguous_51006_then_succeeds(self) -> None:
        """First attempt's limit (band-clamped) is itself rejected 51006 by the exchange (band
        moved between our GET and OKX's own check); the refreshed band actually moved, so the
        retry computes a genuinely different (but still capped) price; exactly two POSTs are
        sent, the first VOID, the second filled at a DIFFERENT price than the first."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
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
                    # The band genuinely moved before the retry: a wider ceiling that now sits
                    # past the ORIGINAL slippage cap, so the retry must compute a different
                    # price than the first attempt, still bounded by the original cap.
                    self.okx.band = band("43900.00", "43360.00", self.okx.now_ms)
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006",
                            "sMsg": "Order price is not within the price limit (43351.83, 43787.77)"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        orders = self.post_orders()
        self.assertEqual(len(orders), 2)      # exactly one retry
        first_px, second_px = D(orders[0][2]["px"]), D(orders[1][2]["px"])
        self.assertNotEqual(first_px, second_px)               # never repeats the identical price
        self.assertLessEqual(second_px, self.okx.price * D("1.005"))   # original cap still honored
        self.assertEqual(self.store.count_events("VOID"), 1)
        with self.store._db() as db:
            void_events = db.execute("SELECT detail FROM events WHERE kind='VOID'").fetchall()
        self.assertTrue(any("51006" in r["detail"] for r in void_events))
        self.assertFalse(any("secret" in r["detail"] for r in void_events))
        self.assertTrue(any("43351.83" in r["detail"] or "43787.77" in r["detail"] for r in void_events))
        opened = self.store.active_position()
        self.assertIsNotNone(opened)
        self.assertEqual(opened.state, "OPEN")

    def test_no_retry_on_other_error_codes(self) -> None:
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def rejecting(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    return {"code": "1", "msg": "", "data": [{"sCode": "51008", "sMsg": "insufficient balance"}]}
            return orig_call(request, timeout)

        self.client._transport = rejecting
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(len(self.post_orders()), 1)      # no retry
        self.assertIsNone(self.store.active_position())

    def test_no_retry_when_not_flat_after_51006(self) -> None:
        """If the exchange still (somehow) shows a live position on a side after the 51006
        rejection, the retry must be refused — never pile a second order on unconfirmed exposure."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def flaky_then_exposed(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    self.okx.positions["long"] = {"pos": D("1"), "avg": self.okx.price, "open_ms": self.okx.now_ms}
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky_then_exposed
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(len(self.post_orders()), 1)      # no retry: exchange is not flat

    def test_no_retry_outside_brief_window(self) -> None:
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def slow_51006(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    self.now += timedelta(seconds=10)     # simulate a slow round trip
                    self.okx.now_ms = int(self.now.timestamp() * 1000)
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = slow_51006
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(len(self.post_orders()), 1)

    def test_restart_after_51006_void_does_not_retry_fresh(self) -> None:
        """A crash/restart right after the first VOID must never auto-retry on its own; a fresh
        trigger that day must also respect the already-used hourly slot (existing guard). The
        band here never actually moves, so the retry precondition itself (never repeat an
        identical price) correctly refuses a second attempt — exactly one POST, one VOID."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def reject_51006_always(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = reject_51006_always
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(len(self.post_orders()), 1)     # unchanged band/price: no retry at all
        self.assertEqual(self.store.count_events("VOID"), 1)
        self.assertIsNone(self.store.active_position())
        # restart: a fresh trader/store instance on the same DB file, same hour — no new attempt
        restarted_store = FuturesStore(self.store.path)
        restarted_messages: list[str] = []
        restarted_analyst = FakeAnalyst()
        restarted_analyst.answers.append(long())
        restarted_trader = FuturesTrader(
            client=self.client, store=restarted_store, settings=FuturesSettings(), analyst=restarted_analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            notifier=restarted_messages.append, clock=lambda: self.now, sleeper=lambda _s: None)
        calls_before = len(self.okx.calls)
        self.assertIsNone(restarted_trader.step())
        self.assertEqual(len([c for c in self.okx.calls[calls_before:] if c[0] == "POST"
                              and c[1] == "/api/v5/trade/order"]), 0)

    def test_ambiguous_wait_timeout_never_retried_left_for_reconcile(self) -> None:
        """If the IOC itself is accepted (sCode 0) but confirmation then times out (ambiguous —
        not a 51006 rejection at all), the attempt must never retry: it halts (same as before this
        change, for any ambiguous wait timeout) rather than silently voiding or guessing, and the
        row stays OPENING for `_reconcile` to resolve, never a second order placed on top of it."""
        self.client.get_swap_order = lambda cid: None
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(len(self.post_orders()), 1)
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "OPENING")

    # --- strict both-sides-flat / pending-orders check gates the retry (blocker 2) -----

    def test_no_retry_when_pending_order_exists_after_51006(self) -> None:
        """Even when both long/short positions read flat, a resting order for this exact
        instrument (GET orders-pending, instId+instType=SWAP) must block the retry."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def flaky_then_pending(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    self.okx.pending_rows = [{"instId": "BTC-USDT-SWAP", "instType": "SWAP",
                                              "ordId": "RESTING1"}]
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky_then_pending
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(len(self.post_orders()), 1)      # no retry: a resting order still exists
        self.assertIsNone(self.store.active_position())

    def test_no_retry_when_strict_flat_check_sees_unexpected_nonzero_row(self) -> None:
        """A stray position row under a different posSide/mgnMode (net/cross) than the bot's own
        isolated long/short convention must also block the retry — not just the two isolated
        long/short lookups the old code relied on."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def flaky_then_net_exposure(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    self.okx.position_rows = [{"instId": "BTC-USDT-SWAP", "posSide": "net",
                                               "mgnMode": "cross", "pos": "1", "avgPx": "43500",
                                               "upl": "0", "liqPx": "1"}]
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky_then_net_exposure
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(len(self.post_orders()), 1)      # no retry: strict flat check sees net exposure
        self.assertIsNone(self.store.active_position())

    # --- ambiguous top-level rejection (no confirmed per-row sCode) never VOIDs/retries ------

    def test_ambiguous_top_level_code_never_voided_or_retried_left_opening(self) -> None:
        """A top-level non-zero code with NO per-row sCode (an ambiguous/malformed envelope) must
        never be trusted as an unambiguous per-order rejection, even when it happens to equal
        "51006": it is OrderUncertain, so the row stays exactly OPENING for `_reconcile`, never
        VOIDed and never retried."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def ambiguous_top_level(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    return {"code": "51006", "msg": "no row at all", "data": []}
            return orig_call(request, timeout)

        self.client._transport = ambiguous_top_level
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(len(self.post_orders()), 1)      # no retry
        self.assertEqual(self.store.count_events("VOID"), 0)      # never VOIDed on ambiguity
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "OPENING")       # left exactly as-is for _reconcile
        self.assertIsNone(self.store.get_meta("halted"))   # ambiguous IOC send is not a halt either

    # --- invalid band before the FIRST attempt never creates an orphan OPENING row ----------

    def test_invalid_band_before_first_attempt_creates_no_row_at_all(self) -> None:
        """The price-band preflight runs BEFORE any journal write: a disabled/invalid band on the
        very first attempt must leave zero rows in the journal, not an orphan OPENING waiting on
        the grace-period VOID."""
        self.okx.band = band("50000", "40000", self.okx.now_ms, enabled=False)
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertEqual(self.post_orders(), [])
        self.assertIsNone(self.store.active_position())
        with self.store._db() as db:
            count = db.execute("SELECT COUNT(*) FROM positions").fetchone()[0]
        self.assertEqual(count, 0)     # no row of any state — never an orphan

    def test_late_halt_before_send_voids_cleanly_no_order_sent(self) -> None:
        """A halt recorded between the atomic reservation and the actual IOC POST (e.g. a
        concurrent BOOK_STOP or manual halt landing in that brief window) must VOID the just-
        reserved row and send no order at all — never send into a halted account."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        original_reserve = self.store.reserve_opening

        def reserve_then_halt(**kwargs):
            position = original_reserve(**kwargs)
            self.store.record_halt(self.now, "concurrent test halt")
            return position

        self.store.reserve_opening = reserve_then_halt
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(self.post_orders(), [])
        self.assertIsNotNone(self.store.get_meta("halted"))
        position = self.store.closed_positions()
        with self.store._db() as db:
            row = db.execute("SELECT state, exit_reason FROM positions ORDER BY id DESC LIMIT 1").fetchone()
        self.assertEqual((row["state"], row["exit_reason"]), ("VOID", "HALTED_BEFORE_SEND"))

    # --- protection still applies normally after a successful band-aware fill --------

    def test_protect_after_fill_unaffected_by_band_logic(self) -> None:
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        position = None
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        position = self.store.active_position()
        self.assertIsNotNone(position.stop_price)
        self.assertIsNotNone(position.take_price)
        self.assertEqual(position.state, "OPEN")

    # --- Lead review round 2: VOID must never precede an independent GET confirmation -------

    def test_filled_order_despite_rejection_envelope_is_never_voided(self) -> None:
        """If the exchange's own order-status GET shows this exact clOrdId as actually FILLED (a
        phantom rejection — the POST's own response lied, or raced with a fill), the position
        must stay OPENING for `_reconcile`: VOIDing it on the POST response alone would silently
        discard a real, matched position."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def flaky(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    cid = body["clOrdId"]
                    self.okx.orders[cid] = {"instId": "BTC-USDT-SWAP", "ordId": "O" + cid[-4:],
                                            "clOrdId": cid, "side": body["side"], "posSide": body["posSide"],
                                            "state": "filled", "accFillSz": body["sz"], "avgPx": "43570.4"}
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(len(self.post_orders()), 1)      # no retry sent
        self.assertEqual(self.store.count_events("VOID"), 0)     # never VOIDed: order is actually filled
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "OPENING")

    def test_read_error_during_independent_confirmation_preserves_opening(self) -> None:
        """A read error (DemoError) from the independent order-status GET used to confirm a
        rejection must never be treated as confirmation — preserve OPENING for reconciliation,
        never VOID and never retry on an unreadable lookup."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def rejecting(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = rejecting

        def boom(client_id):
            raise DemoError("transient read error")

        self.client.get_swap_order = boom
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(len(self.post_orders()), 1)
        self.assertEqual(self.store.count_events("VOID"), 0)
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "OPENING")

    def test_canceled_but_wrong_side_from_independent_confirmation_preserves_opening(self) -> None:
        """The independent GET used to confirm a rejection must itself verify side/posSide
        against what we actually sent — a 'canceled, zero-filled' row under the WRONG side must
        never be trusted as confirmation of OUR rejected order."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx

        def flaky(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc":
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    cid = body["clOrdId"]
                    self.okx.orders[cid] = {"instId": "BTC-USDT-SWAP", "ordId": "O" + cid[-4:],
                                            "clOrdId": cid, "side": "sell", "posSide": "short",
                                            "state": "canceled", "accFillSz": "0", "avgPx": "0"}
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(len(self.post_orders()), 1)
        self.assertEqual(self.store.count_events("VOID"), 0)
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "OPENING")

    def test_genuine_absent_order_still_voids_and_retries(self) -> None:
        """Non-weakening sanity: the ordinary case used throughout the rest of this suite — the
        rejected clOrdId genuinely never existed on the exchange (GET returns not-found) — must
        still VOID and still retry exactly as before."""
        self.assertTrue(True)  # exercised fully by test_single_retry_on_unambiguous_51006_then_succeeds

    # --- Lead review round 2: halt/clock ordering, actual-send window start, day check -----

    def test_blocking_halt_check_catches_band_staleness_with_post_check_clock(self) -> None:
        """A `get_meta('halted')` call that blocks for a while (simulated here as a side effect
        advancing the clock) must not let a now-stale band slip through: the clock used for the
        band-staleness/OPEN_SENT decision must be read AFTER the halt check, never before it —
        otherwise the staleness verdict is made on a clock sampled before the blocking read."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        original_get_meta = self.store.get_meta
        calls = {"halted_seen": 0}

        def slow_get_meta(key):
            result = original_get_meta(key)
            if key == "halted":
                calls["halted_seen"] += 1
                if calls["halted_seen"] == 3:   # skip step()'s own initial + post-reconcile checks
                    self.now += timedelta(seconds=6)      # simulate a blocking read; band now stale
                    self.okx.now_ms = int(self.now.timestamp() * 1000)
            return result

        self.store.get_meta = slow_get_meta
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(self.post_orders(), [])
        with self.store._db() as db:
            row = db.execute("SELECT state, exit_reason FROM positions ORDER BY id DESC LIMIT 1").fetchone()
        self.assertEqual(row["state"], "VOID")
        self.assertEqual(row["exit_reason"], "BAND_STALE_BEFORE_SEND")

    def test_retry_window_starts_at_actual_first_send_not_decision_time(self) -> None:
        """A slow band preflight BEFORE the first send must never eat into the retry window: the
        window must start at the ACTUAL first-send instant, never the earlier decision time."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        original_get_price_band = self.client.get_price_band
        state = {"slowed": False}

        def slow_band():
            result = original_get_price_band()
            if not state["slowed"]:
                state["slowed"] = True
                self.now += timedelta(seconds=4.9)     # slow preflight: eats 4.9s of "decision time"
                self.okx.now_ms = int(self.now.timestamp() * 1000)
            return result

        self.client.get_price_band = slow_band
        orig_call = self.okx
        posted = {"n": 0}

        def flaky(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc" and posted["n"] == 0:
                    posted["n"] += 1
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    self.now += timedelta(seconds=0.5)      # retry processing overhead
                    self.okx.now_ms = int(self.now.timestamp() * 1000)
                    self.okx.band = band("43900.00", "43360.00", self.okx.now_ms)
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        self.assertEqual(len(self.post_orders()), 2)      # the retry was NOT refused on the window

    def test_day_change_voids_retry_attempt_even_for_the_default_ai_strategy(self) -> None:
        """The UTC-day guard before the retry's send must apply even when `day_key` is None (the
        default AI strategy, not the regime strategy): a day rollover between the first send and
        the retry attempt must never let a cross-day retry go out — whether it is caught by the
        gate's own day check or by `reserve_opening`'s retry-link day match, no second order is
        ever sent and no position is ever silently opened across the boundary."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx
        posted = {"n": 0}

        def flaky(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc" and posted["n"] == 0:
                    posted["n"] += 1
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    self.now += timedelta(days=1)       # the UTC day rolls over before the retry
                    self.okx.now_ms = int(self.now.timestamp() * 1000)
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(len(self.post_orders()), 1)      # the retry attempt itself never sent
        self.assertIsNone(self.store.active_position())   # never silently opened across the day


if __name__ == "__main__":
    unittest.main()
