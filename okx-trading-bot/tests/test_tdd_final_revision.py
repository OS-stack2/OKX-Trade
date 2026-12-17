"""RED-first TDD for the final band/IOC-safety revision (five numbered items).

Uses the real FuturesClient/FuturesTrader/FuturesStore and DemoTradeClient._post against
fake transports (FakeSwap from test_futures_trader, and small local fakes) — never the network.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bot.demo_client import DemoCredentials, DemoError
from bot.demo_trader import DemoApiCodeError, DemoTradeClient, OrderUncertain
from bot.futures_trader import (FuturesClient, FuturesDecision, FuturesSettings, FuturesStore,
                                FuturesTrader, OPEN_LONG, OPEN_SHORT, SwapInstrument,
                                PriceBand, TraderError)
from config import Config
from tests.test_futures_trader import FakeSwap, FakeAnalyst, long, NOW, CT


def band(buy, sell, ts_ms, enabled=True):
    return (D(buy), D(sell), ts_ms, enabled)


# --- (1) retry anchor must be min/max(original, fresh), never original alone -----------

class RetryAnchorTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.okx = FakeSwap()
        self.okx.price = D("100")
        self.now = NOW
        self.client = FuturesClient(Config(mode="DEMO"), DemoCredentials("k", "s", "p"),
                                    transport=self.okx, sleeper=lambda _s: None, clock=lambda: self.now)
        self.store = FuturesStore(self.root / "futures.sqlite3")
        self.analyst = FakeAnalyst()
        self.trader = FuturesTrader(
            client=self.client, store=self.store, settings=FuturesSettings(), analyst=self.analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            notifier=lambda _m: None, clock=lambda: self.now, sleeper=lambda _s: None)
        self.okx.now_ms = int(self.now.timestamp() * 1000)

    def test_long_retry_anchor_uses_min_of_original_and_fresh(self) -> None:
        """original=100, fresh=99.6 (price fell): the retry cap must use the lower (fresh)
        price as the anchor, never the original alone — must stay <= 100.0, not 100.5."""
        self.okx.price = D("99.6")
        self.okx.band = band("102", "98", self.okx.now_ms)
        candidate = self.trader._retry_check(
            voided_client_id="FT" + "0" * 30, side="long", first_started=self.now,
            original_price=D("100"), original_limit_price=D("100.1"))
        self.assertIsNotNone(candidate)
        limit_price, _band, _fresh = candidate
        self.assertLessEqual(limit_price, D("100.0"))

    def test_short_retry_anchor_uses_max_of_original_and_fresh(self) -> None:
        """original=100, fresh=100.4 (price rose): the retry cap must use the higher (fresh)
        price as the anchor, never the original alone — must stay >= 99.9, not 99.5."""
        self.okx.price = D("100.4")
        self.okx.band = band("102", "98", self.okx.now_ms)
        candidate = self.trader._retry_check(
            voided_client_id="FT" + "0" * 30, side="short", first_started=self.now,
            original_price=D("100"), original_limit_price=D("99.8"))
        self.assertIsNotNone(candidate)
        limit_price, _band, _fresh = candidate
        self.assertGreaterEqual(limit_price, D("99.9"))


# --- full-path integration: actual submitted IOC payload uses the anchored price --------

class RetryAnchorFullPathTests(unittest.TestCase):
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

    def post_orders(self):
        return [c for c in self.okx.calls if c[0] == "POST" and c[1] == "/api/v5/trade/order"]

    def test_retry_payload_never_exceeds_fresh_cap_when_price_moved_favorably(self) -> None:
        """Price falls a little (still within the ORIGINAL cap) between the first attempt and
        the retry, and the band widens too: for a LONG, anchor=min(original, fresh) means the
        actual second IOC payload must respect the now-TIGHTER fresh cap, not just intersect
        the stale original cap with the new band."""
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
                    # Price drops a little (still inside the ORIGINAL 0.5% cap) and the band
                    # widens: the retry must honor the now-tighter FRESH cap, not the original.
                    self.okx.price = D("43400.0")
                    self.okx.band = band("45000.00", "43360.00", self.okx.now_ms)
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006",
                            "sMsg": "Order price is not within the price limit (43351.83, 43787.77)"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky
        self.analyst.answers.append(long())
        report = self.trader.step()
        orders = self.post_orders()
        self.assertEqual(len(orders), 2)
        second_px = D(orders[1][2]["px"])
        fresh_price = D("43400.0")
        fresh_cap = fresh_price * D("1.005")
        original_cap = D("43570.4") * D("1.005")
        self.assertLessEqual(second_px, fresh_cap)
        self.assertLess(fresh_cap, original_cap)      # the fresh cap really is the tighter one


# --- (2) _post envelope ambiguity: never a definitive IOC rejection on contradictions ---

class PostEnvelopeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FuturesClient(Config(mode="DEMO"), DemoCredentials("k", "s", "p"),
                                    transport=lambda r, t: {}, sleeper=lambda _s: None)

    def _ioc(self, payload):
        self.client._transport = lambda request, timeout: payload
        self.client.place_ioc_limit(client_id="FT" + "0" * 30, side="buy", pos_side="long",
                                    contracts=D("1"), limit_price=D("100"))

    def test_top_zero_with_nonzero_row_scode_is_uncertain_not_definitive(self) -> None:
        """51006 in a single row, but the envelope's own top-level code says '0' (success):
        a conflicting envelope must never be read as a definitive per-order rejection."""
        with self.assertRaises(OrderUncertain):
            self._ioc({"code": "0", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]})

    def test_scode_zero_with_nonzero_top_level_is_uncertain(self) -> None:
        """Row says the order itself succeeded (sCode '0'), but the envelope's top-level code
        is non-zero: a direct contradiction, never trusted as either success or rejection."""
        with self.assertRaises(OrderUncertain):
            self._ioc({"code": "1", "msg": "system note", "data": [{"sCode": "0", "ordId": "1"}]})

    def test_ambiguous_system_code_50004_is_never_definitive(self) -> None:
        """50004 ('Endpoint request timeout') looks exactly like a definitive per-order
        rejection (single row, clean numeric sCode, nonzero top code) but OKX documents it as
        'may or may not have been processed': must still be OrderUncertain, not definitive."""
        with self.assertRaises(OrderUncertain):
            self._ioc({"code": "1", "msg": "", "data": [{"sCode": "50004", "sMsg": "timeout"}]})

    def test_malformed_non_numeric_row_code_is_uncertain(self) -> None:
        with self.assertRaises(OrderUncertain):
            self._ioc({"code": "1", "msg": "", "data": [{"sCode": "abc", "sMsg": "x"}]})

    def test_normal_definitive_rejection_still_works(self) -> None:
        """Non-weakening sanity: the ordinary shape used throughout the existing suite (top
        code '1', single row with its own clean nonzero sCode) must still raise the definitive
        DemoApiCodeError, matching every already-passing rejection test."""
        self.client._transport = lambda request, timeout: {
            "code": "1", "msg": "", "data": [{"sCode": "51008", "sMsg": "insufficient"}]}
        with self.assertRaises(DemoApiCodeError) as ctx:
            self.client.place_ioc_limit(client_id="FT" + "0" * 30, side="buy", pos_side="long",
                                        contracts=D("1"), limit_price=D("100"))
        self.assertEqual(ctx.exception.code, "51008")
        self.assertTrue(getattr(ctx.exception, "row_confirmed", False))

    def test_success_row_with_mismatched_client_id_is_uncertain(self) -> None:
        """'Verify success ID too': a success-shaped row (sCode '0') whose own clOrdId belongs
        to a DIFFERENT order must never be accepted as confirmation of THIS IOC."""
        with self.assertRaises(OrderUncertain):
            self._ioc({"code": "0", "msg": "", "data": [{"sCode": "0", "ordId": "999",
                                                          "clOrdId": "FT" + "9" * 30}]})

    def test_no_raw_untrusted_text_in_uncertain_message(self) -> None:
        """An ambiguous/malformed code must never surface raw untrusted text in the exception."""
        try:
            self._ioc({"code": "1", "msg": "", "data": [{"sCode": "<script>evil</script>", "sMsg": "x"}]})
        except OrderUncertain as exc:
            self.assertNotIn("<script>", str(exc))
        else:
            self.fail("expected OrderUncertain")

    def test_top_code_not_exactly_one_never_confirms_row_even_with_clean_row_scode(self) -> None:
        """Lead review: `row_confirmed` must require the EXACT top-level code '1', not merely
        "!= '0'". A single, clean, non-ambiguous row sCode (51006) together with top codes
        '50004' (itself an ambiguous system code), '2' (batch partial-success - nonsensical for
        a single order, never a definitive per-order failure marker) or 'garbage' (malformed)
        must all stay OrderUncertain, never a confirmed DemoApiCodeError. A non-string clOrdId
        on the row must not crash or otherwise change this outcome."""
        for top_code in ("50004", "2", "garbage"):
            with self.subTest(top_code=top_code):
                with self.assertRaises(OrderUncertain):
                    self._ioc({"code": top_code, "msg": "", "data": [
                        {"sCode": "51006", "sMsg": "x", "clOrdId": 12345}]})


# --- (3) is_flat / get_swap_order must fail closed on missing fields, never default to zero ---

class FailClosedMissingFieldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FuturesClient(Config(mode="DEMO"), DemoCredentials("k", "s", "p"),
                                    transport=lambda r, t: {}, sleeper=lambda _s: None)

    def test_is_flat_missing_pos_field_fails_closed(self) -> None:
        self.client._transport = lambda request, timeout: {
            "code": "0", "data": [{"instId": "BTC-USDT-SWAP", "posSide": "long", "mgnMode": "isolated"}]}
        with self.assertRaises(TraderError):
            self.client.is_flat()

    def test_is_flat_empty_pos_field_fails_closed(self) -> None:
        self.client._transport = lambda request, timeout: {
            "code": "0", "data": [{"instId": "BTC-USDT-SWAP", "pos": ""}]}
        with self.assertRaises(TraderError):
            self.client.is_flat()

    def test_get_swap_order_missing_accfillsz_fails_closed(self) -> None:
        self.client._transport = lambda request, timeout: {
            "code": "0", "data": [{"instId": "BTC-USDT-SWAP", "clOrdId": "FT" + "0" * 30, "side": "buy",
                                   "posSide": "long", "state": "canceled", "avgPx": ""}]}
        with self.assertRaises(TraderError):
            self.client.get_swap_order("FT" + "0" * 30)


# --- (4)/(4b) final pre-POST guard and the retry-linking in reserve_opening -------------

class FinalGuardAndRetryLinkTests(unittest.TestCase):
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
        self.trader = FuturesTrader(
            client=self.client, store=self.store, settings=FuturesSettings(), analyst=self.analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            notifier=lambda _m: None, clock=lambda: self.now, sleeper=lambda _s: None)

    def post_orders(self):
        return [c for c in self.okx.calls if c[0] == "POST" and c[1] == "/api/v5/trade/order"]

    def test_band_becomes_stale_during_blocking_reserve_opening_voids_no_send(self) -> None:
        """Simulate `reserve_opening` blocking on the SQLite writer lock long enough that the
        band is now stale by the time of the actual send: must VOID and send nothing."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        original_reserve = self.store.reserve_opening

        def slow_reserve(**kwargs):
            position = original_reserve(**kwargs)
            self.now += timedelta(seconds=6)       # the band is now >5s old
            return position

        self.store.reserve_opening = slow_reserve
        self.analyst.answers.append(long())
        report = self.trader.step()
        self.assertEqual(self.post_orders(), [])
        with self.store._db() as db:
            row = db.execute("SELECT state, exit_reason FROM positions ORDER BY id DESC LIMIT 1").fetchone()
        self.assertEqual(row["state"], "VOID")
        self.assertEqual(row["exit_reason"], "BAND_STALE_BEFORE_SEND")

    def test_reserve_opening_rejects_retry_without_matching_voided_51006(self) -> None:
        decision_id = self.store.add_decision(now=self.now, trigger="TEST", action=OPEN_LONG,
                                              confidence=100, price=D("100"), detail={})
        with self.assertRaises(TraderError):
            self.store.reserve_opening(side="long", client_id="FT" + "1" * 30, contracts=D("1"),
                                       lever=1, now=self.now, decision_id=decision_id,
                                       retry_of="FT" + "nonexistent".ljust(30, "0"))

    def test_reserve_opening_blocks_a_second_retry_of_the_same_void(self) -> None:
        decision_id = self.store.add_decision(now=self.now, trigger="TEST", action=OPEN_LONG,
                                              confidence=100, price=D("100"), detail={})
        voided_id = "FT" + "2" * 30
        first = self.store.reserve_opening(side="long", client_id=voided_id, contracts=D("1"),
                                           lever=1, now=self.now, decision_id=decision_id)
        self.store.update(first.id, state="VOID", exit_reason="REJECTED 51006")
        retry_id = "FT" + "3" * 30
        position = self.store.reserve_opening(side="long", client_id=retry_id, contracts=D("1"),
                                              lever=1, now=self.now, decision_id=decision_id,
                                              retry_of=voided_id)
        self.assertEqual(position.state, "OPENING")
        self.store.update(position.id, state="VOID", exit_reason="REJECTED 51006")
        with self.assertRaises(TraderError):
            self.store.reserve_opening(side="long", client_id="FT" + "4" * 30, contracts=D("1"),
                                       lever=1, now=self.now, decision_id=decision_id,
                                       retry_of=voided_id)

    def test_retry_journals_numeric_original_fresh_price_ts_ms_and_band(self) -> None:
        """(5) the RETRY event must carry the numeric original/fresh price, the band's ts_ms
        and its bounds — not just an opaque message."""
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
                    self.okx.price = D("43400.0")
                    self.okx.band = band("45000.00", "43360.00", self.okx.now_ms)
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky
        self.analyst.answers.append(long())
        self.trader.step()
        with self.store._db() as db:
            rows = db.execute("SELECT detail FROM events WHERE kind='RETRY'").fetchall()
        self.assertEqual(len(rows), 1)
        detail = rows[0]["detail"]
        self.assertIn("original=43570.4", detail)
        self.assertIn("fresh=43400.0", detail)
        self.assertIn(f"ts_ms={self.okx.now_ms}", detail)
        self.assertIn("43360.00", detail)
        self.assertIn("45000.00", detail)


    def test_reserve_opening_rejects_retry_of_a_retry_chain(self) -> None:
        """Lead review (4): the SELECT backing `retry_of` must only match an ORIGINAL VOID row
        (`retry_of IS NULL`), never a row that is itself already a retry — otherwise a rejected
        retry could be retried again, forming an unbounded chain instead of exactly one retry
        ever per original attempt."""
        decision_id = self.store.add_decision(now=self.now, trigger="TEST", action=OPEN_LONG,
                                              confidence=100, price=D("100"), detail={})
        original_id = "FT" + "5" * 30
        original = self.store.reserve_opening(side="long", client_id=original_id, contracts=D("1"),
                                              lever=1, now=self.now, decision_id=decision_id)
        self.store.update(original.id, state="VOID", exit_reason="REJECTED 51006")
        retry_id = "FT" + "6" * 30
        retry = self.store.reserve_opening(side="long", client_id=retry_id, contracts=D("1"),
                                           lever=1, now=self.now, decision_id=decision_id,
                                           retry_of=original_id)
        self.store.update(retry.id, state="VOID", exit_reason="REJECTED 51006")
        chain_id = "FT" + "7" * 30
        with self.assertRaises(TraderError):
            self.store.reserve_opening(side="long", client_id=chain_id, contracts=D("1"),
                                       lever=1, now=self.now, decision_id=decision_id,
                                       retry_of=retry_id)     # retry_id is itself already a retry

    def test_reserve_opening_rejects_retry_with_mismatched_side(self) -> None:
        """Lead review (4): the SELECT must also require the retry's own `side` to match the
        original voided row's side — never link a 'long' retry to a 'short' original VOID (or
        vice versa), which would silently misattribute the retry chain."""
        decision_id = self.store.add_decision(now=self.now, trigger="TEST", action=OPEN_LONG,
                                              confidence=100, price=D("100"), detail={})
        original_id = "FT" + "8" * 30
        original = self.store.reserve_opening(side="long", client_id=original_id, contracts=D("1"),
                                              lever=1, now=self.now, decision_id=decision_id)
        self.store.update(original.id, state="VOID", exit_reason="REJECTED 51006")
        retry_id = "FT" + "9" * 30
        with self.assertRaises(TraderError):
            self.store.reserve_opening(side="short", client_id=retry_id, contracts=D("1"),
                                       lever=1, now=self.now, decision_id=decision_id,
                                       retry_of=original_id)       # side mismatch: long vs short

    def test_negative_clock_jump_during_retry_voids_no_resend(self) -> None:
        """A clock that steps BACKWARD between the first send and the retry's final guard
        (e.g. NTP correction) must also VOID the retry attempt and send nothing — a negative
        elapsed must not slip through an upper-bound-only '> 5s' check."""
        self.okx.band = band("43787.77", "43351.83", self.okx.now_ms)
        orig_call = self.okx
        state = {"n": 0}

        def flaky_then_jump_back(request, timeout):
            import json as _json
            from urllib.parse import urlsplit
            parts = urlsplit(request.full_url)
            if request.get_method() == "POST" and parts.path == "/api/v5/trade/order":
                body = _json.loads(request.data)
                if body.get("ordType") == "ioc" and state["n"] == 0:
                    state["n"] += 1
                    self.okx.calls.append(("POST", "/api/v5/trade/order", body))
                    self.now -= timedelta(seconds=10)      # clock jumps backward
                    self.okx.now_ms = int(self.now.timestamp() * 1000)
                    return {"code": "1", "msg": "", "data": [{"sCode": "51006", "sMsg": "band"}]}
            return orig_call(request, timeout)

        self.client._transport = flaky_then_jump_back
        self.analyst.answers.append(long())
        report = self.trader.step()
        self.assertEqual(len(self.post_orders()), 1)      # no resend after the backward jump
        with self.store._db() as db:
            rows = db.execute("SELECT state, exit_reason FROM positions ORDER BY id").fetchall()
        # Either the retry precondition itself refused (band ts_ms now looks "future" relative
        # to the jumped-back clock) or, if it got as far as reserving, the final guard voided it
        # with RETRY_WINDOW_EXPIRED — either way, no second order and no silent OPEN.
        self.assertIsNone(self.store.active_position())


# --- Lead review round 2: independent GET must gate _retry_check's absence evidence -----

class RetryCheckIndependentVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.okx = FakeSwap()
        self.okx.price = D("100")
        self.now = NOW
        self.client = FuturesClient(Config(mode="DEMO"), DemoCredentials("k", "s", "p"),
                                    transport=self.okx, sleeper=lambda _s: None, clock=lambda: self.now)
        self.store = FuturesStore(self.root / "futures.sqlite3")
        self.analyst = FakeAnalyst()
        self.trader = FuturesTrader(
            client=self.client, store=self.store, settings=FuturesSettings(), analyst=self.analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            notifier=lambda _m: None, clock=lambda: self.now, sleeper=lambda _s: None)
        self.okx.now_ms = int(self.now.timestamp() * 1000)
        self.okx.band = band("102", "98", self.okx.now_ms)

    def test_filled_state_with_zero_reported_fill_is_never_treated_as_safe_absence(self) -> None:
        """A 'filled' state with accFillSz=0 is a self-contradicting row (a filled order fills
        something): must never count as confirmed-absence evidence that enables a retry."""
        from bot.futures_trader import SwapOrder
        self.client.get_swap_order = lambda cid: SwapOrder("O1", cid, "buy", "long", "filled", D("0"), D("0"))
        candidate = self.trader._retry_check(
            voided_client_id="FT" + "0" * 30, side="long", first_started=self.now,
            original_price=D("100"), original_limit_price=D("100.1"))
        self.assertIsNone(candidate)

    def test_canceled_but_wrong_side_is_never_treated_as_safe_absence(self) -> None:
        """A canceled, zero-filled order found by clOrdId but reporting the WRONG side/posSide
        must never confirm absence of OUR voided order — never trust a lookup by id alone."""
        from bot.futures_trader import SwapOrder
        self.client.get_swap_order = lambda cid: SwapOrder("O1", cid, "sell", "short", "canceled",
                                                            D("0"), D("0"))
        candidate = self.trader._retry_check(
            voided_client_id="FT" + "0" * 30, side="long", first_started=self.now,
            original_price=D("100"), original_limit_price=D("100.1"))
        self.assertIsNone(candidate)

    def test_canceled_matching_side_and_zero_fill_still_allows_retry(self) -> None:
        """Non-weakening sanity: the genuine, matching, zero-filled canceled case must still
        allow the retry (this is exactly the shape a real 51006 void produces)."""
        from bot.futures_trader import SwapOrder
        self.client.get_swap_order = lambda cid: SwapOrder("O1", cid, "buy", "long", "canceled",
                                                            D("0"), D("0"))
        candidate = self.trader._retry_check(
            voided_client_id="FT" + "0" * 30, side="long", first_started=self.now,
            original_price=D("100"), original_limit_price=D("100.1"))
        self.assertIsNotNone(candidate)


if __name__ == "__main__":
    unittest.main()
