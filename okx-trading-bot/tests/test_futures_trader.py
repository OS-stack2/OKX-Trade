"""Futures experiment: execution, protection, settlement and the rules the model cannot override."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from bot.demo_client import DemoCredentials, DemoError
from bot.futures_trader import (CLOSE, HOLD, OPEN_LONG, OPEN_SHORT, RESUME_PHRASE, FuturesClient,
                                FuturesDecision, FuturesSettings, FuturesStore, FuturesTrader,
                                SwapInstrument, TraderError, apply_hard_rules, parse_decision, resume)
from bot.news_radar import Classification, NewsError, NewsItem, NewsStore
from bot.news_trader import NewsFeed
from config import Config


NOW = datetime(2026, 11, 6, 10, 2, tzinfo=timezone.utc)
CT = D("0.01")


class FakeSwap:
    """In-memory OKX Demo swap: market orders fill at `price`, OCO triggers on demand."""

    def __init__(self) -> None:
        self.price = D("100000")
        self.usdt = D("5000")
        self.positions: dict[str, dict] = {}
        self.orders: dict[str, dict] = {}
        self.algos: dict[str, dict] = {}
        self.history: list[dict] = []
        self.calls: list[tuple[str, str, object]] = []
        self.fail_algo = False
        self.now_ms = int(NOW.timestamp() * 1000)
        self.band: tuple[D, D, int, bool] | None = None   # (buyLmt, sellLmt, ts_ms, enabled); None = auto-wide
        self.band_rows: list[dict] | None = None           # raw override for malformed-data tests
        self.pending_rows: list[dict] | None = None        # orders-pending override; None = auto []
        self.position_rows: list[dict] | None = None       # raw positions override (net/cross tests)

    def ok(self, rows):
        return {"code": "0", "msg": "", "data": rows}

    def __call__(self, request, timeout):
        parts = urlsplit(request.full_url)
        assert request.headers["X-simulated-trading"] == "1"
        body = json.loads(request.data) if request.data else None
        q = {k: v[0] for k, v in parse_qs(parts.query).items()}
        method, path = request.get_method(), parts.path
        self.calls.append((method, path, body))
        if method == "GET" and path == "/api/v5/account/balance":
            return self.ok([{"details": [{"ccy": "USDT", "cashBal": str(self.usdt), "availBal": str(self.usdt)}]}])
        if method == "POST" and path == "/api/v5/account/set-leverage":
            return self.ok([{"lever": body["lever"], "posSide": body["posSide"]}])
        if method == "POST" and path == "/api/v5/trade/order":
            if body.get("ordType") == "ioc":
                px = D(body["px"])
                fill_price = getattr(self, "ioc_fill_price", None) or self.price
                ok = (fill_price <= px) if body["side"] == "buy" else (fill_price >= px)
                if not ok:
                    cid = body["clOrdId"]
                    self.orders[cid] = {"instId": "BTC-USDT-SWAP", "ordId": "O" + cid[-4:], "clOrdId": cid,
                                        "side": body["side"], "posSide": body["posSide"], "state": "canceled",
                                        "accFillSz": "0", "avgPx": "0"}
                    return self.ok([{"ordId": "O" + cid[-4:], "clOrdId": cid, "sCode": "0"}])
                self._fill(body["clOrdId"], body["side"], body["posSide"], D(body["sz"]), fill_price)
            else:
                self._fill(body["clOrdId"], body["side"], body["posSide"], D(body["sz"]), self.price)
            return self.ok([{"ordId": "O" + body["clOrdId"][-4:], "clOrdId": body["clOrdId"], "sCode": "0"}])
        if method == "GET" and path == "/api/v5/trade/order":
            if q["clOrdId"] not in self.orders:
                return {"code": "51603", "msg": "", "data": []}
            return self.ok([self.orders[q["clOrdId"]]])
        if method == "POST" and path == "/api/v5/trade/order-algo":
            if self.fail_algo:
                return {"code": "1", "msg": "", "data": [{"sCode": "51000", "sMsg": "x"}]}
            algo_id = f"A{len(self.algos) + 1}"
            algo = {"algoId": algo_id, "instId": "BTC-USDT-SWAP", "state": "live",
                    "posSide": body["posSide"], "sz": body["sz"], "ordType": body["ordType"]}
            if body["ordType"] == "conditional":
                algo["sl"] = D(body["slTriggerPx"])    # stop-loss-only: no take-profit leg
            else:
                algo["tp"] = D(body["tpTriggerPx"])
                algo["sl"] = D(body["slTriggerPx"])
            self.algos[algo_id] = algo
            return self.ok([{"algoId": algo_id, "sCode": "0"}])
        if method == "GET" and path == "/api/v5/trade/order-algo":
            algo = self.algos[q["algoId"]]
            return self.ok([{k: v for k, v in algo.items() if k not in ("tp", "sl")}])
        if method == "POST" and path == "/api/v5/trade/cancel-algos":
            algo = self.algos[body[0]["algoId"]]
            if algo["state"] == "live":
                algo["state"] = "canceled"
            return self.ok([{"algoId": algo["algoId"], "sCode": "0"}])
        if method == "GET" and path == "/api/v5/account/positions":
            if self.position_rows is not None:
                return self.ok(self.position_rows)
            return self.ok([{"instId": "BTC-USDT-SWAP", "posSide": side, "mgnMode": "isolated",
                             "pos": str(p["pos"]), "avgPx": str(p["avg"]), "upl": str(self.upl(side)),
                             "liqPx": "1"} for side, p in self.positions.items()])
        if method == "GET" and path == "/api/v5/trade/orders-pending":
            return self.ok(self.pending_rows if self.pending_rows is not None else [])
        if method == "GET" and path == "/api/v5/market/ticker":
            return self.ok([{"instId": "BTC-USDT-SWAP", "last": str(self.price)}])
        if method == "GET" and path == "/api/v5/public/price-limit":
            if self.band_rows is not None:
                return self.ok(self.band_rows)
            buy, sell, ts, enabled = self.band or (self.price * D("1.05"), self.price * D("0.95"),
                                                    self.now_ms, True)
            return self.ok([{"instId": "BTC-USDT-SWAP", "instType": "SWAP", "buyLmt": str(buy),
                             "sellLmt": str(sell), "ts": str(ts), "enabled": enabled}])
        if method == "GET" and path == "/api/v5/account/positions-history":
            return self.ok(self.history)
        raise AssertionError(f"unexpected {method} {path}")

    def upl(self, side: str) -> D:
        p = self.positions[side]
        sign = 1 if side == "long" else -1
        return (self.price - p["avg"]) * p["pos"] * CT * sign

    def _fill(self, client_id, side, pos_side, size, price) -> None:
        opening = (side == "buy") == (pos_side == "long")
        self.orders[client_id] = {"instId": "BTC-USDT-SWAP", "ordId": "O" + client_id[-4:], "clOrdId": client_id,
                                  "side": side, "posSide": pos_side, "state": "filled",
                                  "accFillSz": str(size), "avgPx": str(price)}
        if opening:
            self.positions[pos_side] = {"pos": size, "avg": price, "open_ms": self.now_ms}
            return
        p = self.positions.pop(pos_side)
        sign = 1 if pos_side == "long" else -1
        pnl = (price - p["avg"]) * size * CT * sign - price * size * CT * D("0.001")
        self.history.append({"instId": "BTC-USDT-SWAP", "posSide": pos_side, "mgnMode": "isolated", "type": "2",
                             "realizedPnl": str(pnl), "closeAvgPx": str(price), "closeTotalPos": str(size),
                             "cTime": str(p["open_ms"]), "uTime": str(self.now_ms)})

    def trigger(self, algo_id: str, leg: str) -> None:
        algo = self.algos[algo_id]
        algo["state"], algo["actualSide"] = "effective", leg
        side = "sell" if algo["posSide"] == "long" else "buy"
        self._fill("FTx" + algo_id, side, algo["posSide"], D(algo["sz"]), algo[leg])


class FakeAnalyst:
    def __init__(self) -> None:
        self.answers: list[FuturesDecision] = []
        self.situations: list[str] = []

    def decide(self, *, settings, situation):
        self.situations.append(situation)
        if not self.answers:
            raise NewsError("нет ответа")
        return self.answers.pop(0)


def long(conf=80, lever=3, margin="50", stop="2", take="4"):
    return FuturesDecision(OPEN_LONG, conf, lever, D(margin), D(stop), D(take), ("тренд вверх",))


class FuturesTraderTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.okx = FakeSwap()
        self.now = NOW
        self.client = FuturesClient(Config(mode="DEMO"), DemoCredentials("k", "s", "p"),
                                    transport=self.okx, sleeper=lambda _s: None, clock=lambda: self.now)
        self.store = FuturesStore(self.root / "futures.sqlite3")
        self.analyst = FakeAnalyst()
        self.messages: list[str] = []
        self.news = NewsStore(self.root / "news.sqlite3")
        self.news.add([], NOW, primed=True)
        self.trader = FuturesTrader(
            client=self.client, store=self.store, settings=FuturesSettings(), analyst=self.analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            feed=NewsFeed(self.news.path, self.store, directions=("bullish", "bearish")),
            notifier=self.messages.append, clock=lambda: self.now, sleeper=lambda _s: None)

    def tick(self, minutes: float = 0):
        self.now += timedelta(minutes=minutes)
        self.okx.now_ms = int(self.now.timestamp() * 1000)
        return self.trader.step()

    def open_long(self, **kwargs):
        self.analyst.answers.append(long(**kwargs))
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        return self.store.active_position()

    def test_hourly_long_opens_with_leverage_and_exchange_oco(self) -> None:
        position = self.open_long()
        self.assertEqual((position.state, position.side, position.lever), ("OPEN", "long", 3))
        # 50% of 1000 as margin x3 = 1500 notional; the 2% stop + fees costs ~33 USDT < 250 cap.
        self.assertEqual(position.contracts, D("1.5"))
        self.assertEqual((position.stop_price, position.take_price), (D("98000.0"), D("104000.0")))
        self.assertIn(("POST", "/api/v5/account/set-leverage",
                       {"instId": "BTC-USDT-SWAP", "lever": "3", "mgnMode": "isolated", "posSide": "long"}),
                      self.okx.calls)
        self.assertIn("Открыт LONG", self.messages[-1])
        self.assertIn("тренд вверх", self.messages[-1])

    def test_ai_entry_uses_oco_with_both_legs_not_stop_only(self) -> None:
        """The AI path must keep the OCO with a take-profit leg; the regime stop-only
        conditional algo must never leak into the default (ai) strategy."""
        self.open_long()
        posts = [body for m, p, body in self.okx.calls if m == "POST" and p == "/api/v5/trade/order-algo"]
        self.assertEqual(len(posts), 1)
        body = posts[0]
        self.assertEqual(body["ordType"], "oco")
        self.assertIn("tpTriggerPx", body)
        self.assertIn("tpOrdPx", body)
        self.assertIn("slTriggerPx", body)
        self.assertIn("slOrdPx", body)
        position = self.store.active_position()
        self.assertIsNotNone(position.take_price)

    def test_loss_at_stop_is_capped_at_five_percent_of_the_book(self) -> None:
        position = self.open_long(margin="100", stop="10", take="20")
        loss = position.contracts * CT * D("100000") * (D("0.10") + D("0.001"))
        self.assertLessEqual(loss, D("50.01"))
        self.assertGreater(loss, D("45"))

    def test_ioc_entry_uses_slippage_cap_and_cancels_on_spike(self) -> None:
        self.open_long()
        order_calls = [body for m, p, body in self.okx.calls if m == "POST" and p == "/api/v5/trade/order"]
        self.assertEqual(order_calls[-1]["ordType"], "ioc")
        self.assertEqual(D(order_calls[-1]["px"]), D("100500.0"))

    def test_ioc_entry_cancels_cleanly_when_slippage_exceeded(self) -> None:
        self.okx.ioc_fill_price = D("101000")   # +1% spike > 0.5% IOC cap
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertIsNone(self.store.active_position())
        self.assertIsNone(self.store.get_meta("halted"))
        self.assertEqual(self.okx.positions, {})
        self.assertIn("лимит проскальзывания", self.messages[-1])

    def test_take_profit_on_exchange_is_settled_from_history(self) -> None:
        position = self.open_long()
        self.okx.trigger(position.algo_id, "tp")
        report = self.tick(1)
        self.assertEqual(report.status, "CLOSED", report.lines)
        closed = self.store.closed_positions()[0]
        self.assertEqual(closed.exit_reason, "TAKE_PROFIT")
        self.assertEqual(closed.pnl_usdt.quantize(D("0.01")), D("58.44"))   # 1.5 × 0.01 × 4000 − fees
        self.assertIn("PnL +58.44", self.messages[-1])

    def test_close_decision_cancels_oco_and_closes_at_market(self) -> None:
        position = self.open_long()
        self.okx.price = D("101000")
        self.analyst.answers.append(FuturesDecision(CLOSE, 70, reasons_ru=("импульс выдохся",)))
        report = self.tick(60)
        self.assertEqual(report.status, "CLOSED", report.lines)
        self.assertEqual(self.okx.algos[position.algo_id]["state"], "canceled")
        self.assertEqual(self.store.closed_positions()[0].exit_reason, "SIGNAL")
        self.assertEqual(self.okx.positions, {})

    def test_short_side_and_stop_loss(self) -> None:
        self.analyst.answers.append(FuturesDecision(OPEN_SHORT, 75, 2, D("40"), D("1.5"), D("3")))
        self.assertEqual(self.tick().status, "OPENED")
        position = self.store.active_position()
        self.assertEqual((position.side, position.stop_price, position.take_price),
                         ("short", D("101500.0"), D("97000.0")))
        self.okx.trigger(position.algo_id, "sl")
        self.tick(1)
        closed = self.store.closed_positions()[0]
        self.assertEqual(closed.exit_reason, "STOP_LOSS")
        self.assertLess(closed.pnl_usdt, 0)

    def test_book_stop_closes_and_halts_for_good(self) -> None:
        self.open_long(margin="100")
        self.okx.price = D("66000")          # upl ≈ −510 on 1.5 contracts — below the 500 floor
        report = self.tick(0.5)
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertIn("BOOK_STOP", self.store.get_meta("halted"))
        self.assertEqual(self.store.closed_positions()[0].exit_reason, "BOOK_STOP")
        self.assertIn("СТОП КНИГИ", self.messages[-1])
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))
        self.analyst.answers.append(long())
        self.assertIsNone(self.tick(60))

    def test_failed_protection_closes_and_halts(self) -> None:
        """The original emergency-close-success path: OCO placement fails, the emergency market
        close is confirmed filled, and the exchange is flat. Resume must stay blocked until the
        halted, read-only reconciliation actually books the close — never on a stale CLOSING row."""
        self.okx.fail_algo = True
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.okx.positions, {})
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))   # still CLOSING: not yet reconciled
        report2 = self.tick(1)       # halted tick: read-only reconciliation confirms the emergency close
        self.assertEqual(report2.status, "CLOSED", report2.lines)
        self.assertTrue(resume(self.store, RESUME_PHRASE, self.now))

    def test_protect_failure_with_unconfirmed_emergency_close_stays_exposed_and_halts(self) -> None:
        """fail_algo=True (OCO rejected) plus place_market raising DemoError during the emergency
        close must never claim the position is closed: it may still be open on the exchange and
        unprotected, so the halt message and notification must say so explicitly, not 'closed'."""
        self.okx.fail_algo = True
        self.client.place_market = lambda **kw: (_ for _ in ()).throw(DemoError("network timeout"))
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertNotIn("закрыта по рынку", report.lines[-1])
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("НЕ подтверждено", halted)
        self.assertTrue(any("без защиты" in m for m in self.messages))
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "CLOSING")
        self.assertEqual(self.okx.positions.get("long", {}).get("pos"), position.contracts)  # still exposed
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    def test_manual_close_after_oco_cancellation_failure_halts_not_error(self) -> None:
        """close_now(): once the protective OCO is cancelled, a failure to send/confirm the market
        close must HALT with an explicit critical alert — a plain ERROR would let the owner believe
        the bot is still safely protected when it is, in fact, exposed with no SL/TP."""
        position = self.open_long()
        self.client.place_market = lambda **kw: (_ for _ in ()).throw(DemoError("5xx"))
        report = self.trader.close_now()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.okx.algos[position.algo_id]["state"], "canceled")   # OCO is gone
        self.assertTrue(any("ОСТАНОВКА" in m for m in self.messages))
        self.assertTrue(any("без защиты" in m for m in self.messages))
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))
        stuck = self.store.active_position()
        self.assertIsNotNone(stuck)
        self.assertEqual(stuck.state, "CLOSING")

    def test_resume_blocked_while_any_active_position_remains(self) -> None:
        """resume() must refuse whenever the journal still holds any active row (OPENING, OPEN,
        CLOSING or SETTLING), not just when the halt reason names a specific forced exit."""
        position = self.open_long()
        self.store.update(position.id, state="CLOSING", close_client_id="FT" + "z" * 30)
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))
        self.assertIsNotNone(self.store.get_meta("halted"))

    def test_halted_closing_reconciles_readonly_when_confirmed_flat_and_matched(self) -> None:
        """A halted CLOSING position whose original close order the exchange confirms filled in
        full, with the account flat and one unique matching history row, may be booked CLOSED
        while halted — read-only, through the existing settlement path — so the owner sees the
        true outcome instead of a stale CLOSING. The halt itself must never be cleared."""
        position = self.open_long()
        close_id = "FT" + "c" * 30
        self.store.update(position.id, state="CLOSING", close_client_id=close_id, exit_reason="MANUAL")
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        self.okx.orders[close_id] = {"instId": "BTC-USDT-SWAP", "ordId": "OREAD", "clOrdId": close_id,
                                     "side": "sell", "posSide": "long", "state": "filled",
                                     "accFillSz": str(position.contracts), "avgPx": "101000"}
        self.okx.positions.pop("long", None)
        self.okx.history.append(self.history_row(position, closeAvgPx="101000"))
        calls_before = len(self.okx.calls)
        report = self.tick(1)
        self.assertEqual(report.status, "CLOSED", report.lines)
        self.assertEqual(self.store.closed_positions()[0].exit_reason, "MANUAL")
        self.assertIn("MANUAL_REVIEW", self.store.get_meta("halted"))    # still halted, unchanged
        new_calls = [c for c in self.okx.calls[calls_before:] if c[0] == "POST"]
        self.assertEqual(new_calls, [])          # read-only: no order/algo was placed or cancelled

    def test_halted_closing_with_partial_fill_does_not_falsely_close(self) -> None:
        """A partially filled close order must never be booked as the final close — stay CLOSING
        and halted rather than guess."""
        position = self.open_long()
        close_id = "FT" + "p" * 30
        self.store.update(position.id, state="CLOSING", close_client_id=close_id, exit_reason="MANUAL")
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        self.okx.orders[close_id] = {"instId": "BTC-USDT-SWAP", "ordId": "OPART", "clOrdId": close_id,
                                     "side": "sell", "posSide": "long", "state": "filled",
                                     "accFillSz": str(position.contracts - D("0.01")), "avgPx": "101000"}
        report = self.tick(1)
        self.assertIsNone(report)
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "CLOSING")
        self.assertIsNotNone(self.store.get_meta("halted"))

    def test_halted_closing_with_order_still_pending_waits_without_guessing(self) -> None:
        """A close order with no terminal state yet (still live) must not be assumed closed, even
        after several halted ticks — this is the 'timeout' case: it stays uncertain, not CLOSED."""
        position = self.open_long()
        close_id = "FT" + "t" * 30
        self.store.update(position.id, state="CLOSING", close_client_id=close_id, exit_reason="MANUAL")
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        self.okx.orders[close_id] = {"instId": "BTC-USDT-SWAP", "ordId": "OPEND", "clOrdId": close_id,
                                     "side": "sell", "posSide": "long", "state": "live",
                                     "accFillSz": "0", "avgPx": "0"}
        for _ in range(3):
            self.assertIsNone(self.tick(1))
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "CLOSING")
        self.assertIsNotNone(self.store.get_meta("halted"))
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    def test_restart_with_halted_closing_still_blocks_resume_until_reconciled(self) -> None:
        """A halted CLOSING position must survive a process restart: a fresh trader/store on the
        same DB must not auto-resume or place any order, but its read-only reconciliation still
        works once the exchange confirms the close, and resume stays blocked until then."""
        position = self.open_long()
        close_id = "FT" + "r" * 30
        self.store.update(position.id, state="CLOSING", close_client_id=close_id, exit_reason="MANUAL")
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        self.okx.orders[close_id] = {"instId": "BTC-USDT-SWAP", "ordId": "ORRES", "clOrdId": close_id,
                                     "side": "sell", "posSide": "long", "state": "filled",
                                     "accFillSz": str(position.contracts), "avgPx": "101000"}
        self.okx.positions.pop("long", None)
        self.okx.history.append(self.history_row(position, closeAvgPx="101000"))
        restarted_store = FuturesStore(self.store.path)
        self.assertFalse(resume(restarted_store, RESUME_PHRASE, self.now))
        restarted_messages: list[str] = []
        restarted_trader = FuturesTrader(
            client=self.client, store=restarted_store, settings=FuturesSettings(), analyst=FakeAnalyst(),
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            notifier=restarted_messages.append, clock=lambda: self.now, sleeper=lambda _s: None)
        calls_before = len(self.okx.calls)
        report = restarted_trader.step()
        self.assertEqual(report.status, "CLOSED", report.lines)
        self.assertTrue(restarted_store.get_meta("halted"))     # still halted — never auto-cleared
        new_calls = [c for c in self.okx.calls[calls_before:] if c[0] == "POST"]
        self.assertEqual(new_calls, [])
        self.assertTrue(resume(restarted_store, RESUME_PHRASE, self.now))

    def test_hourly_review_once_per_hour_after_minute_two(self) -> None:
        self.now = NOW.replace(minute=1)
        self.assertIsNone(self.trader.step())
        self.assertEqual(self.analyst.situations, [])
        self.analyst.answers.append(FuturesDecision(HOLD, 40))
        self.assertEqual(self.tick(1).status, "HOLD")
        self.assertIsNone(self.tick(30))
        self.assertEqual(len(self.analyst.situations), 1)
        self.assertEqual(self.messages, [])           # a quiet hourly HOLD is not sent to Telegram

    def test_bearish_news_reaches_the_trader(self) -> None:
        self.analyst.answers.append(FuturesDecision(HOLD, 40))
        self.tick()                                   # hourly review; also primes the news cursor
        item = NewsItem("tg:watcherguru", "tg:watcherguru/1", "https://t.me/x", self.now, "Биржа взломана")
        self.news.add([item], self.now, primed=True)
        self.news.save_classification(item.key, Classification(True, "bearish", 3, True, False, "Взлом биржи"))
        self.analyst.answers.append(FuturesDecision(OPEN_SHORT, 70, 2, D("30"), D("2"), D("5")))
        self.assertEqual(self.tick(0.1).status, "OPENED")
        self.assertIn("classified bearish", self.analyst.situations[-1])
        self.assertIn("новость", self.messages[-1])

    def test_model_failure_is_a_skipped_tick_not_a_halt(self) -> None:
        report = self.tick()
        self.assertEqual(report.status, "ERROR")
        self.assertIsNone(self.store.get_meta("halted"))

    def test_situation_shows_the_open_position_and_history(self) -> None:
        self.open_long()
        self.analyst.answers.append(FuturesDecision(HOLD, 60))
        self.tick(60)
        situation = self.analyst.situations[-1]
        self.assertIn("Open position: LONG 1.5 contracts", situation)
        self.assertIn("OPEN_LONG (80%)", situation)


    def test_demo_price_comes_from_the_simulated_market(self) -> None:
        self.okx.price = D("79623.7")
        self.assertEqual(self.client.get_demo_price(), D("79623.7"))
        self.assertEqual(self.okx.calls[-1][1], "/api/v5/market/ticker")

    # --- settlement: the fixes for issue #96 ---------------------------------------

    def force_settling(self, position, *, flat: bool = True):
        """Drive the journal to SETTLING the way `_close` does, after the exchange side closed."""
        if flat:
            self.okx.positions.pop(position.side, None)
        self.store.update(position.id, state="SETTLING", closed_at=self.now.isoformat())
        return self.store.active_position()

    def history_row(self, position, **overrides):
        row = {"instId": "BTC-USDT-SWAP", "posSide": position.side, "mgnMode": "isolated", "type": "2",
               "realizedPnl": "11.0", "closeAvgPx": "53167.34", "closeTotalPos": str(position.contracts),
               "cTime": str(self.okx.now_ms), "uTime": str(self.okx.now_ms)}
        row.update(overrides)
        return row

    def test_full_adl_type6_is_settled_and_halts(self) -> None:
        """Issue #96: type 6 (full ADL) used to be ignored by the history filter; a forced exit
        must also halt the trader (sticky; no new orders, no auto-resume) and notify the owner."""
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, type="6", realizedPnl="11.814708069",
                                                  closeAvgPx="53167.34"))
        report = self.tick(1)
        self.assertEqual(report.status, "HALTED", report.lines)
        closed = self.store.closed_positions()[0]
        self.assertEqual(closed.exit_reason, "ADL")
        self.assertEqual(closed.pnl_usdt, D("11.81470807"))
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("ADL", halted)
        self.assertTrue(any("ОСТАНОВКА" in m for m in self.messages))

    def test_full_liquidation_type3_is_settled_and_halts(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, type="3", realizedPnl="-120.5"))
        report = self.tick(1)
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.store.closed_positions()[0].exit_reason, "LIQUIDATION")
        self.assertIn("LIQUIDATION", self.store.get_meta("halted"))

    def test_partial_types_1_4_5_are_never_booked_as_the_close(self) -> None:
        """Partial close / partial liquidation / partial ADL must not settle the full position."""
        for bad_type in ("1", "4", "5"):
            with self.subTest(type=bad_type):
                self.store.set_meta("last_hour", None)    # allow another hourly trigger in this subTest
                position = self.open_long()
                self.force_settling(position)
                self.okx.history.append(self.history_row(position, type=bad_type))
                self.assertIsNone(self.tick(1))
                active = self.store.active_position()
                self.assertEqual(active.state, "SETTLING")
                self.okx.history.clear()
                self.store.update(active.id, state="VOID")   # clean up before the next subTest

    def test_unknown_type_is_not_booked(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, type="99"))
        self.assertIsNone(self.tick(1))
        self.assertEqual(self.store.active_position().state, "SETTLING")

    def test_wrong_instrument_side_or_mode_is_ignored(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, instId="ETH-USDT-SWAP"))
        self.okx.history.append(self.history_row(position, posSide="short"))
        self.okx.history.append(self.history_row(position, mgnMode="cross"))
        self.assertIsNone(self.tick(1))
        self.assertEqual(self.store.active_position().state, "SETTLING")

    def test_ambiguous_history_halts_instead_of_guessing(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, type="2"))
        self.okx.history.append(self.history_row(position, type="6"))
        report = self.tick(1)
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.store.active_position().state, "SETTLING")

    def test_missing_realized_pnl_halts_no_zero_fallback(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        row = self.history_row(position)
        del row["realizedPnl"]
        self.okx.history.append(row)
        report = self.tick(1)
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.store.closed_positions(), [])

    def test_gross_pnl_field_is_not_used_as_a_fallback(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        row = self.history_row(position)
        del row["realizedPnl"]
        row["pnl"] = "999"          # a gross field the fixed code must never substitute
        self.okx.history.append(row)
        report = self.tick(1)
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.store.closed_positions(), [])

    def test_nonfinite_realized_pnl_halts(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, realizedPnl="NaN"))
        report = self.tick(1)
        self.assertEqual(report.status, "HALTED", report.lines)

    def test_missing_or_zero_close_price_halts_no_fallback(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        row = self.history_row(position)
        del row["closeAvgPx"]
        self.okx.history.append(row)
        self.assertEqual(self.tick(1).status, "HALTED")

    def test_zero_close_price_halts(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, closeAvgPx="0"))
        self.assertEqual(self.tick(1).status, "HALTED")

    def test_size_mismatch_halts(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, closeTotalPos=str(position.contracts + D("0.01"))))
        report = self.tick(1)
        self.assertEqual(report.status, "HALTED", report.lines)

    def test_missing_close_size_halts(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        row = self.history_row(position)
        del row["closeTotalPos"]
        self.okx.history.append(row)
        self.assertEqual(self.tick(1).status, "HALTED")

    def test_close_time_before_open_is_rejected(self) -> None:
        """A history row that predates the position's own open must never be matched at all."""
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, cTime=str(self.okx.now_ms - 10_000_000),
                                                  uTime=str(self.okx.now_ms - 10_000_000)))
        self.assertIsNone(self.tick(1))                 # ignored, not matched — keeps waiting
        self.assertEqual(self.store.active_position().state, "SETTLING")
        report = self.tick(11)                          # and eventually times out rather than guess
        self.assertEqual(report.status, "HALTED", report.lines)

    def test_future_close_time_is_rejected(self) -> None:
        """A `uTime` far past the first local SETTLING + 60s is not a match — treated as not found
        yet, same as any other non-match — and eventually times out rather than guess."""
        position = self.open_long()
        self.force_settling(position)
        future_ms = self.okx.now_ms + 10_000_000
        self.okx.history.append(self.history_row(position, uTime=str(future_ms)))
        self.assertIsNone(self.tick(1))
        self.assertEqual(self.store.active_position().state, "SETTLING")
        report = self.tick(11)
        self.assertEqual(report.status, "HALTED", report.lines)

    def test_not_flat_yet_waits_before_booking(self) -> None:
        """The close must be booked only once the exchange shows the position flat."""
        position = self.open_long()
        self.force_settling(position, flat=False)      # exchange still shows the position open
        self.okx.history.append(self.history_row(position, type="2"))
        self.assertIsNone(self.tick(1))
        self.assertEqual(self.store.active_position().state, "SETTLING")
        self.assertEqual(self.store.closed_positions(), [])
        # it goes flat on the exchange on a later tick, and only then gets booked
        self.okx.positions.pop(position.side, None)
        report = self.tick(1)
        self.assertEqual(report.status, "CLOSED", report.lines)

    def test_settle_timeout_halts_whether_waiting_on_flat_or_on_history(self) -> None:
        position = self.open_long()
        self.force_settling(position, flat=False)
        report = self.tick(11)
        self.assertEqual(report.status, "HALTED", report.lines)

    def test_repeated_ticks_do_not_rebook_a_settled_close(self) -> None:
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, type="6", realizedPnl="11.814708069"))
        self.tick(1)
        self.assertEqual(len(self.store.closed_positions()), 1)
        for _ in range(3):
            self.assertIsNone(self.tick(0.2))
        self.assertEqual(len(self.store.closed_positions()), 1)

    def test_halted_bot_keeps_settling_but_places_no_new_orders(self) -> None:
        """A forced exit (BOOK_STOP) stays halted; it still drains a SETTLING leftover but opens nothing."""
        position = self.open_long(margin="100")
        self.okx.price = D("66000")                 # trips the book stop and halts for good
        self.tick(0.5)
        self.assertIn("BOOK_STOP", self.store.get_meta("halted"))
        self.assertEqual(self.store.closed_positions()[0].exit_reason, "BOOK_STOP")
        orders_before = len(self.okx.calls)
        self.analyst.answers.append(long())
        self.assertIsNone(self.tick(60))             # would have triggered an hourly review if not halted
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))     # book stop is not resumable
        self.assertFalse(any(call[1] == "/api/v5/trade/order" for call in self.okx.calls[orders_before:]))

    def test_resume_requires_the_exact_phrase(self) -> None:
        self.okx.fail_algo = True
        self.analyst.answers.append(long())
        self.tick()
        self.assertFalse(resume(self.store, "please let me trade", self.now))
        self.assertTrue(self.store.get_meta("halted"))

    def test_resume_transaction_rolls_back_fully_on_write_failure(self) -> None:
        """If the final RESUME-event write fails after the halt row has already been deleted in
        the same transaction, the whole transaction must roll back as one unit: the halt must
        reappear exactly as it was, not be left half-cleared with no RESUME event to show for it.
        Proves the single `_db()` transaction really is atomic, not just back-to-back statements
        sharing a connection."""
        halt_reason = f"{self.now.isoformat()} MANUAL"
        self.store.set_meta("halted", halt_reason)
        original_connect = sqlite3.connect

        class FlakyConnection(sqlite3.Connection):
            def execute(self, sql, *args, **kwargs):
                if "INSERT INTO events" in sql and "RESUME" in sql:
                    raise sqlite3.OperationalError("simulated failure")
                return super().execute(sql, *args, **kwargs)

        def flaky_connect(*args, **kwargs):
            kwargs["factory"] = FlakyConnection
            return original_connect(*args, **kwargs)

        with patch.object(sqlite3, "connect", flaky_connect):
            with self.assertRaises(sqlite3.OperationalError):
                resume(self.store, RESUME_PHRASE, self.now)
        # rolled back: the halt is exactly as it was, no partial clear, no stray event
        self.assertEqual(self.store.get_meta("halted"), halt_reason)
        self.assertEqual(self.store.count_events("RESUME"), 0)

    def test_resume_rejects_and_rolls_back_on_multiple_active_rows(self) -> None:
        """A corrupted journal with more than one active row must raise, and — now that the
        check lives inside the same transaction as the clear — must never leave a half-applied
        halt clear behind even though the raise happens after the check runs."""
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL")
        with self.store._db() as db:
            db.execute("INSERT INTO positions(state, side, open_client_id, contracts, lever, opened_at) "
                       "VALUES('OPEN', 'long', 'c1', '1', 1, ?)", (self.now.isoformat(),))
            db.execute("INSERT INTO positions(state, side, open_client_id, contracts, lever, opened_at) "
                       "VALUES('OPEN', 'short', 'c2', '1', 1, ?)", (self.now.isoformat(),))
        with self.assertRaises(TraderError):
            resume(self.store, RESUME_PHRASE, self.now)
        self.assertIsNotNone(self.store.get_meta("halted"))
        self.assertEqual(self.store.count_events("RESUME"), 0)

    def test_resume_vs_concurrent_book_stop_is_serialized(self) -> None:
        """Real two-thread race: resume() (clearing a stale MANUAL halt) and a fresh
        persist_book_stop() breach hit the same sqlite file at the same instant, many times, to
        flush out timing-dependent corruption. Before the fix, resume() read halted/events/active
        in one transaction and wrote the clear in a separate one, so a concurrent BOOK_STOP could
        land in that gap and get wiped out by resume's stale-informed clear — defeating the book
        stop's 'never resumable' guarantee. With everything in one BEGIN IMMEDIATE transaction,
        SQLite's writer lock makes the two calls strictly ordered, so exactly one of two
        consistent outcomes is possible for every trial, never a mix."""
        for trial in range(20):
            store = FuturesStore(self.root / f"race_{trial}.sqlite3")
            halt_reason = f"{self.now.isoformat()} MANUAL"
            store.set_meta("halted", halt_reason)
            barrier = threading.Barrier(2)
            resumed: dict[str, bool] = {}

            def run_resume() -> None:
                barrier.wait()
                resumed["ok"] = resume(store, RESUME_PHRASE, self.now)

            def run_book_stop() -> None:
                barrier.wait()
                store.persist_book_stop(self.now, D("-600"))

            t1 = threading.Thread(target=run_resume)
            t2 = threading.Thread(target=run_book_stop)
            t1.start(); t2.start()
            t1.join(); t2.join()

            halted = store.get_meta("halted")
            self.assertEqual(store.count_events("BOOK_STOP"), 1, f"trial {trial}")
            if resumed["ok"]:
                # resume's transaction committed first: the stale MANUAL halt was validly clear
                # at that instant, then the book stop re-halted fresh right afterwards.
                self.assertIsNotNone(halted, f"trial {trial}")
                self.assertIn("BOOK_STOP", halted, f"trial {trial}")
                self.assertEqual(store.count_events("RESUME"), 1, f"trial {trial}")
            else:
                # the book stop's transaction committed first (or resume's own transaction
                # observed its event): resume correctly refused rather than wiping it out, and
                # the original MANUAL halt — never overwritten by persist_book_stop — survives.
                self.assertEqual(halted, halt_reason, f"trial {trial}")
                self.assertEqual(store.count_events("RESUME"), 0, f"trial {trial}")

    # --- targeted fixes: forced-exit halt, atomic settle, time-window matching -----

    def test_close_position_is_atomic_and_rejects_stale_duplicate_writes(self) -> None:
        """A second close on the same row (crash/restart replay or a race) must be a no-op:
        no PnL overwrite, no second CLOSE event, no change to an already-set halt."""
        position = self.open_long()
        self.force_settling(position)
        ok = self.store.close_position(position.id, now=self.now, closed_at=self.now.isoformat(),
                                       pnl_usdt=D("10"), exit_reason="SIGNAL", close_detail="first",
                                       halt_reason=f"{self.now.isoformat()} LIQUIDATION")
        self.assertTrue(ok)
        self.assertEqual(self.store.count_events("CLOSE"), 1)
        self.assertEqual(self.store.count_events("HALT"), 1)
        halted_after_first = self.store.get_meta("halted")
        dup = self.store.close_position(position.id, now=self.now, closed_at=self.now.isoformat(),
                                        pnl_usdt=D("999"), exit_reason="ADL", close_detail="stale duplicate",
                                        halt_reason=f"{self.now.isoformat()} ADL")
        self.assertFalse(dup)
        closed = self.store.closed_positions()[0]
        self.assertEqual(closed.pnl_usdt, D("10"))
        self.assertEqual(closed.exit_reason, "SIGNAL")
        self.assertEqual(self.store.count_events("CLOSE"), 1)
        self.assertEqual(self.store.count_events("HALT"), 1)
        self.assertEqual(self.store.get_meta("halted"), halted_after_first)   # not overwritten

    def test_forced_halt_preserves_an_existing_halt_reason(self) -> None:
        """If the trader is already halted for another reason, a forced ADL/liquidation close
        must book normally but never overwrite the original halt reason."""
        position = self.open_long()
        self.force_settling(position)
        self.store.set_meta("halted", "2026-01-01T00:00:00+00:00 BOOK_STOP")
        self.okx.history.append(self.history_row(position, type="6", realizedPnl="11.814708069"))
        report = self.tick(1)      # halted path settles directly, bypassing _reconcile
        self.assertEqual(report.status, "CLOSED", report.lines)
        closed = self.store.closed_positions()[0]
        self.assertEqual(closed.exit_reason, "ADL")
        self.assertEqual(self.store.get_meta("halted"), "2026-01-01T00:00:00+00:00 BOOK_STOP")
        self.assertEqual(self.store.count_events("HALT"), 0)   # no new halt was recorded

    def test_closed_position_window_rejects_a_trade_opened_days_later(self) -> None:
        """The real client's own matcher: cTime must sit within 60s of our opened_at, and uTime must
        not run past the first local close + 60s — an unrelated later trade on the same side,
        same instrument, same margin mode must never be mistaken for this position's close."""
        opened_at = datetime(2026, 12, 3, 9, 42, 57, 106874, tzinfo=timezone.utc)
        not_after = datetime(2026, 12, 3, 9, 53, 2, 83271, tzinfo=timezone.utc)   # closed_at + 60s
        row = {"instId": "BTC-USDT-SWAP", "posSide": "short", "mgnMode": "isolated", "type": "6",
               "openAvgPx": "54178.9885", "closeAvgPx": "53167.34", "closeTotalPos": "1.2",
               "realizedPnl": "11.814708069", "cTime": "1796290978167", "uTime": "1796291515773"}
        self.okx.history.append(row)
        self.assertEqual(self.client.closed_position("short", opened_at, not_after), row)
        later = dict(row, cTime=str(int(opened_at.timestamp() * 1000) + 3 * 86_400_000),
                    uTime=str(int(opened_at.timestamp() * 1000) + 3 * 86_400_000 + 300_000))
        self.okx.history.append(later)
        # the delayed, unrelated row must be filtered out — the unique real match still wins
        self.assertEqual(self.client.closed_position("short", opened_at, not_after), row)

    def test_real_client_exact_replay_halts_and_is_idempotent_on_repeat(self) -> None:
        """The exact owner-reported ADL replay: short BTC-USDT-SWAP, opened 2026-12-03T09:42:57.106874Z,
        closed_at 2026-12-03T09:52:02.083271Z, cTime 1796290978167, uTime 1796291515773, type 6 ADL,
        openAvgPx 54178.9885, closeTotalPos 1.2, closeAvgPx 53167.34, realizedPnl 11.814708069.
        Replaying the tick twice (as happened on 2026-12-16) must halt exactly once, book exactly
        once, and never place or cancel a single order/algo on the exchange."""
        opened_at = datetime.fromisoformat("2026-12-03T09:42:57.106874+00:00")
        closed_at = datetime.fromisoformat("2026-12-03T09:52:02.083271+00:00")
        position = self.store.create_opening(side="short", client_id="FT" + "a" * 30,
                                              contracts=D("1.2"), lever=2, now=opened_at, decision_id=None)
        self.store.update(position.id, state="OPEN", entry_price=D("54178.9885"), algo_id="A1")
        self.okx.algos["A1"] = {"algoId": "A1", "instId": "BTC-USDT-SWAP", "state": "canceled",
                                "posSide": "short", "actualSide": ""}
        self.store.update(position.id, state="SETTLING", closed_at=closed_at.isoformat())
        self.okx.history.append({
            "instId": "BTC-USDT-SWAP", "posSide": "short", "mgnMode": "isolated", "type": "6",
            "openAvgPx": "54178.9885", "closeAvgPx": "53167.34", "closeTotalPos": "1.2",
            "realizedPnl": "11.814708069", "cTime": "1796290978167", "uTime": "1796291515773"})
        self.now = closed_at
        calls_before = len(self.okx.calls)
        report = self.trader.step()
        self.assertIsNotNone(report)
        self.assertEqual(report.status, "HALTED", report.lines)
        closed = self.store.closed_positions()[0]
        self.assertEqual(closed.exit_reason, "ADL")
        self.assertEqual(closed.pnl_usdt, D("11.81470807"))
        self.assertIn("ADL", self.store.get_meta("halted"))
        orders_and_algos = [c for c in self.okx.calls if c[1] in (
            "/api/v5/trade/order", "/api/v5/trade/order-algo", "/api/v5/trade/cancel-algos")]
        self.assertEqual(orders_and_algos, [])
        # replay the tick again (Dec 16, twice): no double booking, no new exchange side effects
        again = self.trader.step()
        self.assertIsNone(again)
        again2 = self.trader.step()
        self.assertIsNone(again2)
        self.assertEqual(len(self.store.closed_positions()), 1)
        self.assertEqual(self.store.count_events("CLOSE"), 1)
        self.assertEqual(self.store.count_events("HALT"), 1)
        self.assertEqual([c for c in self.okx.calls if c[1] in (
            "/api/v5/trade/order", "/api/v5/trade/order-algo", "/api/v5/trade/cancel-algos")], [])
        self.assertEqual(len(self.okx.calls), calls_before + len(orders_and_algos) +
                         sum(1 for c in self.okx.calls[calls_before:] if c[1] not in (
                             "/api/v5/trade/order", "/api/v5/trade/order-algo", "/api/v5/trade/cancel-algos")))

    def test_restart_never_auto_resumes_or_places_new_orders(self) -> None:
        """A forced halt must survive a process restart: a fresh FuturesTrader/FuturesStore pointed
        at the same DB file must not auto-clear `halted`, settle anything further, or place orders."""
        position = self.open_long()
        self.force_settling(position)
        self.okx.history.append(self.history_row(position, type="6", realizedPnl="11.814708069"))
        self.tick(1)
        self.assertTrue(self.store.get_meta("halted"))
        calls_before = len(self.okx.calls)
        restarted_store = FuturesStore(self.store.path)
        restarted_messages: list[str] = []
        restarted_analyst = FakeAnalyst()
        restarted_analyst.answers.append(long())
        restarted_trader = FuturesTrader(
            client=self.client, store=restarted_store, settings=FuturesSettings(), analyst=restarted_analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            notifier=restarted_messages.append, clock=lambda: self.now, sleeper=lambda _s: None)
        for _ in range(3):
            self.assertIsNone(restarted_trader.step())
        self.assertTrue(restarted_store.get_meta("halted"))
        self.assertFalse(any(c[1] == "/api/v5/trade/order" for c in self.okx.calls[calls_before:]))
        self.assertEqual(len(self.store.closed_positions()), 1)


    # --- audit 2026-12-16: _wait/cancel/get_algo failures must HALT, not ERROR -----

    def test_close_wait_failure_after_oco_cancel_halts_not_error(self) -> None:
        """Normal exit: once the protective OCO is cancelled, a DemoError/OSError raised while
        polling the close order (not just at placement) must HALT with an explicit warning —
        a plain ERROR would leave the owner thinking the bot is still protected."""
        position = self.open_long()
        self.client.get_swap_order = lambda cid: (_ for _ in ()).throw(DemoError("ответ не получен"))
        self.analyst.answers.append(FuturesDecision(CLOSE, 70, reasons_ru=("импульс выдохся",)))
        report = self.tick(60)
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.okx.algos[position.algo_id]["state"], "canceled")   # OCO already gone
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("без защиты", halted)
        stuck = self.store.active_position()
        self.assertIsNotNone(stuck)
        self.assertEqual(stuck.state, "CLOSING")

    def test_emergency_close_wait_failure_still_halts_not_error(self) -> None:
        """OCO placement fails (protection never established) and the emergency market close's
        own confirmation poll then fails with DemoError: must still HALT explicitly, not ERROR,
        and must never claim the position is closed."""
        self.okx.fail_algo = True
        orig = self.client.get_swap_order
        calls = {"n": 0}

        def flaky(cid):
            calls["n"] += 1
            if calls["n"] == 1:
                return orig(cid)      # the entry IOC order's own confirmation succeeds
            raise DemoError("ответ не получен")   # the emergency close's confirmation fails

        self.client.get_swap_order = flaky
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertNotIn("закрыта по рынку", report.lines[-1])
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("НЕ подтверждено", halted)
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "CLOSING")
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    def test_close_oco_cancel_failure_halts_not_error(self) -> None:
        """A DemoError/OSError while cancelling or re-checking the protective OCO (before any
        close order is even sent) must HALT explicitly instead of surfacing as a plain ERROR."""
        self.open_long()
        self.client.cancel_swap_algo = lambda algo_id: (_ for _ in ()).throw(OSError("conn reset"))
        self.analyst.answers.append(FuturesDecision(CLOSE, 70, reasons_ru=("импульс выдохся",)))
        report = self.tick(60)
        self.assertEqual(report.status, "HALTED", report.lines)
        stuck = self.store.active_position()
        self.assertIsNotNone(stuck)
        self.assertEqual(stuck.state, "OPEN")   # never got as far as cancelling/closing

    def test_settle_while_halted_never_cancels_an_orphan_live_oco(self) -> None:
        """A position closed externally while the trader is halted may still have a live OCO on
        the exchange. Settlement must book the confirmed, flat, matched close — but it must NEVER
        place a cancel-algos POST while halted; it must notify the owner for manual review."""
        position = self.open_long()
        self.okx.positions.pop("long", None)
        self.okx.history.append(self.history_row(position, closeAvgPx="101000"))
        self.store.update(position.id, state="SETTLING", closed_at=self.now.isoformat())
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        calls_before = len(self.okx.calls)
        report = self.tick(1)
        self.assertEqual(report.status, "CLOSED", report.lines)
        new_posts = [c for c in self.okx.calls[calls_before:] if c[0] == "POST"]
        self.assertEqual(new_posts, [])     # no cancel-algos (or any other) POST while halted
        self.assertEqual(self.okx.algos[position.algo_id]["state"], "live")   # left untouched
        self.assertTrue(any("вручную" in m for m in self.messages))

    def test_halted_closing_promotion_checks_order_side_and_pos_side(self) -> None:
        """A halted CLOSING row may only be promoted to SETTLING by a close order that actually
        matches this position's expected side/posSide — never on filled-size alone."""
        position = self.open_long()
        close_id = "FT" + "i" * 30
        self.store.update(position.id, state="CLOSING", close_client_id=close_id, exit_reason="MANUAL")
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        self.okx.orders[close_id] = {"instId": "BTC-USDT-SWAP", "ordId": "OBAD", "clOrdId": close_id,
                                     "side": "buy", "posSide": "short", "state": "filled",
                                     "accFillSz": str(position.contracts), "avgPx": "101000"}
        report = self.tick(1)
        self.assertIsNone(report)
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "CLOSING")     # never promoted on the mismatched order

    def test_close_decision_reports_pending_not_closed_when_unsettled(self) -> None:
        """If the close order fills but the exchange history has not matched it yet this tick,
        the report must never claim CLOSED (flat) — only that the order filled and settlement
        is pending."""
        self.open_long()
        self.okx.price = D("101000")
        self.client.closed_position = lambda *a, **kw: None     # no match yet this tick
        self.analyst.answers.append(FuturesDecision(CLOSE, 70, reasons_ru=("импульс выдохся",)))
        report = self.tick(60)
        self.assertNotEqual(report.status, "CLOSED", report.lines)
        self.assertIn("подтверждён на следующей сверке", " ".join(report.lines).lower())
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "SETTLING")

    def test_manual_close_now_reports_pending_not_closed_when_unsettled(self) -> None:
        """close_now(): same rule for the owner's manual exit — a fill is not a confirmed flat."""
        self.open_long()
        self.client.closed_position = lambda *a, **kw: None
        report = self.trader.close_now()
        self.assertNotEqual(report.status, "CLOSED", report.lines)
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "SETTLING")

    # --- audit 2026-12-16 round 2: residual unsafe messages / BOOK_STOP bypass ----

    def test_emergency_close_confirmed_fill_never_claims_closed_on_market(self) -> None:
        """A filled, matching-side emergency close is only an unconfirmed market order: the
        halt text must not assert the position is actually closed ('закрыта по рынку') — only
        that the close order filled and the flat/history confirmation is still pending."""
        self.okx.fail_algo = True
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertNotIn("закрыта по рынку", report.lines[-1])
        self.assertNotIn("закрыта по рынку", "\n".join(self.messages))
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertTrue(any(w in halted for w in ("истори", "ожида", "подтвержд")))
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "CLOSING")   # not flat yet — only reconcile can promote it
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    def test_emergency_close_requires_matching_side_and_pos_side(self) -> None:
        """An emergency close order that fills in full but on the wrong side/posSide must never be
        treated as a confirmed close — size alone is not enough, exactly like the halted CLOSING
        promotion path."""
        import dataclasses
        self.okx.fail_algo = True
        close_cid: dict[str, str | None] = {"v": None}
        orig_place_market = self.client.place_market

        def spying_place_market(*, client_id: str, **kw):
            close_cid["v"] = client_id
            return orig_place_market(client_id=client_id, **kw)

        self.client.place_market = spying_place_market
        orig_get = self.client.get_swap_order

        def mismatching_get(client_id: str):
            order = orig_get(client_id)
            if order is not None and client_id == close_cid["v"]:
                return dataclasses.replace(order, side="buy", pos_side="short")
            return order

        self.client.get_swap_order = mismatching_get
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertNotIn("закрыта по рынку", report.lines[-1])
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("НЕ подтверждено", halted)
        position = self.store.active_position()
        self.assertIsNotNone(position)
        self.assertEqual(position.state, "CLOSING")
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    def test_close_false_via_effective_oco_never_claims_order_filled(self) -> None:
        """_close() returning False because the protective OCO triggered ('effective') at the
        same moment never placed our own close order at all — the owner-facing message must stay
        neutral ('pending'/'sent'), never claim 'Ордер закрытия исполнен' (our order filled)."""
        position = self.open_long()
        self.okx.algos[position.algo_id]["state"] = "effective"   # OCO fired concurrently
        self.analyst.answers.append(FuturesDecision(CLOSE, 70, reasons_ru=("импульс выдохся",)))
        report = self.tick(60)
        self.assertNotEqual(report.status, "CLOSED", report.lines)
        text = " ".join(report.lines).lower()
        self.assertNotIn("ордер закрытия исполнен", text)
        self.assertIn("сверке", text)
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "SETTLING")

    def test_manual_close_false_via_effective_oco_never_claims_order_filled(self) -> None:
        """Same neutral-wording rule for close_now() when the OCO triggers concurrently."""
        position = self.open_long()
        self.okx.algos[position.algo_id]["state"] = "effective"
        report = self.trader.close_now()
        self.assertNotEqual(report.status, "CLOSED", report.lines)
        text = " ".join(report.lines).lower()
        self.assertNotIn("ордер закрытия исполнен", text)
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "SETTLING")

    def test_book_stop_close_failure_still_halts_with_book_stop_marker_not_resumable(self) -> None:
        """If the forced BOOK_STOP close itself fails (place_market raises), the halt must still
        be recorded, must still carry the BOOK_STOP marker (so resume() stays refused forever,
        never silently falling back to a resumable MANUAL_REVIEW-style halt), and the owner must
        never be told the position is closed."""
        self.open_long(margin="100")
        self.okx.price = D("66000")   # trips the book-stop floor
        self.client.place_market = lambda **kw: (_ for _ in ()).throw(DemoError("network timeout"))
        report = self.tick(0.5)
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("BOOK_STOP", halted)
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))
        self.assertFalse(any("позиция закрыта" in m.lower() for m in self.messages))
        self.assertEqual(self.store.closed_positions(), [])

    def test_book_stop_close_pending_via_effective_oco_still_halts_with_marker(self) -> None:
        """If the book-stop close resolves as merely 'pending' (OCO triggers concurrently, exactly
        at the moment the trader tries to cancel it, so _close() returns False without ever
        claiming a flat exit), the halt must still carry the BOOK_STOP marker and must not claim
        the position is closed."""
        position = self.open_long(margin="100")
        self.okx.price = D("66000")
        orig_cancel = self.client.cancel_swap_algo

        def race_cancel(algo_id):
            # the OCO fires a moment before our cancel lands: simulate the exchange racing ahead
            self.okx.trigger(algo_id, "sl")
            return orig_cancel(algo_id)

        self.client.cancel_swap_algo = race_cancel
        report = self.tick(0.5)
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("BOOK_STOP", halted)
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))
        self.assertFalse(any("позиция закрыта" in m.lower() for m in self.messages))

    # --- audit 2026-12-16 round 3: BOOK_STOP persisted before the forced close ----

    def test_book_stop_halt_is_durable_before_the_first_exchange_action(self) -> None:
        """The halt and BOOK_STOP event must already be on disk before cancel_swap_algo — the
        first exchange action of the forced close — is ever called."""
        self.open_long(margin="100")
        self.okx.price = D("66000")          # trips the book-stop floor
        orig_cancel = self.client.cancel_swap_algo
        seen: dict[str, str | None] = {}

        def spying_cancel(algo_id: str) -> None:
            seen["halted_at_call"] = self.store.get_meta("halted")
            return orig_cancel(algo_id)

        self.client.cancel_swap_algo = spying_cancel
        report = self.tick(0.5)
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertIsNotNone(seen.get("halted_at_call"))
        self.assertIn("BOOK_STOP", seen["halted_at_call"])

    def test_book_stop_crash_during_close_propagates_but_restart_stays_locked(self) -> None:
        """A genuine crash (not a caught DemoError/OSError/TraderError) while cancelling the
        protective OCO — the very first exchange action of the forced close — must not be
        swallowed: it propagates exactly as an uncaught crash would. Because BOOK_STOP is
        persisted BEFORE that action, a fresh restart on the same DB still finds it locked."""
        self.open_long(margin="100")
        self.okx.price = D("66000")
        self.client.cancel_swap_algo = lambda algo_id: (_ for _ in ()).throw(
            RuntimeError("simulated crash"))
        with self.assertRaises(RuntimeError):
            self.tick(0.5)
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertIn("BOOK_STOP", halted)
        # a fresh process re-reading the same DB file after the crash/restart
        restarted_store = FuturesStore(self.store.path)
        self.assertIn("BOOK_STOP", restarted_store.get_meta("halted"))
        self.assertFalse(resume(restarted_store, RESUME_PHRASE, self.now))

    def test_book_stop_persistence_failure_stops_before_any_exchange_action(self) -> None:
        """If persisting the BOOK_STOP halt itself fails, the trader must stop right there —
        never attempt the forced close with no durable record of the breach — and must retry
        once persistence works again."""
        self.open_long(margin="100")
        self.okx.price = D("66000")
        calls_before = len(self.okx.calls)

        def failing_persist(now, equity):
            raise OSError("disk full")

        orig_persist = self.store.persist_book_stop
        self.store.persist_book_stop = failing_persist
        report = self.tick(0.5)
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertIsNone(self.store.get_meta("halted"))
        mutating = [c for c in self.okx.calls[calls_before:] if c[0] == "POST" and c[1] in (
            "/api/v5/trade/order", "/api/v5/trade/order-algo", "/api/v5/trade/cancel-algos")]
        self.assertEqual(mutating, [])
        self.store.persist_book_stop = orig_persist
        report2 = self.tick(1)
        self.assertEqual(report2.status, "HALTED", report2.lines)
        self.assertIn("BOOK_STOP", self.store.get_meta("halted"))

    def test_book_stop_notification_reports_triggering_equity_including_upl(self) -> None:
        """The BOOK_STOP message must show the actual equity that tripped the stop — realized
        book plus live unrealized PnL — not just the realized book value."""
        self.open_long(margin="100")
        self.okx.price = D("66000")          # realized book stays 1000; live upl drags equity down
        expected_upl = self.okx.upl("long")
        self.tick(0.5)
        text = self.messages[-1]
        self.assertNotIn("1000.00", text)
        import re
        match = re.search(r"капитал упал до (-?\d+\.\d+) USDT", text)
        self.assertIsNotNone(match)
        reported = D(match.group(1))
        self.assertEqual(reported, D("1000") + expected_upl)
        self.assertLess(reported, D("500"))

    def test_manual_close_attempt_after_book_stop_does_not_overwrite_marker(self) -> None:
        """Owner risk-reducing close is still allowed after BOOK_STOP, but if it fails (the
        position is stuck, not OPEN) the resulting generic halt must never replace the
        non-resumable BOOK_STOP marker."""
        self.open_long(margin="100")
        self.okx.price = D("66000")
        self.client.place_market = lambda **kw: (_ for _ in ()).throw(DemoError("network timeout"))
        self.tick(0.5)
        halted = self.store.get_meta("halted")
        self.assertIn("BOOK_STOP", halted)
        report = self.trader.close_now()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.store.get_meta("halted"), halted)   # BOOK_STOP marker preserved
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    # --- audit 2026-12-16 round 3: outbox notes (TOCTOU halt, BOOK_STOP race, close-side, OSError) --

    def test_record_halt_is_atomic_across_concurrent_callers(self) -> None:
        """A background step() halting on one error and a concurrent manual close_now() halting
        on another must never both win: the old get_meta()-then-set_meta() pattern used two
        separate transactions and so could let a late writer overwrite an earlier halt reason.
        record_halt() must check-and-set within a single transaction so, under real concurrency,
        exactly one reason is ever persisted and each caller still gets its own HALT event."""
        import threading
        barrier = threading.Barrier(2)
        store_a = FuturesStore(self.store.path)
        store_b = FuturesStore(self.store.path)
        results: dict[str, Exception | None] = {}

        def run(store: FuturesStore, reason: str, key: str) -> None:
            try:
                barrier.wait(timeout=5)
                store.record_halt(self.now, reason)
                results[key] = None
            except Exception as exc:  # pragma: no cover - surfaced via assertion below
                results[key] = exc

        t1 = threading.Thread(target=run, args=(store_a, "REASON_A", "a"))
        t2 = threading.Thread(target=run, args=(store_b, "REASON_B", "b"))
        t1.start(); t2.start()
        t1.join(timeout=10); t2.join(timeout=10)
        self.assertIsNone(results.get("a"))
        self.assertIsNone(results.get("b"))
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        # exactly one of the two reasons was persisted, never a corrupted mix of both
        self.assertTrue(("REASON_A" in halted) != ("REASON_B" in halted))
        # both callers still logged their own HALT event, even the one that lost the race
        self.assertEqual(self.store.count_events("HALT"), 2)

    def test_record_halt_survives_concurrent_cold_initialization(self) -> None:
        """Regression for the real failure mode: several FuturesStore instances racing their
        *first* open against a brand-new (not yet created) SQLite file. Initializing WAL mode
        and the schema used to run unconditionally inside every `_db()` transaction, so two
        concurrent cold `__init__`-time opens could collide while switching journal_mode and
        raise `database is locked` immediately rather than waiting out `busy_timeout`. Only the
        store construction itself is concurrent here, isolating cold-start setup from the
        steady-state transaction race already covered above."""
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cold" / "futures.sqlite3"
            self.assertFalse(db_path.exists())
            barrier = threading.Barrier(4)
            stores: dict[int, FuturesStore] = {}
            errors: dict[int, Exception] = {}

            def make_store(key: int) -> None:
                try:
                    barrier.wait(timeout=5)
                    stores[key] = FuturesStore(db_path)
                except Exception as exc:  # pragma: no cover - surfaced via assertion below
                    errors[key] = exc

            threads = [threading.Thread(target=make_store, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

            self.assertEqual(errors, {})
            self.assertEqual(len(stores), 4)
            for store in stores.values():
                store.record_halt(self.now, "COLD_START")
            self.assertIsNotNone(stores[0].get_meta("halted"))
            self.assertEqual(stores[0].count_events("HALT"), 4)

    def test_record_halt_survives_concurrent_access_to_preexisting_db(self) -> None:
        """Companion to the cold-start case: the schema/WAL already exist (this test's own
        `self.store` created them in setUp) and several *new* FuturesStore instances open that
        same pre-existing file concurrently. Must behave identically to cold start — no spurious
        `database is locked` from re-running setup against an already-initialized file."""
        barrier = threading.Barrier(3)
        stores: dict[int, FuturesStore] = {}
        errors: dict[int, Exception] = {}

        def make_store(key: int) -> None:
            try:
                barrier.wait(timeout=5)
                stores[key] = FuturesStore(self.store.path)
            except Exception as exc:  # pragma: no cover - surfaced via assertion below
                errors[key] = exc

        threads = [threading.Thread(target=make_store, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, {})
        self.assertEqual(len(stores), 3)
        for store in stores.values():
            store.record_halt(self.now, "PREEXISTING")
        self.assertIsNotNone(self.store.get_meta("halted"))
        self.assertEqual(self.store.count_events("HALT"), 3)

    def test_halt_still_logs_its_own_event_when_it_loses_the_race(self) -> None:
        """Sequential proxy for the race: once a halt is already on record, a second, unrelated
        _halt() call must not touch `halted` but must still record its own HALT event (never
        silently dropped) — matching record_halt()'s contract."""
        self.store.record_halt(self.now, "FIRST")
        self.store.record_halt(self.now, "SECOND")
        self.assertIn("FIRST", self.store.get_meta("halted"))
        self.assertNotIn("SECOND", self.store.get_meta("halted"))
        self.assertEqual(self.store.count_events("HALT"), 2)

    def test_resume_stays_blocked_when_generic_halt_wins_race_against_book_stop(self) -> None:
        """If a generic halt's reason text wins the TOCTOU race and gets persisted to `halted`
        before `persist_book_stop` runs, the `halted` string itself will not contain "BOOK_STOP".
        `persist_book_stop` still always logs its own BOOK_STOP event unconditionally, so resume()
        must also refuse on that event, not just on the `halted` text, or a real book breach could
        be resumed away by looking like an ordinary, resumable halt."""
        self.store.record_halt(self.now, "SOME_UNRELATED_FAULT")
        persisted = self.store.persist_book_stop(self.now, D("450"))
        self.assertFalse(persisted)                      # lost the race, reason text not in halted
        halted = self.store.get_meta("halted")
        self.assertNotIn("BOOK_STOP", halted)
        self.assertEqual(self.store.count_events("BOOK_STOP"), 1)   # event always recorded regardless
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    def test_close_requires_matching_side_and_pos_side_before_settling(self) -> None:
        """The normal (non-emergency) _close() path — used by both a CLOSE decision and the
        owner's close_now() — must reject a filled close order whose side/posSide do not match
        this position before moving it to SETTLING, exactly like the emergency-close and
        halted-CLOSING-promotion paths already do."""
        import dataclasses
        position = self.open_long()
        close_cid: dict[str, str | None] = {"v": None}
        orig_place_market = self.client.place_market

        def spying_place_market(*, client_id: str, **kw):
            close_cid["v"] = client_id
            return orig_place_market(client_id=client_id, **kw)

        self.client.place_market = spying_place_market
        orig_get = self.client.get_swap_order

        def mismatching_get(client_id: str):
            order = orig_get(client_id)
            if order is not None and client_id == close_cid["v"]:
                return dataclasses.replace(order, side="buy", pos_side="short")
            return order

        self.client.get_swap_order = mismatching_get
        report = self.trader.close_now()
        self.assertEqual(report.status, "HALTED", report.lines)
        halted = self.store.get_meta("halted")
        self.assertIsNotNone(halted)
        self.assertNotIn("подтвердилось полностью", halted)   # the dedicated mismatch message, not size
        position_after = self.store.active_position()
        self.assertIsNotNone(position_after)
        self.assertEqual(position_after.state, "CLOSING")     # never promoted on the mismatched order
        self.assertFalse(resume(self.store, RESUME_PHRASE, self.now))

    def test_manual_close_now_handles_oserror_from_pre_close_reconcile(self) -> None:
        """close_now() calls _reconcile() before fetching the position/calling _close(); a network
        OSError raised there (before the OCO is ever touched) must be reported as a plain, retryable
        ERROR — exactly like step()'s own (DemoError, OSError) handling — never an uncaught crash,
        and never a HALT (the position is still fully protected, nothing unsafe happened)."""
        position = self.open_long()
        orig_get_position = self.client.get_position
        self.client.get_position = lambda *a, **kw: (_ for _ in ()).throw(OSError("network down"))
        report = self.trader.close_now()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertIsNone(self.store.get_meta("halted"))
        stuck = self.store.active_position()
        self.assertEqual(stuck.state, "OPEN")
        self.assertEqual(stuck.id, position.id)
        # manual emergency risk reduction must still work once the exchange is reachable again
        self.client.get_position = orig_get_position
        report2 = self.trader.close_now()
        self.assertEqual(report2.status, "CLOSED", report2.lines)
        self.assertIsNone(self.store.active_position())


class HardRuleTests(unittest.TestCase):
    def test_rules(self) -> None:
        settings = FuturesSettings()
        wild = FuturesDecision(OPEN_LONG, 90, 20, D("500"), D("0.01"), D("99"))
        clamped = apply_hard_rules(wild, settings=settings, has_position=False, entries_today=0)
        self.assertEqual((clamped.action, clamped.leverage, clamped.margin_pct), (OPEN_LONG, 3, D("100")))
        self.assertEqual((clamped.stop_loss_pct, clamped.take_profit_pct), (D("0.3"), D("30")))
        for kwargs in ({"has_position": True, "entries_today": 0},
                       {"has_position": False, "entries_today": 6}):
            self.assertEqual(apply_hard_rules(wild, settings=settings, **kwargs).action, HOLD)
        shy = FuturesDecision(OPEN_SHORT, 30, 2, D("20"), D("1"), D("2"))
        self.assertEqual(apply_hard_rules(shy, settings=settings, has_position=False, entries_today=0).action, HOLD)
        close = FuturesDecision(CLOSE, 90)
        self.assertEqual(apply_hard_rules(close, settings=settings, has_position=False, entries_today=0).action, HOLD)

    def test_parse(self) -> None:
        decision = parse_decision('думаю... {"action": "OPEN_SHORT", "confidence": 72, "leverage": 2, '
                                  '"margin_pct": 30, "stop_loss_pct": 1.5, "take_profit_pct": 4, '
                                  '"reasons_ru": ["перегрев"], "lesson_ru": "не гнаться"}')
        self.assertEqual((decision.action, decision.leverage, decision.stop_loss_pct), (OPEN_SHORT, 2, D("1.5")))
        with self.assertRaises(NewsError):
            parse_decision('{"action": "YOLO"}')


if __name__ == "__main__":
    unittest.main()
