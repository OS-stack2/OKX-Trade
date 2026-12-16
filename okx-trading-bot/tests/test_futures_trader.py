"""Futures experiment: execution, protection, settlement and the rules the model cannot override."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import parse_qs, urlsplit

from bot.demo_client import DemoCredentials
from bot.futures_trader import (CLOSE, HOLD, OPEN_LONG, OPEN_SHORT, RESUME_PHRASE, FuturesClient,
                                FuturesDecision, FuturesSettings, FuturesStore, FuturesTrader,
                                SwapInstrument, apply_hard_rules, parse_decision, resume)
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
            self.algos[algo_id] = {"algoId": algo_id, "instId": "BTC-USDT-SWAP", "state": "live",
                                   "posSide": body["posSide"], "sz": body["sz"],
                                   "tp": D(body["tpTriggerPx"]), "sl": D(body["slTriggerPx"])}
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
            return self.ok([{"instId": "BTC-USDT-SWAP", "posSide": side, "mgnMode": "isolated",
                             "pos": str(p["pos"]), "avgPx": str(p["avg"]), "upl": str(self.upl(side)),
                             "liqPx": "1"} for side, p in self.positions.items()])
        if method == "GET" and path == "/api/v5/market/ticker":
            return self.ok([{"instId": "BTC-USDT-SWAP", "last": str(self.price)}])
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

    def test_loss_at_stop_is_capped_at_a_quarter_of_the_book(self) -> None:
        position = self.open_long(margin="100", stop="10", take="20")
        loss = position.contracts * CT * D("100000") * (D("0.10") + D("0.001"))
        self.assertLessEqual(loss, D("250.01"))
        self.assertGreater(loss, D("240"))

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
        self.okx.fail_algo = True
        self.analyst.answers.append(long())
        report = self.tick()
        self.assertEqual(report.status, "HALTED", report.lines)
        self.assertEqual(self.okx.positions, {})
        self.assertTrue(resume(self.store, RESUME_PHRASE, self.now))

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
