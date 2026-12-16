"""Regime strategy (daily SMA50) integration on the Demo futures trader.

Reuses the in-memory FakeSwap harness from test_futures_trader so the regime
path is exercised through the same execution, OCO-protection and settlement
machinery as the AI path — proving the safety invariants are shared, not
forked.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bot.demo_client import DemoCredentials
from bot.futures_trader import (HOLD, OPEN_LONG, OPEN_SHORT, FuturesClient, FuturesSettings,
                                FuturesStore, FuturesTrader, SwapInstrument)
from bot.news_radar import NewsStore
from bot.news_trader import NewsFeed
from bot.regime_strategy import DailyClose
from config import Config, ConfigError
from tests.test_futures_trader import CT, NOW, FakeAnalyst, FakeSwap, long


def regime_closes(signal: str, base=None):
    base = base or datetime(2026, 10, 1, tzinfo=timezone.utc).date()
    if signal == "LONG":
        prices = list(range(1, 61))
    elif signal == "SHORT":
        prices = list(range(60, 0, -1))
    else:
        prices = [100] * 60
    return [DailyClose(base + timedelta(days=i), D(str(p))) for i, p in enumerate(prices)]


class RegimeTraderTests(unittest.TestCase):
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
        self.daily_calls = 0
        self._daily = regime_closes("FLAT")

        def daily_closes():
            self.daily_calls += 1
            return self._daily

        self.daily_closes = daily_closes
        self.trader = self._make_trader(FuturesSettings(strategy="regime"))

    def _make_trader(self, settings: FuturesSettings) -> FuturesTrader:
        return FuturesTrader(
            client=self.client, store=self.store, settings=settings, analyst=self.analyst,
            instrument=lambda: SwapInstrument(CT, D("0.01"), D("0.01"), D("0.1"), D("100"), "live"),
            price=lambda: self.okx.price, market_text=lambda _now: "context",
            feed=NewsFeed(self.news.path, self.store, directions=("bullish", "bearish")),
            notifier=self.messages.append, clock=lambda: self.now, sleeper=lambda _s: None,
            daily_closes=self.daily_closes)

    def tick(self, minutes: float = 0):
        self.now += timedelta(minutes=minutes)
        self.okx.now_ms = int(self.now.timestamp() * 1000)
        return self.trader.step()

    def next_day(self) -> None:
        self.now += timedelta(days=1)
        self.okx.now_ms = int(self.now.timestamp() * 1000)

    def test_default_ai_strategy_calls_analyst_and_ignores_daily_closes(self) -> None:
        trader = self._make_trader(FuturesSettings())  # strategy="ai"
        self.analyst.answers.append(long())
        report = trader.step()
        self.assertEqual(report.status, "OPENED", report.lines)
        self.assertTrue(self.analyst.situations)
        self.assertEqual(self.daily_calls, 0)  # ai path never touches daily candles

    def test_regime_never_calls_analyst_and_ignores_feed(self) -> None:
        self._daily = regime_closes("FLAT")
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(self.analyst.situations, [])
        decisions = self.store.recent_decisions(8)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["trigger"], "REGIME")

    def test_regime_opens_long_with_exact_sizes_stop_only_and_1x(self) -> None:
        self._daily = regime_closes("LONG")
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        position = self.store.active_position()
        self.assertEqual((position.state, position.side, position.lever), ("OPEN", "long", 1))
        self.assertEqual(position.contracts, D("0.5"))
        self.assertEqual(position.stop_price, D("98000.0"))
        self.assertIsNone(position.take_price)                 # paper has no take-profit
        decision = self.store.recent_decisions(1)[0]
        self.assertEqual((decision["action"], decision["confidence"], decision["trigger"]),
                         (OPEN_LONG, 100, "REGIME"))
        self.assertEqual(json.loads(decision["detail"])["stop_only"], True)

    def test_regime_opens_short_with_exact_sizes_stop_only_and_1x(self) -> None:
        self._daily = regime_closes("SHORT")
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        position = self.store.active_position()
        self.assertEqual((position.state, position.side, position.lever), ("OPEN", "short", 1))
        self.assertEqual(position.contracts, D("0.5"))
        self.assertEqual(position.stop_price, D("102000.0"))
        self.assertIsNone(position.take_price)

    def test_regime_places_stop_loss_only_conditional_algo(self) -> None:
        self._daily = regime_closes("LONG")
        self.assertEqual(self.tick().status, "OPENED")
        posts = [body for m, p, body in self.okx.calls
                 if m == "POST" and p == "/api/v5/trade/order-algo"]
        self.assertEqual(len(posts), 1)
        body = posts[0]
        self.assertEqual(body["ordType"], "conditional")
        self.assertEqual(body["side"], "sell")
        self.assertEqual(body["posSide"], "long")
        self.assertEqual(body["sz"], "0.5")
        self.assertTrue(body["algoClOrdId"].startswith("FA"))
        self.assertEqual(body["slTriggerPx"], "98000.0")
        self.assertEqual(body["slOrdPx"], "-1")
        for forbidden in ("tpTriggerPx", "tpOrdPx", "tp"):
            self.assertNotIn(forbidden, body)

    def test_regime_stop_loss_settles_from_history(self) -> None:
        self._daily = regime_closes("LONG")
        self.assertEqual(self.tick().status, "OPENED")
        position = self.store.active_position()
        self.okx.trigger(position.algo_id, "sl")
        report = self.tick(1)
        self.assertEqual(report.status, "CLOSED", report.lines)
        closed = self.store.closed_positions()[0]
        self.assertEqual(closed.exit_reason, "STOP_LOSS")
        self.assertLess(closed.pnl_usdt, 0)

    def test_ai_path_still_places_oco_not_stop_only(self) -> None:
        trader = self._make_trader(FuturesSettings())  # strategy="ai"
        self.analyst.answers.append(long())
        self.assertEqual(trader.step().status, "OPENED")
        posts = [body for m, p, body in self.okx.calls
                 if m == "POST" and p == "/api/v5/trade/order-algo"]
        self.assertEqual(len(posts), 1)
        body = posts[0]
        self.assertEqual(body["ordType"], "oco")
        self.assertIn("tpTriggerPx", body)
        self.assertIn("tpOrdPx", body)
        self.assertIn("slTriggerPx", body)
        self.assertIn("slOrdPx", body)
        decision = self.store.recent_decisions(1)[0]
        self.assertEqual(json.loads(decision["detail"])["stop_only"], False)
        position = self.store.active_position()
        self.assertIsNotNone(position.take_price)

    def test_regime_hold_same_side_marks_day(self) -> None:
        self._daily = regime_closes("LONG")
        self.tick()  # opens long on day 1
        self.next_day()
        report = self.tick()  # same LONG signal -> HOLD
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(self.store.active_position().side, "long")
        self.assertEqual(self.store.get_meta("last_regime_day"), self.now.date().isoformat())
        self.assertEqual(self.store.decision_counts().get(HOLD, 0), 1)

    def test_regime_once_per_day_no_duplicate_decisions(self) -> None:
        self._daily = regime_closes("FLAT")
        self.tick()
        self.assertIsNone(self.tick())  # same day: nothing further
        self.assertEqual(sum(self.store.decision_counts().values()), 1)

    def test_regime_flat_closes_signal_and_reholds_next_day_pending(self) -> None:
        self._daily = regime_closes("LONG")
        self.tick()  # day 1: open long
        self.next_day()
        self._daily = regime_closes("FLAT")
        report = self.tick()
        self.assertEqual(report.status, "CLOSED", report.lines)
        self.assertIsNone(self.store.active_position())
        self.assertEqual(self.store.closed_positions()[-1].exit_reason, "SIGNAL")
        # day stays pending until the (now-flat) evaluation is recorded
        self.assertEqual(self.store.get_meta("last_regime_day"), NOW.date().isoformat())
        report = self.tick()
        self.assertEqual(report.status, "HOLD", report.lines)
        self.assertEqual(self.store.get_meta("last_regime_day"), self.now.date().isoformat())

    def test_regime_opposite_flips_after_close_on_next_tick(self) -> None:
        self._daily = regime_closes("LONG")
        self.tick()  # day 1: long
        self.next_day()
        self._daily = regime_closes("SHORT")
        report = self.tick()
        self.assertEqual(report.status, "CLOSED", report.lines)
        self.assertIsNone(self.store.active_position())
        self.assertEqual(self.store.get_meta("last_regime_day"), NOW.date().isoformat())
        report = self.tick()  # flat + SHORT -> open short
        self.assertEqual(report.status, "OPENED", report.lines)
        position = self.store.active_position()
        self.assertEqual(position.side, "short")
        self.assertEqual(self.store.decision_counts().get(OPEN_SHORT, 0), 1)
        self.assertEqual(self.store.decision_counts().get(OPEN_LONG, 0), 1)

    def test_regime_transient_error_reports_error_and_retries(self) -> None:
        def boom():
            self.daily_calls += 1
            raise OSError("дневные свечи недоступны")

        self.daily_closes = boom
        self.trader = self._make_trader(FuturesSettings(strategy="regime"))
        report = self.tick()
        self.assertEqual(report.status, "ERROR", report.lines)
        self.assertIsNone(self.store.get_meta("halted"))
        self.assertIsNone(self.store.get_meta("last_regime_day"))
        # recovery: the same day re-evaluates once data returns
        self._daily = regime_closes("LONG")
        self.daily_closes = self._counting_daily
        self.trader.daily_closes = self.daily_closes
        report = self.tick()
        self.assertEqual(report.status, "OPENED", report.lines)
        self.assertEqual(self.store.get_meta("last_regime_day"), self.now.date().isoformat())

    def _counting_daily(self):
        self.daily_calls += 1
        return self._daily

    def test_regime_halted_bot_stays_halted_and_makes_no_calls(self) -> None:
        self.store.set_meta("halted", f"{self.now.isoformat()} MANUAL_REVIEW")
        before_posts = [c for c in self.okx.calls if c[0] == "POST"]
        report = self.tick()
        self.assertIsNone(report)
        self.assertEqual(self.daily_calls, 0)
        self.assertEqual(self.analyst.situations, [])
        self.assertEqual([c for c in self.okx.calls if c[0] == "POST"], before_posts)
        self.assertIn("MANUAL_REVIEW", self.store.get_meta("halted"))

    def test_strategy_env_flag_validation(self) -> None:
        env = self.root / ".env"
        env.write_text("OKX_FUTURES_ENABLED=1\nOKX_FUTURES_STRATEGY=regime\n", encoding="utf-8")
        self.assertEqual(FuturesSettings.from_env_file(env).strategy, "regime")
        env.write_text("OKX_FUTURES_ENABLED=1\nOKX_FUTURES_STRATEGY=momentum\n", encoding="utf-8")
        with self.assertRaises(ConfigError):
            FuturesSettings.from_env_file(env)
        env.write_text("OKX_FUTURES_ENABLED=1\n", encoding="utf-8")
        self.assertEqual(FuturesSettings.from_env_file(env).strategy, "ai")


if __name__ == "__main__":
    unittest.main()
