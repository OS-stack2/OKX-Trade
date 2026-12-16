"""Stdlib unittest TDD suite for bot.regime_strategy (pure, no network/client)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import unittest

from bot.regime_strategy import (
    DAY_MS, SMA_PERIOD, TREND_LOOKBACK, STOP_DISTANCE_PCT,
    TARGET_NOTIONAL_FRACTION, DailyClose, RegimeSignal, parse_confirmed_daily_closes,
    regime_signal, signal_for,
)

BASE_DATE = datetime(2024, 1, 1, tzinfo=timezone.utc)
BASE_TS = int(BASE_DATE.timestamp() * 1000)
MIN = SMA_PERIOD + TREND_LOOKBACK  # 60 confirmed candles required


def candle_row(ts: int, close, confirm: str = "1", o=None) -> list:
    o = close if o is None else o
    h = max(Decimal(str(o)), Decimal(str(close)))
    l = min(Decimal(str(o)), Decimal(str(close)))
    # OKX /market/candles row: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
    return [str(ts), str(o), str(h), str(l), str(close), "1", "1", "1", confirm]


def closes_from(prices, start=BASE_DATE.date()):
    return [DailyClose(start + timedelta(days=i), Decimal(str(p)))
            for i, p in enumerate(prices)]


class TestParseConfirmedDailyCloses(unittest.TestCase):
    def test_accepts_newest_first_and_returns_ascending(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        rows.reverse()  # newest first, as OKX returns
        closes = parse_confirmed_daily_closes(rows)
        self.assertEqual(len(closes), MIN)
        self.assertEqual([c.day for c in closes],
                         [BASE_DATE.date() + timedelta(days=i) for i in range(MIN)])
        self.assertEqual(closes[0].close, Decimal("100"))
        self.assertEqual(closes[-1].close, Decimal(str(100 + MIN - 1)))

    def test_accepts_already_ascending(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        closes = parse_confirmed_daily_closes(rows)
        self.assertEqual(len(closes), MIN)

    def test_skips_unconfirmed_candle(self) -> None:
        # 61 rows: one extra unconfirmed (today's in-progress) candle on top.
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        rows.append(candle_row(BASE_TS + MIN * DAY_MS, 9999, confirm="0"))
        closes = parse_confirmed_daily_closes(rows)
        self.assertEqual(len(closes), MIN)
        self.assertEqual(closes[-1].close, Decimal(str(100 + MIN - 1)))

    def test_requires_at_least_sixty_confirmed(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN - 1)]
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)

    def test_rejects_short_row(self) -> None:
        rows = [["1", "2", "3", "4", "5", "6", "7", "8"]]  # len 8 < 9
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)

    def test_rejects_non_list_row(self) -> None:
        rows = ["not a row"]
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)

    def test_rejects_non_midnight_ts(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        rows[-1][0] = str(BASE_TS + (MIN - 1) * DAY_MS + 1000)  # off midnight
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)

    def test_rejects_bad_ts(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        rows[-1][0] = "notanumber"
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)

    def test_rejects_non_positive_close(self) -> None:
        for bad in ("0", "-5"):
            with self.subTest(bad=bad):
                rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
                rows[-1][4] = bad
                with self.assertRaises(ValueError):
                    parse_confirmed_daily_closes(rows)

    def test_rejects_non_finite_close(self) -> None:
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(bad=bad):
                rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
                rows[-1][4] = bad
                with self.assertRaises(ValueError):
                    parse_confirmed_daily_closes(rows)

    def test_rejects_bad_close(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        rows[-1][4] = "abc"
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)

    def test_rejects_gap_in_days(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        del rows[30]  # a confirmed day goes missing -> gap
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)

    def test_rejects_duplicate_day(self) -> None:
        rows = [candle_row(BASE_TS + i * DAY_MS, 100 + i) for i in range(MIN)]
        rows[-1] = candle_row(BASE_TS + (MIN - 2) * DAY_MS, 9999)  # duplicate ts
        with self.assertRaises(ValueError):
            parse_confirmed_daily_closes(rows)


class TestRegimeSignal(unittest.TestCase):
    def test_all_flat_closes_signal_flat(self) -> None:
        self.assertEqual(signal_for(closes_from([100] * MIN)), "FLAT")

    def test_rising_trend_signals_long(self) -> None:
        # last close > sma_now > sma_prev
        self.assertEqual(signal_for(closes_from(range(1, MIN + 1))), "LONG")

    def test_falling_trend_signals_short(self) -> None:
        self.assertEqual(signal_for(closes_from(range(MIN, 0, -1))), "SHORT")

    def test_long_boundary_exact_formula(self) -> None:
        # closes[0..49]=100 (sma_prev), closes[50..59]=110, last close=110
        prices = [100] * 50 + [110] * 10
        sig = regime_signal(closes_from(prices))
        self.assertEqual(sig.signal, "LONG")
        self.assertEqual(sig.sma_prev, Decimal("100"))
        self.assertEqual(sig.sma_now, Decimal("102"))  # (40*100 + 10*110)/50
        self.assertEqual(sig.close, Decimal("110"))

    def test_short_boundary_exact_formula(self) -> None:
        prices = [110] * 50 + [100] * 10
        sig = regime_signal(closes_from(prices))
        self.assertEqual(sig.signal, "SHORT")
        self.assertEqual(sig.sma_prev, Decimal("110"))
        self.assertEqual(sig.sma_now, Decimal("108"))  # (40*110 + 10*100)/50
        self.assertEqual(sig.close, Decimal("100"))

    def test_flat_when_close_below_sma_but_sma_rising(self) -> None:
        # last close < sma_now (short leg) but sma_now > sma_prev (long leg) -> FLAT
        prices = [100] * 50 + [110] * 9 + [100]
        self.assertEqual(signal_for(closes_from(prices)), "FLAT")

    def test_flat_when_close_above_sma_but_sma_falling(self) -> None:
        prices = [110] * 50 + [100] * 9 + [120]
        self.assertEqual(signal_for(closes_from(prices)), "FLAT")

    def test_signal_carries_last_day_and_details(self) -> None:
        sig = regime_signal(closes_from([100] * MIN, start=BASE_DATE.date()))
        self.assertEqual(sig.last_day, BASE_DATE.date() + timedelta(days=MIN - 1))
        self.assertEqual(sig.sma_now, Decimal("100"))
        self.assertEqual(sig.sma_prev, Decimal("100"))

    def test_requires_minimum_closes(self) -> None:
        with self.assertRaises(ValueError):
            regime_signal(closes_from([100] * (MIN - 1)))

    def test_regime_signal_is_immutable(self) -> None:
        sig = regime_signal(closes_from([100] * MIN))
        with self.assertRaises(AttributeError):
            sig.signal = "LONG"  # type: ignore[misc]


class TestConstants(unittest.TestCase):
    def test_strategy_constants(self) -> None:
        self.assertEqual(SMA_PERIOD, 50)
        self.assertEqual(TREND_LOOKBACK, 10)
        self.assertEqual(TARGET_NOTIONAL_FRACTION, Decimal("0.5"))
        self.assertEqual(STOP_DISTANCE_PCT, Decimal("2"))

    def test_no_take_profit_constant(self) -> None:
        # The reviewed paper has no take-profit leg: the regime entry is a
        # stop-loss-only conditional algo (2% stop, signal exit, costs only).
        self.assertFalse(hasattr(__import__("bot.regime_strategy", fromlist=["x"]), "TAKE_DISTANCE_PCT"))


if __name__ == "__main__":
    unittest.main()
