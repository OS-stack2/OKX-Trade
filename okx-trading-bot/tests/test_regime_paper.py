"""Stdlib unittest TDD suite for bot.regime_paper (offline, no network)."""
import csv
import io
import tempfile
import unittest
from datetime import datetime, timezone

from bot.regime_paper import (
    DAY_MS, COST_RATE, STARTING_EQUITY, TARGET_FRACTION, STOP_PRICE_FRACTION,
    WARMUP, FUNDING_SENSITIVITY_BPS, FUNDING_PERIODS_PER_DAY,
    Candle, InputError, Trade, build_report, buy_hold_return, generate_signals,
    funding_sensitivity, main, max_drawdown, read_candles, simulate, split_by_year,
)

BASE_TS = int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def mk_candles(prices, start_ts=BASE_TS, spread=0.001):
    """Flat-ish OHLC candles (open==close==price, tiny wicks) from a price list."""
    out = []
    for i, p in enumerate(prices):
        o = c = p
        h = p * (1 + spread)
        l = p * (1 - spread)
        out.append(Candle(start_ts + i * DAY_MS, o, h, l, c))
    return out


def write_csv(path, rows, header=("ts", "open", "high", "low", "close")):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


class TestReadCandles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        self.tmp.close()

    def test_valid_file_parses(self):
        rows = [[BASE_TS + i * DAY_MS, 100 + i, 101 + i, 99 + i, 100.5 + i] for i in range(5)]
        write_csv(self.tmp.name, rows)
        candles = read_candles(self.tmp.name)
        self.assertEqual(len(candles), 5)
        self.assertEqual(candles[0].ts, BASE_TS)
        self.assertEqual(candles[-1].c, 104.5)

    def test_bad_header_rejected(self):
        write_csv(self.tmp.name, [[BASE_TS, 1, 2, 0.5, 1.5]], header=("time", "o", "h", "l", "c"))
        with self.assertRaises(InputError):
            read_candles(self.tmp.name)

    def test_non_integer_ts_rejected(self):
        write_csv(self.tmp.name, [["notanumber", 1, 2, 0.5, 1.5]])
        with self.assertRaises(InputError):
            read_candles(self.tmp.name)

    def test_non_contiguous_ts_rejected(self):
        rows = [
            [BASE_TS, 100, 101, 99, 100],
            [BASE_TS + 2 * DAY_MS, 100, 101, 99, 100],  # one-day gap skipped
        ]
        write_csv(self.tmp.name, rows)
        with self.assertRaises(InputError):
            read_candles(self.tmp.name)

    def test_non_ascending_ts_rejected(self):
        rows = [
            [BASE_TS, 100, 101, 99, 100],
            [BASE_TS - DAY_MS, 100, 101, 99, 100],
        ]
        write_csv(self.tmp.name, rows)
        with self.assertRaises(InputError):
            read_candles(self.tmp.name)

    def test_inconsistent_ohlc_rejected(self):
        # high below low/close/open
        rows = [[BASE_TS, 100, 90, 99, 100]]
        write_csv(self.tmp.name, rows)
        with self.assertRaises(InputError):
            read_candles(self.tmp.name)

    def test_non_positive_price_rejected(self):
        rows = [[BASE_TS, -1, 2, -2, 0]]
        write_csv(self.tmp.name, rows)
        with self.assertRaises(InputError):
            read_candles(self.tmp.name)

    def test_empty_file_rejected(self):
        with open(self.tmp.name, "w") as fh:
            fh.write("")
        with self.assertRaises(InputError):
            read_candles(self.tmp.name)


class TestSignalLogic(unittest.TestCase):
    def test_uptrend_yields_long(self):
        # Strong, steady uptrend: close ends above a rising SMA50.
        prices = [100 + 0.5 * i for i in range(80)]
        candles = mk_candles(prices)
        signals = generate_signals(candles)
        self.assertEqual(signals[-1], "LONG")

    def test_downtrend_yields_short(self):
        prices = [200 - 0.5 * i for i in range(80)]
        candles = mk_candles(prices)
        signals = generate_signals(candles)
        self.assertEqual(signals[-1], "SHORT")

    def test_flat_price_yields_flat(self):
        prices = [100.0] * 80
        candles = mk_candles(prices)
        signals = generate_signals(candles)
        self.assertEqual(signals[-1], "FLAT")

    def test_warmup_days_are_always_flat(self):
        prices = [100 + 0.5 * i for i in range(80)]
        candles = mk_candles(prices)
        signals = generate_signals(candles)
        self.assertTrue(all(s == "FLAT" for s in signals[:WARMUP]))

    def test_matches_brute_force_formula(self):
        import random
        rnd = random.Random(42)
        prices = [100.0]
        for _ in range(119):
            prices.append(prices[-1] * (1 + rnd.uniform(-0.01, 0.01)))
        candles = mk_candles(prices)
        signals = generate_signals(candles)
        closes = [c.c for c in candles]
        for i in range(WARMUP, len(closes)):
            sma_now = sum(closes[i - 49:i + 1]) / 50
            sma_prev = sum(closes[i - 10 - 49:i - 10 + 1]) / 50
            if closes[i] > sma_now and sma_now > sma_prev:
                expected = "LONG"
            elif closes[i] < sma_now and sma_now < sma_prev:
                expected = "SHORT"
            else:
                expected = "FLAT"
            self.assertEqual(signals[i], expected, f"mismatch at index {i}")


class TestCausality(unittest.TestCase):
    def test_future_data_cannot_change_past_signals_or_trades(self):
        import random
        rnd = random.Random(7)
        shared_prices = [100.0]
        for _ in range(99):
            shared_prices.append(shared_prices[-1] * (1 + rnd.uniform(-0.01, 0.012)))

        tail_a = [p * 1.0 for p in shared_prices[-1:]]
        tail_b = list(tail_a)
        divergent_a = shared_prices + [shared_prices[-1] * (1 + 0.02 * i) for i in range(1, 21)]
        divergent_b = shared_prices + [shared_prices[-1] * (1 - 0.03 * i) for i in range(1, 21)]

        candles_a = mk_candles(divergent_a)
        candles_b = mk_candles(divergent_b)

        signals_a = generate_signals(candles_a)
        signals_b = generate_signals(candles_b)
        cutoff = len(shared_prices)
        self.assertEqual(signals_a[:cutoff], signals_b[:cutoff])

        result_a = simulate(candles_a, signals_a)
        result_b = simulate(candles_b, signals_b)
        trades_a_early = [t for t in result_a["trades"] if t.entry_idx < cutoff]
        trades_b_early = [t for t in result_b["trades"] if t.entry_idx < cutoff]
        self.assertEqual(len(trades_a_early), len(trades_b_early))
        for ta, tb in zip(trades_a_early, trades_b_early):
            self.assertEqual(ta.side, tb.side)
            self.assertEqual(ta.entry_idx, tb.entry_idx)
            self.assertAlmostEqual(ta.entry_price, tb.entry_price)


class TestStopsAndGaps(unittest.TestCase):
    def test_intrabar_stop_fires_before_favorable_close(self):
        # Day0: basis. Day1 (open=100): entry day. Day2: the signal still
        # wants LONG (no exit/flip at the open), opens flat, dips to the
        # stop intrabar, then recovers to a much higher close. The stop
        # must still fire even though the close ends up favorable.
        candles = mk_candles([100] * 3)
        candles[2] = Candle(candles[2].ts, 100.0, 130.0, 95.0, 125.0)  # low pierces stop
        signals = ["LONG", "LONG", "LONG"]
        result = simulate(candles, signals)
        self.assertEqual(len(result["trades"]), 1)
        trade = result["trades"][0]
        self.assertEqual(trade.reason, "stop_intrabar")
        expected_stop = 100.0 * (1 - STOP_PRICE_FRACTION)
        self.assertAlmostEqual(trade.exit_price, expected_stop)

    def test_signal_exit_at_open_preempts_a_later_lower_low(self):
        # Day1 (open=100): enter LONG, stop ~98. Day2: the prior-day signal
        # says FLAT, so the position must be closed at day2's OPEN before
        # today's low/high is ever consulted -- even though day2's low
        # (90) would also have pierced the stop. The exit must be the
        # signal flip at the open, never a same-day stop at a lower price.
        candles = mk_candles([100] * 3)
        candles[2] = Candle(candles[2].ts, 100.0, 105.0, 90.0, 102.0)
        signals = ["LONG", "FLAT", "FLAT"]
        result = simulate(candles, signals)
        self.assertEqual(len(result["trades"]), 1)
        trade = result["trades"][0]
        self.assertEqual(trade.reason, "signal_flip")
        self.assertAlmostEqual(trade.exit_price, 100.0)

    def test_gap_stop_suppresses_same_direction_reentry_same_day(self):
        # Day1 (open=100): enter LONG, stop=98. Day2: the signal still
        # wants LONG, but the open itself (90) has already gapped through
        # the stop -- the carried position is stopped out at that open and
        # must NOT be immediately re-opened LONG the same day using
        # information (today's low/high) that hasn't happened yet relative
        # to the open. Day3: the signal still wants LONG and there was no
        # gap this time, so entry resumes normally.
        candles = mk_candles([100.0, 100.0, 90.0, 95.0])
        candles[2] = Candle(candles[2].ts, 90.0, 92.0, 88.0, 91.0)
        candles[3] = Candle(candles[3].ts, 95.0, 96.0, 94.0, 95.0)
        signals = ["LONG", "LONG", "LONG", "LONG"]
        result = simulate(candles, signals)
        entries_by_idx = {t.entry_idx: t for t in result["trades"]}
        self.assertNotIn(2, entries_by_idx, "must not re-enter the same day it gap-stopped")
        gap_trade = next(t for t in result["trades"] if t.reason == "stop_gap")
        self.assertEqual(gap_trade.exit_idx, 2)
        self.assertAlmostEqual(gap_trade.exit_price, 90.0)
        self.assertIn(3, entries_by_idx, "entry should resume the next day with no gap")
        self.assertAlmostEqual(entries_by_idx[3].entry_price, 95.0)

    def test_gap_stop_does_not_suppress_opposite_direction_reversal(self):
        # Day1: enter LONG at 100, stop=98. Day2: the open gaps through the
        # LONG stop (90) *and* the signal now wants SHORT -- the gap-stop
        # only suppresses re-entry in the SAME direction, so the reversal
        # into SHORT at that same open must still happen.
        candles = mk_candles([100.0, 100.0, 90.0])
        candles[2] = Candle(candles[2].ts, 90.0, 92.0, 88.0, 91.0)
        signals = ["LONG", "SHORT", "SHORT"]
        result = simulate(candles, signals)
        gap_trade = next(t for t in result["trades"] if t.reason == "stop_gap")
        self.assertEqual(gap_trade.exit_idx, 2)
        short_trade = next(t for t in result["trades"] if t.side == "SHORT")
        self.assertEqual(short_trade.entry_idx, 2)
        self.assertAlmostEqual(short_trade.entry_price, 90.0)

    def test_intraday_stop_also_checked_for_a_position_opened_today(self):
        # Day1: enter LONG at 110. Day2: signal flips to SHORT at the open
        # (120, no gap through the LONG stop), and *that same day* the high
        # (130) pierces the brand-new SHORT's stop (122.4) intrabar. The
        # single intraday stop check must apply to the freshly-opened
        # position too, closing it the same day it was opened.
        candles = mk_candles([100.0, 110.0, 120.0])
        candles[2] = Candle(candles[2].ts, 120.0, 130.0, 115.0, 122.0)
        signals = ["LONG", "SHORT", "SHORT"]
        result = simulate(candles, signals)
        long_trade = next(t for t in result["trades"] if t.side == "LONG")
        short_trade = next(t for t in result["trades"] if t.side == "SHORT")
        self.assertEqual(long_trade.reason, "signal_flip")
        self.assertAlmostEqual(long_trade.exit_price, 120.0)
        self.assertEqual(short_trade.entry_idx, 2)
        self.assertEqual(short_trade.exit_idx, 2)
        self.assertEqual(short_trade.reason, "stop_intrabar")
        self.assertAlmostEqual(short_trade.exit_price, 120.0 * (1 + STOP_PRICE_FRACTION))

    def test_gap_down_fills_at_worse_open_not_stop_price(self):
        candles = mk_candles([100] * 3)
        gapped_open = 80.0  # well below the 2% stop of 98
        candles[2] = Candle(candles[2].ts, gapped_open, 85.0, 78.0, 82.0)
        signals = ["LONG", "FLAT", "FLAT"]
        result = simulate(candles, signals)
        trade = result["trades"][0]
        self.assertEqual(trade.reason, "stop_gap")
        self.assertAlmostEqual(trade.exit_price, gapped_open)

    def test_short_gap_up_fills_at_worse_open(self):
        candles = mk_candles([100] * 3)
        gapped_open = 120.0  # above the 2% stop of 102
        candles[2] = Candle(candles[2].ts, gapped_open, 125.0, 118.0, 122.0)
        signals = ["SHORT", "FLAT", "FLAT"]
        result = simulate(candles, signals)
        trade = result["trades"][0]
        self.assertEqual(trade.reason, "stop_gap")
        self.assertAlmostEqual(trade.exit_price, gapped_open)

    def test_no_stop_when_price_stays_within_band(self):
        candles = mk_candles([100] * 3)
        signals = ["LONG", "LONG", "LONG"]
        result = simulate(candles, signals)
        # Only the forced final close should appear; no stop-outs.
        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(result["trades"][0].reason, "final_close")


class TestCosts(unittest.TestCase):
    def test_single_trade_cost_accounting(self):
        candles = mk_candles([100, 110, 115])
        signals = ["LONG", "LONG", "FLAT"]
        result = simulate(candles, signals)
        trade = result["trades"][0]
        entry_price, exit_price = 110.0, 115.0
        qty = (TARGET_FRACTION * STARTING_EQUITY) / entry_price
        entry_cost = qty * entry_price * COST_RATE
        exit_cost = qty * exit_price * COST_RATE
        gross = qty * (exit_price - entry_price)
        expected_pnl = gross - entry_cost - exit_cost
        self.assertAlmostEqual(trade.pnl, expected_pnl)
        self.assertAlmostEqual(result["final_equity"], STARTING_EQUITY + expected_pnl)

    def test_reversal_pays_costs_on_both_legs(self):
        # Day1 open: enter LONG. Day2 open: flip to SHORT (close + reopen).
        candles = mk_candles([100, 110, 120])
        signals = ["LONG", "SHORT", "SHORT"]
        result = simulate(candles, signals)
        reasons = [t.reason for t in result["trades"]]
        self.assertIn("signal_flip", reasons)
        long_trade = next(t for t in result["trades"] if t.side == "LONG")
        short_trade = next(t for t in result["trades"] if t.side == "SHORT")
        self.assertEqual(long_trade.exit_price, 120.0)   # day2 open
        self.assertEqual(short_trade.entry_price, 120.0)  # day2 open, same bar
        # Four cost legs total were paid: long entry/exit, short entry/exit.
        self.assertGreater(long_trade.entry_cost, 0)
        self.assertGreater(short_trade.entry_cost, 0)

    def test_doubling_cost_rate_reduces_pnl_of_a_losing_or_any_trade_series(self):
        candles = mk_candles([100, 110, 90, 130])
        signals = ["LONG", "LONG", "LONG", "FLAT"]
        normal = simulate(candles, signals, cost_rate=COST_RATE)
        stressed = simulate(candles, signals, cost_rate=COST_RATE * 2)
        self.assertLess(stressed["final_equity"], normal["final_equity"])


class TestShortAccounting(unittest.TestCase):
    def test_short_profits_when_price_falls(self):
        candles = mk_candles([100, 100, 80])
        signals = ["SHORT", "SHORT", "FLAT"]
        result = simulate(candles, signals)
        trade = result["trades"][0]
        self.assertEqual(trade.side, "SHORT")
        self.assertGreater(trade.pnl, 0)
        qty = (TARGET_FRACTION * STARTING_EQUITY) / 100.0
        self.assertAlmostEqual(trade.qty, qty)
        gross = qty * (100.0 - 80.0)
        self.assertLess(trade.pnl, gross)  # costs reduce the gross gain

    def test_short_loses_when_price_rises(self):
        candles = mk_candles([100, 100, 103])
        signals = ["SHORT", "SHORT", "FLAT"]
        result = simulate(candles, signals)
        trade = result["trades"][0]
        self.assertLess(trade.pnl, 0)


class TestStatsHelpers(unittest.TestCase):
    def test_max_drawdown_basic(self):
        curve = [(1, 100), (2, 110), (3, 90), (4, 95), (5, 120)]
        self.assertAlmostEqual(max_drawdown(curve), (110 - 90) / 110)

    def test_max_drawdown_no_drawdown(self):
        curve = [(1, 100), (2, 105), (3, 110)]
        self.assertEqual(max_drawdown(curve), 0.0)

    def test_buy_hold_return(self):
        candles = mk_candles([100, 105, 90, 120])
        expected = (120.0 - 100.0) / 100.0
        self.assertAlmostEqual(buy_hold_return(candles), expected)

    def test_buy_hold_return_honors_start_idx(self):
        # Benchmark must be able to start later than candle 0 so it can be
        # aligned with the strategy's first executable open after warmup.
        candles = mk_candles([100, 105, 90, 120])
        expected = (120.0 - 90.0) / 90.0
        self.assertAlmostEqual(buy_hold_return(candles, start_idx=2), expected)

    def test_split_by_year_boundaries(self):
        dec31 = int(datetime(2022, 12, 31, tzinfo=timezone.utc).timestamp() * 1000)
        jan1 = dec31 + DAY_MS
        candles = [Candle(dec31, 1, 1, 1, 1), Candle(jan1, 1, 1, 1, 1)]
        curve = [(dec31, 10500.0), (jan1, 10800.0)]
        by_year = split_by_year(candles, curve, 10000.0)
        self.assertEqual(set(by_year), {2022, 2023})
        self.assertAlmostEqual(by_year[2022]["end_equity"], 10500.0)
        self.assertAlmostEqual(by_year[2023]["start_equity"], 10500.0)
        self.assertAlmostEqual(by_year[2023]["end_equity"], 10800.0)
        # This tiny 2-point curve never reaches past the WARMUP index, so
        # neither year has any actually-eligible (post-warmup) day.
        self.assertEqual(by_year[2022]["eligible_days"], 0)
        self.assertEqual(by_year[2023]["eligible_days"], 0)

    def test_split_by_year_eligible_days_excludes_warmup(self):
        # A year dominated by the warmup window must not report a
        # "trading_days" count that implies the strategy could trade on
        # all of those calendar days. Build a dataset where year 2020 is
        # entirely warmup except for exactly ONE genuinely eligible day
        # (the first day signals[] could ever produce a real decision,
        # acted at candles[WARMUP + 1]'s open).
        start = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        n_candles = WARMUP + 2  # indices 0..WARMUP+1, all within year 2020
        candles = [Candle(start + i * DAY_MS, 100, 101, 99, 100) for i in range(n_candles)]
        # equity_curve mirrors simulate()'s convention: one point per
        # candle index 1..n_candles-1, i.e. WARMUP+1 points total.
        curve = [(candles[i].ts, 10000.0) for i in range(1, n_candles)]
        self.assertEqual(len(curve), WARMUP + 1)
        by_year = split_by_year(candles, curve, 10000.0)
        self.assertEqual(set(by_year), {2020})
        self.assertEqual(by_year[2020]["trading_days"], WARMUP + 1)
        self.assertEqual(by_year[2020]["eligible_days"], 1)


class TestReportAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        self.tmp.close()
        import random
        rnd = random.Random(99)
        prices = [100.0]
        for _ in range(399):
            prices.append(max(1.0, prices[-1] * (1 + rnd.uniform(-0.015, 0.016))))
        self.candles_rows = []
        for i, p in enumerate(prices):
            ts = BASE_TS + i * DAY_MS
            o = c = p
            h, l = p * 1.01, p * 0.99
            self.candles_rows.append([ts, o, h, l, c])
        write_csv(self.tmp.name, self.candles_rows)

    def test_build_report_too_short_series_rejected(self):
        short_tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        short_tmp.close()
        write_csv(short_tmp.name, [[BASE_TS + i * DAY_MS, 100, 101, 99, 100] for i in range(10)])
        with self.assertRaises(InputError):
            build_report(short_tmp.name)

    def test_build_report_has_required_fields(self):
        report = build_report(self.tmp.name)
        self.assertIn(report["next_target"], ("LONG", "SHORT", "FLAT"))
        for key in ("long_net_pnl", "short_net_pnl", "long_trades", "short_trades",
                    "final_equity", "return_pct", "max_drawdown_pct"):
            self.assertIn(key, report["base"])
            self.assertIn(key, report["stress_double_costs"])
        self.assertIn("hold_benchmark_return_pct", report)
        self.assertIn("hold_benchmark_start_ts", report)
        self.assertIn("hold_benchmark_note", report)
        self.assertIsInstance(report["by_year"], dict)

    def test_benchmark_starts_at_first_executable_open_after_warmup(self):
        report = build_report(self.tmp.name)
        self.assertEqual(report["hold_benchmark_start_ts"], self.candles_rows[WARMUP + 1][0])
        expected = (self.candles_rows[-1][4] - self.candles_rows[WARMUP + 1][1]) \
            / self.candles_rows[WARMUP + 1][1]
        self.assertAlmostEqual(report["hold_benchmark_return_pct"] / 100.0, expected)

    def test_stress_case_never_beats_base_case_when_trades_exist(self):
        report = build_report(self.tmp.name)
        if report["base"]["total_trades"] > 0:
            self.assertLessEqual(
                report["stress_double_costs"]["final_equity"],
                report["base"]["final_equity"],
            )

    def test_cli_wrong_arg_count(self):
        self.assertEqual(main([]), 2)
        self.assertEqual(main(["a", "b"]), 2)

    def test_cli_missing_file(self):
        self.assertEqual(main(["/no/such/file.csv"]), 1)

    def test_cli_invalid_input(self):
        bad = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        bad.close()
        write_csv(bad.name, [[BASE_TS, -1, 1, -1, 1]])
        self.assertEqual(main([bad.name]), 1)

    def test_cli_success_prints_report(self):
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([self.tmp.name])
        self.assertEqual(rc, 0)
        output = buf.getvalue()
        self.assertIn("Period:", output)
        self.assertIn("Next target signal", output)
        self.assertIn("Base case", output)
        self.assertIn("Stress case", output)
        self.assertIn("By calendar year", output)
        self.assertIn("Buy & hold benchmark return", output)
        self.assertIn("Note:", output)


class TestFundingSensitivity(unittest.TestCase):
    """Hypothetical ADVERSE funding-rate sensitivity bands (1bps / 3bps per 8h
    on absolute notional). These are NOT historical funding and NOT a
    strategy change -- they are a post-hoc disclosure overlay on top of the
    already-simulated (unchanged) trades/equity curve."""

    def _one_long_trade(self, entry_idx=1, exit_idx=1, entry_price=100.0, qty=50.0):
        t = Trade("LONG", entry_idx, entry_price, qty, entry_cost=0.0)
        t.exit_idx = exit_idx
        t.exit_price = entry_price
        t.reason = "final_close"
        t.pnl = 0.0
        return t

    def test_zero_bps_matches_zero_scenario_exactly(self):
        # The existing no-funding ("zero scenario") base case must be
        # reproducible as rate_bps=0 with no change to final equity.
        candles = mk_candles([100.0, 100.0, 100.0])
        trades = [self._one_long_trade(1, 1)]
        equity_curve = [(candles[1].ts, 10000.0), (candles[2].ts, 10000.0)]
        result = funding_sensitivity(candles, trades, equity_curve, 10000.0, rate_bps=0)
        self.assertAlmostEqual(result["total_funding_cost"], 0.0)
        self.assertAlmostEqual(result["final_equity"], 10000.0)
        self.assertFalse(result["nonpositive_equity_hit"])

    def test_same_day_round_trip_still_billed_a_full_conservative_day(self):
        # A position opened and closed on the SAME day has no real intraday
        # timing information in daily OHLC data. The conservative assumption
        # must still charge a full day's funding periods for that partial
        # day (never zero), because that is the adverse-biased assumption.
        candles = mk_candles([100.0, 100.0, 100.0])
        trades = [self._one_long_trade(entry_idx=1, exit_idx=1, entry_price=100.0, qty=50.0)]
        equity_curve = [(candles[1].ts, 10000.0), (candles[2].ts, 10000.0)]
        result = funding_sensitivity(candles, trades, equity_curve, 10000.0, rate_bps=1)
        notional = 50.0 * 100.0
        expected = notional * (1 / 10000.0) * FUNDING_PERIODS_PER_DAY
        self.assertAlmostEqual(result["total_funding_cost"], expected)
        self.assertGreater(result["total_funding_cost"], 0.0)

    def test_multi_day_hold_bills_one_full_days_funding_per_day_held(self):
        candles = mk_candles([100.0] * 5)
        trades = [self._one_long_trade(entry_idx=1, exit_idx=3, entry_price=100.0, qty=50.0)]
        equity_curve = [(c.ts, 10000.0) for c in candles[1:]]
        result = funding_sensitivity(candles, trades, equity_curve, 10000.0, rate_bps=1)
        notional = 50.0 * 100.0
        days_held = 3 - 1 + 1  # entry day, held day, exit day
        expected = notional * (1 / 10000.0) * FUNDING_PERIODS_PER_DAY * days_held
        self.assertAlmostEqual(result["total_funding_cost"], expected)

    def test_long_and_short_both_charged_adverse_funding(self):
        # "Both directions": whether the strategy is long or short, the
        # hypothetical adverse funding assumption charges a cost (never a
        # credit) against the position, split out by side.
        candles = mk_candles([100.0, 100.0, 100.0])
        long_trade = self._one_long_trade(1, 1, 100.0, 50.0)
        short_trade = Trade("SHORT", 1, 100.0, 50.0, entry_cost=0.0)
        short_trade.exit_idx = 1
        short_trade.exit_price = 100.0
        short_trade.reason = "final_close"
        short_trade.pnl = 0.0
        equity_curve = [(candles[1].ts, 10000.0), (candles[2].ts, 10000.0)]
        result = funding_sensitivity(
            candles, [long_trade, short_trade], equity_curve, 10000.0, rate_bps=3
        )
        self.assertGreater(result["long_funding_cost"], 0.0)
        self.assertGreater(result["short_funding_cost"], 0.0)
        self.assertAlmostEqual(
            result["total_funding_cost"],
            result["long_funding_cost"] + result["short_funding_cost"],
        )

    def test_higher_bps_band_costs_more_than_lower_band(self):
        candles = mk_candles([100.0] * 5)
        trades = [self._one_long_trade(1, 3, 100.0, 50.0)]
        equity_curve = [(c.ts, 10000.0) for c in candles[1:]]
        r1 = funding_sensitivity(candles, trades, equity_curve, 10000.0, rate_bps=1)
        r3 = funding_sensitivity(candles, trades, equity_curve, 10000.0, rate_bps=3)
        self.assertLess(r1["total_funding_cost"], r3["total_funding_cost"])
        self.assertGreater(r1["final_equity"], r3["final_equity"])

    def test_cost_is_not_double_counted_per_trade(self):
        # Two sequential (non-overlapping) trades covering disjoint day
        # ranges must sum to the per-trade costs with no overlap/duplication.
        candles = mk_candles([100.0] * 6)
        t1 = self._one_long_trade(1, 2, 100.0, 50.0)
        t2 = Trade("SHORT", 3, 100.0, 40.0, entry_cost=0.0)
        t2.exit_idx = 4
        t2.exit_price = 100.0
        t2.reason = "final_close"
        t2.pnl = 0.0
        equity_curve = [(c.ts, 10000.0) for c in candles[1:]]
        result = funding_sensitivity(candles, [t1, t2], equity_curve, 10000.0, rate_bps=1)
        rate_per_period = 1 / 10000.0
        expected_t1 = 50.0 * 100.0 * rate_per_period * FUNDING_PERIODS_PER_DAY * 2
        expected_t2 = 40.0 * 100.0 * rate_per_period * FUNDING_PERIODS_PER_DAY * 2
        self.assertAlmostEqual(result["total_funding_cost"], expected_t1 + expected_t2)

    def test_guards_nonpositive_equity_without_crashing(self):
        # A deliberately huge synthetic rate must never raise or produce a
        # negative/zero equity value silently -- it must be flagged and
        # floored, not treated as a real blown account from real funding.
        candles = mk_candles([100.0] * 3)
        huge_trade = self._one_long_trade(1, 1, 100.0, 1_000_000.0)
        equity_curve = [(candles[1].ts, 100.0), (candles[2].ts, 100.0)]
        result = funding_sensitivity(candles, [huge_trade], equity_curve, 100.0, rate_bps=3)
        self.assertTrue(result["nonpositive_equity_hit"])
        self.assertGreaterEqual(result["final_equity"], 0.0)
        self.assertIsNotNone(result["nonpositive_equity_idx"])

    def test_max_drawdown_computed_on_funding_adjusted_curve(self):
        candles = mk_candles([100.0] * 5)
        trades = [self._one_long_trade(1, 3, 100.0, 50.0)]
        equity_curve = [(c.ts, 10000.0) for c in candles[1:]]
        r0 = funding_sensitivity(candles, trades, equity_curve, 10000.0, rate_bps=0)
        r3 = funding_sensitivity(candles, trades, equity_curve, 10000.0, rate_bps=3)
        self.assertGreaterEqual(r3["max_drawdown_pct"], r0["max_drawdown_pct"])


class TestFundingSensitivityReport(unittest.TestCase):
    """build_report()-level checks: the funding bands must be additive to
    the existing report shape, with the zero scenario fully preserved."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        self.tmp.close()
        import random
        rnd = random.Random(99)
        prices = [100.0]
        for _ in range(399):
            prices.append(max(1.0, prices[-1] * (1 + rnd.uniform(-0.015, 0.016))))
        rows = []
        for i, p in enumerate(prices):
            ts = BASE_TS + i * DAY_MS
            o = c = p
            h, l = p * 1.01, p * 0.99
            rows.append([ts, o, h, l, c])
        write_csv(self.tmp.name, rows)

    def test_report_includes_labelled_funding_sensitivity_bands(self):
        report = build_report(self.tmp.name)
        self.assertIn("funding_sensitivity", report)
        bands = report["funding_sensitivity"]
        self.assertEqual(set(bands), set(FUNDING_SENSITIVITY_BPS))
        for bps in FUNDING_SENSITIVITY_BPS:
            band = bands[bps]
            for key in ("long_funding_cost", "short_funding_cost",
                        "total_funding_cost", "final_equity", "return_pct",
                        "max_drawdown_pct", "nonpositive_equity_hit"):
                self.assertIn(key, band)
        self.assertIn("funding_sensitivity_note", report)
        note = report["funding_sensitivity_note"].lower()
        self.assertIn("hypothetical", note)
        self.assertIn("8h", note)
        self.assertIn("not", note)  # "not a historical claim" style disclosure

    def test_report_zero_scenario_preserved_alongside_bands(self):
        # The original no-funding base case must remain byte-for-byte the
        # same key/shape as before -- the funding bands are additive only.
        report = build_report(self.tmp.name)
        for key in ("long_net_pnl", "short_net_pnl", "long_trades", "short_trades",
                    "final_equity", "return_pct", "max_drawdown_pct"):
            self.assertIn(key, report["base"])

    def test_report_tracks_eligible_days_excluding_warmup(self):
        report = build_report(self.tmp.name)
        self.assertIn("eligible_days", report)
        expected = report["n_candles"] - WARMUP - 1
        self.assertEqual(report["eligible_days"], expected)
        self.assertGreater(report["eligible_days"], 0)

    def test_printed_report_discloses_funding_bands_both_directions(self):
        import contextlib
        report = build_report(self.tmp.name)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from bot.regime_paper import print_report
            print_report(report)
        output = buf.getvalue()
        self.assertIn("funding", output.lower())
        self.assertIn("hypothetical", output.lower())
        self.assertIn("1bps", output)
        self.assertIn("3bps", output)
        self.assertIn("Eligible days", output)

    def test_by_year_eligible_days_printed_explicitly(self):
        import contextlib
        report = build_report(self.tmp.name)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from bot.regime_paper import print_report
            print_report(report)
        output = buf.getvalue()
        self.assertIn("eligible_days=", output)
        for year, stats in report["by_year"].items():
            self.assertIn("eligible_days", stats)
            self.assertLessEqual(stats["eligible_days"], stats["trading_days"])


class TestInsolvency(unittest.TestCase):
    """simulate() must reject an invalid starting capital outright, and must
    permanently halt trading (never size a new position off negative/zero
    equity, never imply recovery from a blown account) once equity reaches
    zero or below -- including when the wipeout happens via a gap-stop that
    is immediately followed by a same-day signal reversal."""

    def test_rejects_nonpositive_starting_equity(self):
        candles = mk_candles([100.0, 100.0, 100.0])
        signals = ["FLAT", "FLAT", "FLAT"]
        for bad in (0.0, -1.0, -10_000.0):
            with self.assertRaises(InputError):
                simulate(candles, signals, starting_equity=bad)

    def test_rejects_non_finite_starting_equity(self):
        candles = mk_candles([100.0, 100.0, 100.0])
        signals = ["FLAT", "FLAT", "FLAT"]
        for bad in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(InputError):
                simulate(candles, signals, starting_equity=bad)

    def test_gap_wipeout_then_reversal_halts_trading_permanently(self):
        # Day1 (open=100): enter SHORT, notional = 0.5*equity, stop ~102.
        # Day2: the open gaps massively against the SHORT (1000, a 10x
        # move) -- the gap-stop closes it at that catastrophic open, losing
        # far more than the account has and driving equity deeply negative
        # under the old (buggy) accounting. The signal on day2 also wants a
        # reversal to LONG. The fixed behavior must: (a) never size that
        # reversal off a negative/zero equity figure (no negative qty),
        # (b) declare insolvency and halt permanently, (c) never show any
        # later "recovery" even if day3's price would otherwise look
        # favorable for a hypothetical new position.
        candles = mk_candles([100.0, 100.0, 1000.0, 50.0])
        candles[2] = Candle(candles[2].ts, 1000.0, 1050.0, 950.0, 1000.0)
        candles[3] = Candle(candles[3].ts, 50.0, 60.0, 40.0, 50.0)
        signals = ["SHORT", "LONG", "LONG", "LONG"]
        result = simulate(candles, signals, starting_equity=1000.0)

        self.assertTrue(result["insolvent"])
        self.assertEqual(result["insolvent_idx"], 2)
        self.assertEqual(result["final_equity"], 0.0)

        # No trade anywhere has a negative quantity, and nothing was opened
        # on or after the insolvency day.
        for t in result["trades"]:
            self.assertGreaterEqual(t.qty, 0.0)
            self.assertLess(t.entry_idx, 2)

        # The gap-stop that caused the wipeout is recorded...
        gap_trade = next(t for t in result["trades"] if t.reason == "stop_gap")
        self.assertEqual(gap_trade.exit_idx, 2)
        # ...but the reversal to LONG that the signal demanded on that same
        # day must NOT have happened.
        self.assertFalse(any(t.side == "LONG" for t in result["trades"]))

        # Equity never recovers after insolvency, no matter what the price
        # does afterwards (day3 looks "fine" in isolation but must still
        # read as 0.0 floored, not a resurrected account).
        for ts, eq in result["equity_curve"][1:]:
            self.assertEqual(eq, 0.0)

    def test_cost_driven_wipeout_halts_trading_permanently(self):
        # Insolvency detection must not be special-cased to the gap-stop
        # close path -- any close reason (here: a signal-flip close, paid
        # at an extreme/stress cost rate) that drives realized equity to
        # zero or below must latch the same permanent halt.
        candles = mk_candles([100.0, 100.0, 100.0])
        signals = ["SHORT", "LONG", "LONG"]
        result = simulate(candles, signals, cost_rate=1.5, starting_equity=1000.0)
        self.assertTrue(result["insolvent"])
        self.assertEqual(result["final_equity"], 0.0)
        for t in result["trades"]:
            self.assertGreaterEqual(t.qty, 0.0)
        # The reversal to LONG must not have opened a new position on a
        # dead account, even though the signal demanded it.
        self.assertFalse(any(t.side == "LONG" for t in result["trades"]))

    def test_solvent_runs_are_unaffected(self):
        # Baseline, non-wipeout behavior must be completely unchanged: not
        # insolvent, and results identical to a normal run.
        candles = mk_candles([100, 110, 115])
        signals = ["LONG", "LONG", "FLAT"]
        result = simulate(candles, signals)
        self.assertFalse(result["insolvent"])
        self.assertIsNone(result["insolvent_idx"])
        self.assertGreater(result["final_equity"], 0.0)

    def test_report_discloses_insolvency_when_it_occurs(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        tmp.close()
        import random
        rnd = random.Random(1234)
        prices = [100.0]
        for _ in range(79):
            prices.append(prices[-1] * (1 + rnd.uniform(-0.01, 0.01)))
        rows = []
        for i, p in enumerate(prices):
            ts = BASE_TS + i * DAY_MS
            rows.append([ts, p, p * 1.01, p * 0.99, p])
        write_csv(tmp.name, rows)
        report = build_report(tmp.name)
        self.assertIn("insolvent", report["base"])
        self.assertIn("insolvent_idx", report["base"])
        # Whatever the outcome, the field must always be present/boolean so
        # a caller/report can disclose solvency status unconditionally.
        self.assertIsInstance(report["base"]["insolvent"], bool)


if __name__ == "__main__":
    unittest.main()
