from __future__ import annotations

from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bot.run_monitor import BOTS, RunMonitor, check_futures_db, check_stale, main


NOW = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)


def _make_futures_db(path: Path, halted: str | None = None,
                     settling_closed_at: str | None = "__unset__") -> None:
    """Build/overwrite a minimal futures-trader state DB for tests.

    `settling_closed_at` distinguishes "no SETTLING row at all" (default,
    the sentinel "__unset__") from "a SETTLING row with this closed_at"
    (including None, to model a NULL column value).
    """
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS positions (id INTEGER PRIMARY KEY, state TEXT NOT NULL, "
                   "closed_at TEXT)")
        db.execute("DELETE FROM meta WHERE key='halted'")
        db.execute("DELETE FROM positions WHERE state='SETTLING'")
        if halted is not None:
            db.execute("INSERT INTO meta(key, value) VALUES('halted', ?)", (halted,))
        if settling_closed_at != "__unset__":
            db.execute("INSERT INTO positions(state, closed_at) VALUES('SETTLING', ?)", (settling_closed_at,))
        db.commit()


def _ok_sender(log: list[str]):
    """A `send_text`-contract-accurate sender: records the text and returns
    True (confirmed delivery), never raises."""
    def send(text: str) -> bool:
        log.append(text)
        return True
    return send


def _flaky_sender(log: list[str], fail_times: int):
    """Fails the first `fail_times` attempts (returns False, per the real
    send_text contract — it never raises), then succeeds and records it."""
    calls = {"n": 0}

    def send(text: str) -> bool:
        calls["n"] += 1
        if calls["n"] <= fail_times:
            return False
        log.append(text)
        return True
    return send


def _always_fail_sender(log: list[str]):
    """Models a total transport outage: every attempt returns False (the
    real send_text contract — never raises, never confirms) and nothing is
    ever appended to `log`."""
    def send(text: str) -> bool:
        return False
    return send


class RunMonitorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.monitor = RunMonitor(Path(temp.name) / "m.sqlite3")

    def test_third_consecutive_failure_alerts_once_then_recovery(self):
        self.assertIsNone(self.monitor.record("demo-trader", True, NOW))
        self.assertIsNone(self.monitor.record("demo-trader", False, NOW, "e1"))
        self.assertIsNone(self.monitor.record("demo-trader", False, NOW, "e2"))
        alert = self.monitor.record("demo-trader", False, NOW, "Неверное время запроса")
        self.assertIn("3 неудачных запусков", alert)
        self.assertIn("Неверное время", alert)
        self.assertIsNone(self.monitor.record("demo-trader", False, NOW, "e4"))
        self.assertIn("снова работает", self.monitor.record("demo-trader", True, NOW))
        self.assertIsNone(self.monitor.record("demo-trader", True, NOW))

    def test_success_resets_the_failure_count(self):
        for _ in range(2):
            self.monitor.record("demo-trend", False, NOW, "x")
        self.monitor.record("demo-trend", True, NOW)
        for _ in range(2):
            self.assertIsNone(self.monitor.record("demo-trend", False, NOW, "x"))

    def test_stale_bot_alerts_once_only_when_timer_enabled(self):
        self.monitor.record("demo-trader", True, NOW)
        self.monitor.record("demo-trend", True, NOW)
        later = NOW + timedelta(hours=1)
        sent: list[str] = []
        enabled = lambda timer: timer == "okx-demo-trader.timer"
        messages, problems = check_stale(self.monitor, later, _ok_sender(sent), enabled)
        self.assertEqual(len(messages), 1)
        self.assertEqual(len(problems), 1)
        self.assertIn("EMA Demo-трейдер", sent[0])
        deduped_messages, deduped_problems = check_stale(self.monitor, later, _ok_sender(sent), enabled)
        self.assertEqual(deduped_messages, [])  # no repeat Telegram alert
        self.assertEqual(len(deduped_problems), 1)  # still stale: must not look healthy
        self.assertIn("снова работает", self.monitor.record("demo-trader", True, later))

    def test_never_seen_bot_starts_the_clock_instead_of_alerting(self):
        first_messages, first_problems = check_stale(self.monitor, NOW, None, lambda _t: True)
        self.assertEqual(first_messages, [])
        self.assertEqual(first_problems, [])
        later_messages, later_problems = check_stale(
            self.monitor, NOW + timedelta(hours=4), None, lambda _t: True)
        self.assertEqual(len(later_messages), len(BOTS))
        self.assertEqual(len(later_problems), len(BOTS))

    def test_stale_alert_retries_failed_delivery_until_it_succeeds(self):
        self.monitor.record("demo-trader", True, NOW)
        later = NOW + timedelta(hours=1)
        sent: list[str] = []
        messages, problems = check_stale(self.monitor, later, _flaky_sender(sent, fail_times=2), lambda _t: True)
        self.assertEqual(len(messages), 1)
        self.assertEqual(len(problems), 1)
        self.assertEqual(len(sent), 1, "delivery must succeed after retrying, not be dropped")

    def test_stale_alert_survives_total_outage_then_dedups_once_delivered(self):
        """Same bug as the futures-DB alert, on the staleness path: an
        outage must never mark `stale_alerted`, or the "no successful run"
        alarm goes silent forever even though nobody ever got it."""
        self.monitor.record("demo-trader", True, NOW)
        later = NOW + timedelta(hours=1)
        sent: list[str] = []
        enabled = lambda timer: timer == "okx-demo-trader.timer"
        for _ in range(3):  # several monitor cycles with a dead transport
            messages, problems = check_stale(self.monitor, later, _always_fail_sender(sent), enabled)
            self.assertEqual(len(messages), 1, "must keep reporting while the outage persists")
            self.assertEqual(len(problems), 1, "ongoing problem must be reported during the outage too")
        self.assertEqual(sent, [], "nothing was ever confirmed delivered during the outage")

        # Transport recovers: must deliver and persist dedup now.
        messages, problems = check_stale(self.monitor, later, _ok_sender(sent), enabled)
        self.assertEqual(len(messages), 1)
        self.assertEqual(len(problems), 1)
        self.assertEqual(len(sent), 1)

        # Dedup now applies.
        messages, problems = check_stale(self.monitor, later, _ok_sender(sent), enabled)
        self.assertEqual(messages, [])
        self.assertEqual(len(problems), 1, "no repeat Telegram alert, but still stale and must not look healthy")
        self.assertEqual(len(sent), 1, "no repeat alert now that delivery was confirmed")

    def test_stale_alert_absent_sender_reports_locally_without_false_success(self):
        self.monitor.record("demo-trader", True, NOW)
        later = NOW + timedelta(hours=1)
        enabled = lambda timer: timer == "okx-demo-trader.timer"
        for _ in range(3):
            messages, problems = check_stale(self.monitor, later, None, enabled)
            self.assertEqual(len(messages), 1)
            self.assertEqual(len(problems), 1)

    def test_futures_db_missing_alerts_once_and_creates_nothing(self):
        missing = Path(self.monitor.path).parent / "does-not-exist.sqlite3"
        sent: list[str] = []
        messages, problem = check_futures_db(self.monitor, NOW, _ok_sender(sent), missing)
        self.assertEqual(len(messages), 1)
        self.assertIn("не найден", messages[0])
        self.assertIsNotNone(problem)
        self.assertFalse(missing.exists(), "a missing futures DB must never be created by the monitor")
        self.assertEqual(sent, ["OKX Demo: " + messages[0]])
        deduped_messages, deduped_problem = check_futures_db(self.monitor, NOW, _ok_sender(sent), missing)
        self.assertEqual(deduped_messages, [])  # deduped: no new Telegram alert
        self.assertIsNotNone(deduped_problem)  # but still reported as a current problem

    def test_futures_db_unreadable_alerts(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        bad = Path(temp.name) / "corrupt.sqlite3"
        bad.write_bytes(b"not a sqlite file at all")
        messages, problem = check_futures_db(self.monitor, NOW, None, bad)
        self.assertEqual(len(messages), 1)
        self.assertIn("недоступен", messages[0])
        self.assertIsNotNone(problem)

    def test_futures_db_halted_alerts_then_recovers(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, halted="BOOK_STOP floor breached")
        sent: list[str] = []
        messages, problem = check_futures_db(self.monitor, NOW, _ok_sender(sent), db_path)
        self.assertEqual(len(messages), 1)
        self.assertIn("HALTED", messages[0])
        self.assertIsNotNone(problem)
        # The raw halt reason may contain secrets and must never leave the
        # trading DB: neither the alert nor the problem summary carries it.
        self.assertNotIn("BOOK_STOP", messages[0])
        self.assertNotIn("BOOK_STOP", problem)
        # No operational "/futures-resume" advice from the monitor either.
        self.assertNotIn("/futures-resume", messages[0])
        self.assertNotIn("/futures-resume", problem)

        deduped_messages, deduped_problem = check_futures_db(self.monitor, NOW, _ok_sender(sent), db_path)
        self.assertEqual(deduped_messages, [])  # no repeat Telegram alert
        self.assertIsNotNone(deduped_problem)  # still halted: must not look healthy

        _make_futures_db(db_path, halted=None)
        recovered_messages, recovered_problem = check_futures_db(self.monitor, NOW, _ok_sender(sent), db_path)
        self.assertEqual(len(recovered_messages), 1)
        self.assertIn("снова в норме", recovered_messages[0])
        self.assertIsNone(recovered_problem)

    def test_futures_db_halt_alert_retries_failed_delivery(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, halted="x")
        sent: list[str] = []
        messages, _problem = check_futures_db(self.monitor, NOW, _flaky_sender(sent, fail_times=2), db_path)
        self.assertEqual(len(messages), 1)
        self.assertEqual(len(sent), 1, "delivery must be retried and eventually recorded as sent")

    def test_futures_db_halt_survives_total_outage_then_dedups_once_delivered(self):
        """A delivery outage (every attempt fails) must never mark the HALTED
        alert as already sent — the next cycle(s) must keep retrying and keep
        reporting the problem locally — until delivery is actually confirmed,
        at which point (and only then) dedup kicks in."""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, halted="x")
        sent: list[str] = []
        for _ in range(3):  # several monitor cycles, all with a dead transport
            messages, problem = check_futures_db(self.monitor, NOW, _always_fail_sender(sent), db_path)
            self.assertEqual(len(messages), 1, "must keep reporting while the outage persists")
            self.assertIn("HALTED", messages[0])
            self.assertIsNotNone(problem)
        self.assertEqual(sent, [], "nothing was ever confirmed delivered during the outage")

        # Transport recovers on a following cycle: must deliver and persist dedup now.
        messages, problem = check_futures_db(self.monitor, NOW, _ok_sender(sent), db_path)
        self.assertEqual(len(messages), 1)
        self.assertEqual(len(sent), 1)

        # Dedup now applies: unchanged problem, no repeat alert.
        messages, problem = check_futures_db(self.monitor, NOW, _ok_sender(sent), db_path)
        self.assertEqual(messages, [])
        self.assertEqual(len(sent), 1, "no repeat alert now that delivery was confirmed")
        self.assertIsNotNone(problem, "still halted: must not look healthy")

    def test_futures_db_absent_sender_reports_locally_without_false_success(self):
        """No Telegram sender configured at all (e.g. no credentials) must
        never be treated as a successful send: the problem keeps being
        reported locally every cycle instead of silently deduping."""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, halted="x")
        for _ in range(3):
            messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
            self.assertEqual(len(messages), 1)
            self.assertIn("HALTED", messages[0])
            self.assertIsNotNone(problem)

    def test_futures_db_stale_settling_alerts(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        stuck_since = (NOW - timedelta(hours=1)).isoformat()  # well past the real 10-minute SETTLE_TIMEOUT
        _make_futures_db(db_path, settling_closed_at=stuck_since)
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(len(messages), 1)
        self.assertIn("SETTLING", messages[0])
        self.assertIsNotNone(problem)

    def test_futures_db_uses_the_real_ten_minute_settle_timeout_by_default(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        nine_minutes_ago = (NOW - timedelta(minutes=9)).isoformat()
        _make_futures_db(db_path, settling_closed_at=nine_minutes_ago)
        self.assertEqual(check_futures_db(self.monitor, NOW, None, db_path)[0], [])

        eleven_minutes_ago = (NOW - timedelta(minutes=11)).isoformat()
        _make_futures_db(db_path, settling_closed_at=eleven_minutes_ago)
        messages, _problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(len(messages), 1)

    def test_futures_db_null_settling_timestamp_fails_closed(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, settling_closed_at=None)
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(len(messages), 1)
        self.assertIn("SETTLING", messages[0])
        self.assertIsNotNone(problem)

    def test_futures_db_naive_settling_timestamp_fails_closed(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        naive = (NOW - timedelta(minutes=1)).replace(tzinfo=None).isoformat()
        _make_futures_db(db_path, settling_closed_at=naive)
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(len(messages), 1)
        self.assertIn("SETTLING", messages[0])
        self.assertIsNotNone(problem)

    def test_futures_db_malformed_settling_timestamp_fails_closed(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, settling_closed_at="not-a-timestamp")
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(len(messages), 1)
        self.assertIn("SETTLING", messages[0])
        self.assertIsNotNone(problem)

    def test_futures_db_future_settling_timestamp_fails_closed(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        future = (NOW + timedelta(hours=1)).isoformat()
        _make_futures_db(db_path, settling_closed_at=future)
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(len(messages), 1)
        self.assertIn("SETTLING", messages[0])
        self.assertIsNotNone(problem)

    def test_futures_db_fresh_settling_is_not_an_alarm(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, settling_closed_at=NOW.isoformat())
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(messages, [])
        self.assertIsNone(problem)

    def test_futures_db_healthy_db_is_silent(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path)
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(messages, [])
        self.assertIsNone(problem)

    def test_futures_db_no_sensitive_output(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "futures.sqlite3"
        _make_futures_db(db_path, halted="BOOK_STOP floor breached")
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertNotIn(str(db_path), messages[0])
        self.assertNotIn(temp.name, messages[0])
        self.assertNotIn(str(db_path), problem)
        self.assertNotIn(temp.name, problem)

    def test_futures_db_read_uses_a_safe_ro_uri_for_odd_paths(self):
        # Path.as_uri() percent-encodes characters like spaces and '#'; a
        # naive f"file:{path}?mode=ro" would mangle these instead.
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        odd_dir = Path(temp.name) / "weird name #1"
        odd_dir.mkdir()
        db_path = odd_dir / "futures.sqlite3"
        _make_futures_db(db_path, halted="x")
        messages, problem = check_futures_db(self.monitor, NOW, None, db_path)
        self.assertEqual(len(messages), 1)
        self.assertIn("HALTED", messages[0])
        self.assertIsNotNone(problem)


class MainIntegrationTests(unittest.TestCase):
    """Exercises the whole `main()` entry point, including the dedup/health
    interaction: a halted futures trader must never be reported as "all
    healthy" just because its Telegram alert was already sent and deduped."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.monitor_path = Path(self.temp.name) / "run_monitor.sqlite3"
        self.futures_path = Path(self.temp.name) / "futures.sqlite3"
        self.sent: list[str] = []

        class _FakeAlerter:
            def __init__(fake_self):
                pass

            def send_text(fake_self, text: str) -> bool:
                self.sent.append(text)
                return True

        self._fake_alerter_cls = _FakeAlerter

    def _seed_fresh_heartbeats(self) -> None:
        """Record a successful, just-now run for every bot so the per-bot
        staleness check stays silent — the scenario under test is a live
        process with a stuck/HALTED trade, not a crashed process."""
        monitor = RunMonitor(self.monitor_path)
        real_now = datetime.now(timezone.utc)
        for name in BOTS:
            monitor.record(name, True, real_now)

    def _run_main(self) -> tuple[int, str]:
        buf = StringIO()
        with patch("bot.run_monitor.monitor_path_from_env", return_value=self.monitor_path), \
             patch("bot.telegram_alerts.TelegramAlerter.from_env_file", return_value=self._fake_alerter_cls()), \
             patch("bot.futures_trader.futures_state_path_from_env", return_value=self.futures_path), \
             redirect_stdout(buf):
            code = main()
        return code, buf.getvalue()

    def test_fresh_heartbeat_halted_twice_then_recovers(self):
        self._seed_fresh_heartbeats()
        _make_futures_db(self.futures_path, halted="BOOK_STOP floor breached")

        code1, out1 = self._run_main()
        self.assertEqual(code1, 0)
        self.assertIn("HALTED", out1)
        self.assertNotIn("все боты работают", out1)
        self.assertEqual(len(self.sent), 1, "first halted run must alert exactly once")
        self.assertNotIn("BOOK_STOP", out1)  # raw halt reason never surfaces

        self._seed_fresh_heartbeats()
        code2, out2 = self._run_main()
        self.assertEqual(code2, 0)
        # Second run: the alert is deduped (no new Telegram message), but the
        # trader is still halted — this must never read as "all healthy".
        self.assertEqual(len(self.sent), 1, "repeat run must not re-alert")
        self.assertNotIn("все боты работают", out2)
        self.assertIn("HALTED", out2)

        self._seed_fresh_heartbeats()
        _make_futures_db(self.futures_path, halted=None)
        code3, out3 = self._run_main()
        self.assertEqual(code3, 0)
        self.assertIn("снова в норме", out3)
        self.assertEqual(len(self.sent), 2, "recovery must send exactly one more alert")

        self._seed_fresh_heartbeats()
        code4, out4 = self._run_main()
        self.assertEqual(code4, 0)
        self.assertIn("все боты работают", out4)
        self.assertEqual(len(self.sent), 2, "steady-state healthy run must not alert again")

    def _run_main_with_timers_enabled(self) -> tuple[int, str]:
        """Like `_run_main`, but also makes every systemd timer/service look
        enabled, so the staleness path (which `_run_main` never exercises)
        actually runs instead of being skipped by `_timer_enabled`."""
        enabled = subprocess.CompletedProcess(args=[], returncode=0, stdout="enabled\n", stderr="")
        buf = StringIO()
        with patch("bot.run_monitor.monitor_path_from_env", return_value=self.monitor_path), \
             patch("bot.telegram_alerts.TelegramAlerter.from_env_file", return_value=self._fake_alerter_cls()), \
             patch("bot.futures_trader.futures_state_path_from_env", return_value=self.futures_path), \
             patch("bot.run_monitor.subprocess.run", return_value=enabled), \
             redirect_stdout(buf):
            code = main()
        return code, buf.getvalue()

    def test_stale_heartbeat_alerts_once_then_still_stale_is_never_all_healthy_then_recovers(self):
        """Reproduces the exact false-green path: a successful Telegram
        delivery persists `stale_alerted`, and the *next* main() cycle, with
        the bot still stale but the futures DB healthy, must keep reporting
        the ongoing problem instead of printing "все боты работают"."""
        monitor = RunMonitor(self.monitor_path)
        fresh = datetime.now(timezone.utc)
        stale = fresh - timedelta(hours=1)  # well past demo-trader's 30-minute max age
        for name in BOTS:
            monitor.record(name, True, stale if name == "demo-trader" else fresh)
        _make_futures_db(self.futures_path)  # healthy throughout

        code1, out1 = self._run_main_with_timers_enabled()
        self.assertEqual(code1, 0)
        self.assertIn("EMA Demo-трейдер", out1)
        self.assertNotIn("все боты работают", out1)
        self.assertEqual(len(self.sent), 1, "first stale run must alert exactly once")

        # Second cycle: heartbeat untouched (still stale), futures DB still
        # healthy, and the alert was already confirmed delivered — the bug
        # being fixed printed "все боты работают" here.
        code2, out2 = self._run_main_with_timers_enabled()
        self.assertEqual(code2, 0)
        self.assertEqual(len(self.sent), 1, "repeat cycle must not re-alert")
        self.assertNotIn("все боты работают", out2)
        self.assertIn("EMA Demo-трейдер", out2)

        # Recovery: the bot runs successfully again.
        monitor.record("demo-trader", True, datetime.now(timezone.utc))
        code3, out3 = self._run_main_with_timers_enabled()
        self.assertEqual(code3, 0)
        self.assertIn("все боты работают", out3)
        self.assertEqual(len(self.sent), 1, "recovering staleness alone sends no new Telegram alert")

    def test_simultaneous_stale_heartbeat_and_halted_futures_db(self):
        """Both an independent-timer staleness problem and a halted futures
        DB problem can be true at once; both must be reported, deduped
        independently, and never collapse into "все боты работают"."""
        monitor = RunMonitor(self.monitor_path)
        fresh = datetime.now(timezone.utc)
        stale = fresh - timedelta(hours=1)  # past news-radar's 10-minute max age
        for name in BOTS:
            monitor.record(name, True, stale if name == "news-radar" else fresh)
        _make_futures_db(self.futures_path, halted="BOOK_STOP floor breached")

        code1, out1 = self._run_main_with_timers_enabled()
        self.assertEqual(code1, 0)
        self.assertIn("Новостной радар", out1)
        self.assertIn("HALTED", out1)
        self.assertNotIn("все боты работают", out1)
        self.assertEqual(len(self.sent), 2, "two distinct problems, two distinct alerts")

        code2, out2 = self._run_main_with_timers_enabled()
        self.assertEqual(code2, 0)
        self.assertEqual(len(self.sent), 2, "both problems already confirmed delivered: no repeat alerts")
        self.assertNotIn("все боты работают", out2)
        self.assertIn("Новостной радар", out2)
        self.assertIn("HALTED", out2)


if __name__ == "__main__":
    unittest.main()
