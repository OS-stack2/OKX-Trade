"""Silent-failure alerts for the Demo bots.

Two layers:
* every bot run records success/failure; the 3rd consecutive failure sends one
  Telegram alert, the next success sends one "restored" message;
* `python -m bot.run_monitor` (own timer) alerts when a bot with an enabled
  systemd timer has had no successful run for too long — this catches crashes
  before the bot code even starts.

The module imports only the standard library, config and Telegram on purpose,
so a broken trading module cannot also break the staleness check.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Callable, Iterator

from config import _read_env_file


FAILURES_BEFORE_ALERT = 3
DELIVERY_ATTEMPTS = 3
DEFAULT_STATE_PATH = Path(__file__).resolve().parents[1] / "data" / "run_monitor.sqlite3"

# Separate "virtual bot" row in the run_monitor table used to dedup/recover
# alerts about the futures trader's own state database (see check_futures_db).
FUTURES_DB_NAME = "futures-db"
FUTURES_DB_LABEL = "Фьючерс-трейдер (БД)"
# Mirrors bot.futures_trader.SETTLE_TIMEOUT (10 minutes); _settle_timeout()
# prefers the real constant and only falls back to this if that module is
# broken, so a crash there cannot also break the health check.
DEFAULT_SETTLING_MAX_AGE = timedelta(minutes=10)

# No raw halt reason and no "/futures-resume" operational advice here: this
# text can be sent to Telegram and/or printed to a log, and the halt reason
# recorded by the trader may embed account/position details.
_FUTURES_DB_MESSAGES = {
    "halted": "{label}: позиция HALTED. Бот не торгует — нужен ручной разбор.",
    "stale_settling": ("{label}: позиция застряла в SETTLING {detail}. Закрытие могло не завершиться — "
                        "проверьте вручную."),
    "missing": "{label}: файл состояния не найден по настроенному пути. Процесс может не писать в БД.",
    "unreadable": "{label}: файл состояния повреждён или недоступен для чтения.",
}
# name -> (systemd timer, maximum age of the last successful run, label)
BOTS = {
    "demo-trader": ("okx-demo-trader.timer", timedelta(minutes=30), "EMA Demo-трейдер"),
    "demo-trend": ("okx-demo-trend.timer", timedelta(hours=3), "Тренд-бот"),
    "news-radar": ("okx-news-radar.service", timedelta(minutes=10), "Новостной радар"),
    "news-trader": ("okx-news-trader.service", timedelta(minutes=10), "Новостной Demo-бот"),
    "futures-trader": ("okx-futures-trader.service", timedelta(minutes=10), "Фьючерс-трейдер"),
}


def monitor_path_from_env(path: Path | None = None) -> Path:
    values = _read_env_file(path or Path(__file__).resolve().parents[1] / ".env")
    raw = values.get("OKX_RUNMON_STATE_PATH")
    return Path(raw) if raw else DEFAULT_STATE_PATH


def _settle_timeout() -> timedelta:
    """The futures trader's own SETTLE_TIMEOUT (currently 10 minutes), so the
    monitor's settling alarm can never silently drift from the real timeout.
    Falls back to the mirrored constant if that module is broken — a crash
    there must not also break this health check."""
    try:
        from bot.futures_trader import SETTLE_TIMEOUT
        return SETTLE_TIMEOUT
    except Exception:
        return DEFAULT_SETTLING_MAX_AGE


def _resolve_futures_path(path: Path | None) -> Path:
    if path is not None:
        return path
    from bot.futures_trader import futures_state_path_from_env
    return futures_state_path_from_env()


def _deliver_with_retry(send: Callable[[str], object], text: str, attempts: int = DELIVERY_ATTEMPTS) -> bool:
    """Retry a failed delivery against the real `send_text` contract: it
    never raises, it returns True only on confirmed delivery and False (or
    anything else falsy) otherwise. A transport exception is treated the
    same as a False return — the caller's dedup state is never touched here,
    delivery success/failure is orthogonal to it."""
    for _ in range(attempts):
        try:
            if send(text) is True:
                return True
        except Exception:
            pass
    return False


class RunMonitor:
    def __init__(self, path: Path = DEFAULT_STATE_PATH) -> None:
        self.path = path

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("""CREATE TABLE IF NOT EXISTS runs (
                    name TEXT PRIMARY KEY, last_ok TEXT, last_run TEXT, failures INTEGER NOT NULL DEFAULT 0,
                    alerted INTEGER NOT NULL DEFAULT 0, stale_alerted INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT)""")
                yield db
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _row(self, db: sqlite3.Connection, name: str) -> sqlite3.Row:
        db.execute("INSERT OR IGNORE INTO runs(name) VALUES(?)", (name,))
        return db.execute("SELECT * FROM runs WHERE name=?", (name,)).fetchone()

    def record(self, name: str, ok: bool, now: datetime, detail: str = "") -> str | None:
        """Store one run outcome; return a message to send, if any."""
        label = BOTS.get(name, (None, None, name))[2]
        with self._db() as db:
            row = self._row(db, name)
            if ok:
                was_alerted = row["alerted"] or row["stale_alerted"]
                db.execute("UPDATE runs SET last_ok=?, last_run=?, failures=0, alerted=0, stale_alerted=0, "
                           "last_error=NULL WHERE name=?", (now.isoformat(), now.isoformat(), name))
                return f"{label}: снова работает нормально." if was_alerted else None
            failures = row["failures"] + 1
            alert = failures >= FAILURES_BEFORE_ALERT and not row["alerted"]
            db.execute("UPDATE runs SET last_run=?, failures=?, alerted=?, last_error=? WHERE name=?",
                       (now.isoformat(), failures, 1 if alert or row["alerted"] else 0, detail[:300], name))
        if alert:
            return (f"{label}: {failures} неудачных запусков подряд. Последняя ошибка: {detail[:300] or 'нет текста'}. "
                    "Бот не торгует, пока ошибка не исчезнет; проверьте journalctl.")
        return None

    def _peek_stale(self, name: str, max_age: timedelta, now: datetime) -> tuple[str | None, str | None]:
        """Compute the staleness alert/problem for `name`, without persisting
        the `stale_alerted` dedup flag.

        Returns `(alert_message, problem_detail)`:
        * `alert_message` — non-None only when a Telegram alert is actually
          due, i.e. the bot is stale *and* this staleness has not already
          been confirmed-delivered (`stale_alerted` unset). Dedup is only
          persisted by `confirm_stale`, called once the caller has confirmed
          the alert was actually delivered.
        * `problem_detail` — non-None whenever the bot is *currently* stale,
          regardless of the `stale_alerted` dedup flag. Callers must use this
          (not just an empty `alert_message`) to decide whether to report
          "all healthy": once a staleness alert has been confirmed delivered,
          `alert_message` goes quiet on later runs even though the bot is
          still stale, and reporting "all healthy" then would be wrong — the
          same false-green bug `check_futures_db`/`problem` guards against.
        """
        label = BOTS.get(name, (None, None, name))[2]
        with self._db() as db:
            row = self._row(db, name)
            reference = row["last_ok"] or row["last_run"]
            if reference is None:
                db.execute("UPDATE runs SET last_run=? WHERE name=?", (now.isoformat(), name))
                return None, None  # first sighting: start the clock
            age = now - datetime.fromisoformat(reference)
            if age <= max_age:
                return None, None
            already_alerted = bool(row["stale_alerted"])
        hours = age.total_seconds() / 3600
        detail = (f"{label}: нет ни одного успешного запуска {hours:.1f} ч. Возможно, сервис падает при старте "
                   "или таймер остановлен. Проверьте systemctl status и journalctl.")
        return (None if already_alerted else detail), detail

    def confirm_stale(self, name: str) -> None:
        """Persist the staleness dedup flag for `name`. Call only after the
        alert returned by `_peek_stale` has been confirmed delivered — never
        on a failed or skipped (no sender configured) send, so an outage
        retries on the following cycle instead of going silent forever."""
        with self._db() as db:
            db.execute("UPDATE runs SET stale_alerted=1 WHERE name=?", (name,))

    def _peek_db_alert(self, name: str, label: str, status: str, detail: str) -> str | None:
        """Compute the alert/recovery message due for a status read from an
        external read-only check, without persisting any dedup state.

        `status` is "ok" or a problem code; reuses the same `alerted`/`last_error`
        columns record() uses, keyed by `name`, so recovery and no-repeat-alert
        behaviour matches the rest of the monitor.

        Dedup is persisted only by `confirm_db_alert`, once the caller has
        confirmed delivery. Persisting it here unconditionally (the old
        behaviour) meant a delivery outage — or simply no Telegram sender
        configured — marked the problem as already alerted even though it
        was never actually sent, which suppressed a HALTED trader alert
        forever. Reporting the current problem locally (the `problem` value
        callers get from `check_futures_db`) stays independent of this dedup
        state either way.
        """
        with self._db() as db:
            row = self._row(db, name)
            if status == "ok":
                if not row["alerted"]:
                    return None
                return f"{label}: снова в норме."
            if row["alerted"] and row["last_error"] == status:
                return None  # same problem already alerted; no repeat until it changes or recovers
        template = _FUTURES_DB_MESSAGES.get(status, "{label}: проблема с БД.")
        return template.format(label=label, detail=detail)

    def confirm_db_alert(self, name: str, status: str) -> None:
        """Persist the dedup state for `name`/`status`. Call only after the
        message returned by `_peek_db_alert` has been confirmed delivered —
        never on a failed or skipped send."""
        with self._db() as db:
            if status == "ok":
                db.execute("UPDATE runs SET alerted=0, last_error=NULL WHERE name=?", (name,))
            else:
                db.execute("UPDATE runs SET alerted=1, last_error=? WHERE name=?", (status, name))


def _timer_enabled(timer: str) -> bool:
    try:
        result = subprocess.run(["systemctl", "is-enabled", timer], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.stdout.strip() == "enabled"


def check_stale(monitor: RunMonitor, now: datetime, send: Callable[[str], object] | None,
                timer_enabled: Callable[[str], bool] = _timer_enabled) -> tuple[list[str], list[str]]:
    """Check every enabled-timer bot for staleness.

    Returns `(sent, problems)`, mirroring `check_futures_db`'s contract:
    * `sent` — alerts actually attempted this cycle (deduped: a staleness
      already confirmed-delivered is not re-attempted every cycle).
    * `problems` — the *current* staleness status for every stale bot,
      independent of dedup. Callers must use `problems`, not just an empty
      `sent`, to decide whether to report "all healthy": once a bot's
      staleness alert has been confirmed delivered, `sent` goes quiet on
      later runs even though the bot is still stale.
    """
    messages = []
    problems = []
    for name, (timer, max_age, _label) in BOTS.items():
        if not timer_enabled(timer):
            continue
        alert_message, problem_detail = monitor._peek_stale(name, max_age, now)
        if problem_detail:
            problems.append(problem_detail)
        if alert_message:
            # Reported locally regardless of delivery outcome; the dedup
            # flag is only persisted once delivery is actually confirmed,
            # so an outage (or no sender at all) retries next cycle.
            messages.append(alert_message)
            if send is not None and _deliver_with_retry(send, "OKX Demo: " + alert_message):
                monitor.confirm_stale(name)
    return messages, problems


def _ro_uri(path: Path) -> str:
    """Build a safe read-only SQLite URI for `path`.

    `Path.as_uri()` percent-encodes the path, so odd characters (spaces, '#',
    '?', '%', ...) in a configured state path can't corrupt or be mistaken
    for the trailing `?mode=ro` query string the way naive f-string
    interpolation (`f"file:{path}?mode=ro"`) could.
    """
    return path.resolve().as_uri() + "?mode=ro"


def _parse_aware_timestamp(raw: object) -> datetime | None:
    """Parse a timestamp strictly; return None for anything not safely
    usable so callers can fail closed instead of trusting a bad value.

    Rejects: NULL/empty, malformed text, and naive datetimes (no tzinfo —
    we can't safely compare a naive value to an aware `now` without
    guessing a zone, so treat it as untrustworthy).
    """
    if not raw or not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed


def _read_futures_status(path: Path, now: datetime, settling_max_age: timedelta) -> tuple[str, str]:
    """Read-only inspection of the futures trader's own state DB.

    Never creates the file (plain connect() would); returns a (status, detail)
    code pair instead of raising, so a broken/missing DB degrades to an alarm
    rather than crashing the monitor. `detail` never carries the raw halt
    reason (it may contain secrets) — it is empty for "halted" and otherwise
    only ever a safe, derived value (e.g. an elapsed-time count).
    """
    if not path.is_file():
        return "missing", ""
    try:
        with closing(sqlite3.connect(_ro_uri(path), uri=True, timeout=3)) as db:
            db.row_factory = sqlite3.Row
            halted = db.execute("SELECT value FROM meta WHERE key='halted'").fetchone()
            settling = db.execute(
                "SELECT closed_at FROM positions WHERE state='SETTLING' ORDER BY closed_at ASC LIMIT 1"
            ).fetchone()
    except sqlite3.Error:
        return "unreadable", ""
    if halted is not None and halted["value"]:
        return "halted", ""
    if settling is not None:
        closed_at = _parse_aware_timestamp(settling["closed_at"])
        if closed_at is None:
            # NULL, malformed or naive closed_at: can't trust it to be
            # fresh, so fail closed and alarm instead of silently skipping.
            return "stale_settling", "неизвестно с какого момента"
        age = now - closed_at
        if age < timedelta(0):
            # closed_at in the future (clock skew or corruption): also
            # fail closed rather than treating it as freshly settled.
            return "stale_settling", "метка времени закрытия в будущем"
        if age > settling_max_age:
            return "stale_settling", f"уже {age.total_seconds() / 3600:.1f} ч"
    return "ok", ""


def check_futures_db(monitor: RunMonitor, now: datetime, send: Callable[[str], object] | None,
                      path: Path | None = None,
                      settling_max_age: timedelta | None = None) -> tuple[list[str], str | None]:
    """Alarm on a HALTED futures trader, a stuck SETTLING position, or a
    missing/unreadable futures state DB — even while the run_monitor's own
    heartbeat for that bot looks fresh (the process is alive but the trade
    itself is stuck).

    Returns `(sent, problem)`:
    * `sent` — the alert(s) generated for local reporting this run (deduped:
      an unchanged ongoing problem is not re-reported every run). This is
      independent of whether Telegram delivery actually succeeded — local
      log state must never depend on the notification transport.
    * `problem` — a safe, human-readable description of the *current*
      status, or None when healthy, regardless of dedup. Callers must use
      `problem` — not just an empty `sent` — to decide whether to report
      "all healthy": once a halt/stale/missing/unreadable condition has
      been alerted once, `sent` goes quiet on later runs even though the
      underlying problem has not cleared, and reporting "all healthy" then
      would be wrong.

    The dedup flag behind `sent` is only persisted once a Telegram delivery
    is *confirmed* (via `_deliver_with_retry` returning True). A total
    outage, a flaky transport exhausting all retries, or no sender
    configured at all must never be treated as a successful send — each of
    those leaves the dedup flag untouched so the very next monitor cycle
    retries the alert (and the recovery message, symmetrically) instead of
    silently going quiet on a HALTED trader forever.
    """
    resolved = _resolve_futures_path(path)
    max_age = settling_max_age if settling_max_age is not None else _settle_timeout()
    status, detail = _read_futures_status(resolved, now, max_age)
    message = monitor._peek_db_alert(FUTURES_DB_NAME, FUTURES_DB_LABEL, status, detail)
    sent: list[str] = []
    if message is not None:
        sent.append(message)
        if send is not None and _deliver_with_retry(send, "OKX Demo: " + message):
            monitor.confirm_db_alert(FUTURES_DB_NAME, status)
    if status == "ok":
        problem = None
    else:
        problem = _FUTURES_DB_MESSAGES.get(status, "{label}: проблема с БД.").format(
            label=FUTURES_DB_LABEL, detail=detail)
    return sent, problem


def main() -> int:
    from bot.telegram_alerts import TelegramAlerter
    try:
        monitor = RunMonitor(monitor_path_from_env())
        alerter = TelegramAlerter.from_env_file()
        send = alerter.send_text if alerter is not None else None
        now = datetime.now(timezone.utc)
        messages, stale_problems = check_stale(monitor, now, send)
        futures_sent, futures_problem = check_futures_db(monitor, now, send)
        messages += futures_sent
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Run monitor: BLOCK — {exc}", file=sys.stderr)
        return 1
    if messages:
        print("Run monitor: " + "; ".join(messages))
    elif stale_problems or futures_problem is not None:
        # The alert(s) for these were already delivered (and deduped) on an
        # earlier run, but the underlying problem(s) have not cleared —
        # never report "all healthy" while any of them is still true.
        ongoing = list(stale_problems)
        if futures_problem is not None:
            ongoing.append(futures_problem)
        print("Run monitor: " + "; ".join(ongoing))
    else:
        print("Run monitor: все боты работают")
    return 0


if __name__ == "__main__":
    sys.exit(main())
