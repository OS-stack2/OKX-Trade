"""Aggressive discretionary Demo trader on the BTC-USDT perpetual swap.

An experiment, agreed with the owner on 2026-11-05: what happens when a model is
allowed to trade "like a person" — long or short, up to 3x leverage, its own
entries, stops and targets — instead of a fixed rule. It is judged by
pre-registered criteria on 2027-02-16 (docs/CRITERIA_2026-12-16.md, section E).

How it works:
* once an hour (a few minutes after the hourly candle closes) and on every strong,
  confirmed bullish or bearish radar headline, DeepSeek in reasoning mode sees
  the market context, its open position, its book and its recent decisions, and
  answers OPEN_LONG / OPEN_SHORT / CLOSE / HOLD with size, leverage, stop and target;
* hard rules the model cannot override: leverage cap, a stop on every trade, a
  maximum loss at the stop per trade, a daily entry limit and a book stop — when
  the book (realized + unrealized) falls to half of its start, the position is
  closed and the bot halts until the owner reviews it;
* execution: isolated-margin market order, then an exchange-side OCO (SL/TP) on
  the filled contracts. If the OCO cannot be placed, the position is closed at
  market and the bot halts. PnL comes from OKX positions history, so fees,
  funding and liquidation are all included.

Demo only: the client inherits DemoClient, which refuses any non-DEMO config.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_UP
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterator
from urllib.request import Request, urlopen
from uuid import uuid4

from bot.demo_client import DemoApiCodeError, DemoError
from bot.demo_trader import DemoTradeClient, OrderUncertain, TraderError, ORDER_NOT_FOUND_CODES
from bot.news_radar import DEEPSEEK_URL, NewsError
from bot.regime_strategy import (STOP_DISTANCE_PCT, TARGET_NOTIONAL_FRACTION,
                                 DailyClose, RegimeSignal, regime_signal)
from config import ConfigError, _read_env_file


INST = "BTC-USDT-SWAP"
DEFAULT_STATE_PATH = Path(__file__).resolve().parents[1] / "data" / "futures_trader.sqlite3"
RESUME_PHRASE = "RESUME OKX DEMO FUTURES TRADER"
CLOSE_PHRASE = "CLOSE OKX DEMO FUTURES POSITION"
OPEN_LONG, OPEN_SHORT, CLOSE, HOLD = "OPEN_LONG", "OPEN_SHORT", "CLOSE", "HOLD"
ACTIONS = (OPEN_LONG, OPEN_SHORT, CLOSE, HOLD)
TAKER_FEE = Decimal("0.0005")          # OKX regular tier, swap taker, per side
RECONCILE_EVERY = timedelta(seconds=10)
SETTLE_TIMEOUT = timedelta(minutes=10)
PENDING_GRACE = timedelta(minutes=2)
_CLIENT_ID = re.compile(r"FT[a-f0-9]{30}\Z")
_EXCHANGE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
ZERO = Decimal(0)
# positions-history `type`: 2 close-all, 3 full liquidation, 6 ADL (completed) are full closes;
# 1 partial close, 4 partial liquidation, 5 partial ADL must never be booked as the final close.
FULL_CLOSE_TYPES = frozenset({"2", "3", "6"})


def _dec(value: Any, label: str, *, signed: bool = False) -> Decimal:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise TraderError(f"OKX вернул некорректное поле {label}") from exc
    if not number.is_finite() or (not signed and number < 0):
        raise TraderError(f"OKX вернул некорректное поле {label}")
    return number


def _ms_int(value: Any) -> int | None:
    """A strict millisecond timestamp: OKX sends these as decimal-digit strings."""
    if not isinstance(value, str) or not value.isdigit():
        return None
    return int(value)


def _floor(value: Decimal, step: Decimal) -> Decimal:
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def _tick(value: Decimal, step: Decimal, rounding: str) -> Decimal:
    return (value / step).to_integral_value(rounding=rounding) * step


def _ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


# --- market data ------------------------------------------------------------------

@dataclass(frozen=True)
class SwapInstrument:
    ct_val: Decimal        # BTC per contract
    lot: Decimal           # contract step
    min_size: Decimal      # contracts
    tick: Decimal
    max_lever: Decimal
    state: str


def read_swap_instrument(public: Any) -> SwapInstrument:
    rows = public._get("/api/v5/public/instruments", {"instType": "SWAP", "instId": INST})
    if len(rows) != 1 or rows[0].get("instId") != INST or rows[0].get("ctValCcy") != "BTC":
        raise DemoError("Параметры BTC-USDT-SWAP недоступны")
    row = rows[0]
    try:
        return SwapInstrument(Decimal(row["ctVal"]), Decimal(row["lotSz"]), Decimal(row["minSz"]),
                              Decimal(row["tickSz"]), Decimal(row["lever"]), str(row.get("state")))
    except (KeyError, InvalidOperation) as exc:
        raise DemoError("Параметры BTC-USDT-SWAP некорректны") from exc


def read_swap_price(public: Any) -> Decimal:
    rows = public._get("/api/v5/market/ticker", {"instId": INST})
    try:
        price = Decimal(rows[0]["last"])
    except (IndexError, KeyError, InvalidOperation) as exc:
        raise DemoError("Цена BTC-USDT-SWAP недоступна") from exc
    if not price.is_finite() or price <= 0:
        raise DemoError("Цена BTC-USDT-SWAP некорректна")
    return price


# --- exchange client --------------------------------------------------------------

@dataclass(frozen=True)
class SwapOrder:
    order_id: str
    client_id: str
    side: str
    pos_side: str
    state: str
    filled: Decimal        # contracts
    avg_price: Decimal

    @property
    def terminal(self) -> bool:
        return self.state in ("filled", "canceled", "mmp_canceled")


@dataclass(frozen=True)
class SwapPosition:
    pos_side: str
    contracts: Decimal
    avg_price: Decimal
    upl: Decimal
    liq_price: Decimal | None


@dataclass(frozen=True)
class SwapAlgo:
    algo_id: str
    state: str
    actual_side: str


class FuturesClient(DemoTradeClient):
    """Demo client for one instrument, BTC-USDT-SWAP, isolated margin, long/short mode."""

    _POSITIONS = "/api/v5/account/positions"
    _POS_HISTORY = "/api/v5/account/positions-history"
    _SET_LEVER = "/api/v5/account/set-leverage"
    _TICKER = "/api/v5/market/ticker"
    _ALLOWED_PATHS = DemoTradeClient._ALLOWED_PATHS | frozenset({_POSITIONS, _POS_HISTORY, _TICKER})
    _POST_PATHS = DemoTradeClient._POST_PATHS | frozenset({_SET_LEVER})

    def get_demo_price(self) -> Decimal:
        """Last price of the simulated Demo market, where the orders fill (it differs from the live market)."""
        return read_swap_price(self)

    def set_leverage(self, lever: int, pos_side: str) -> None:
        if not 1 <= lever <= 10 or pos_side not in ("long", "short"):
            raise DemoError("Некорректное плечо")
        try:
            self._post(self._SET_LEVER, {"instId": INST, "lever": str(lever),
                                         "mgnMode": "isolated", "posSide": pos_side})
        except DemoApiCodeError as exc:
            if exc.code != "0":    # this endpoint answers without a per-row sCode
                raise

    def place_market(self, *, client_id: str, side: str, pos_side: str, contracts: Decimal) -> None:
        if (not _CLIENT_ID.fullmatch(client_id) or side not in ("buy", "sell")
                or pos_side not in ("long", "short") or contracts <= 0):
            raise DemoError("Некорректные параметры ордера")
        row = self._post(self._PLACE_ORDER, {
            "instId": INST, "tdMode": "isolated", "clOrdId": client_id, "side": side,
            "posSide": pos_side, "ordType": "market", "sz": format(contracts, "f")})
        if not isinstance(row.get("ordId"), str) or not _EXCHANGE_ID.fullmatch(row["ordId"]):
            raise OrderUncertain("OKX не вернул ordId")

    def place_ioc_limit(self, *, client_id: str, side: str, pos_side: str,
                        contracts: Decimal, limit_price: Decimal) -> None:
        if (not _CLIENT_ID.fullmatch(client_id) or side not in ("buy", "sell")
                or pos_side not in ("long", "short") or contracts <= 0 or limit_price <= 0):
            raise DemoError("Некорректные параметры ордера")
        row = self._post(self._PLACE_ORDER, {
            "instId": INST, "tdMode": "isolated", "clOrdId": client_id, "side": side,
            "posSide": pos_side, "ordType": "ioc", "px": format(limit_price, "f"),
            "sz": format(contracts, "f")})
        if not isinstance(row.get("ordId"), str) or not _EXCHANGE_ID.fullmatch(row["ordId"]):
            raise OrderUncertain("OKX не вернул ordId")

    def get_swap_order(self, client_id: str) -> SwapOrder | None:
        try:
            rows = self._get(self._ORDER_INFO, {"instId": INST, "clOrdId": client_id})
        except DemoApiCodeError as exc:
            if exc.code in ORDER_NOT_FOUND_CODES:
                return None
            raise
        if len(rows) != 1:
            raise TraderError("Ордер по clOrdId не найден однозначно")
        row = rows[0]
        if (row.get("instId") != INST or row.get("clOrdId") != client_id
                or row.get("side") not in ("buy", "sell") or row.get("posSide") not in ("long", "short")
                or not isinstance(row.get("state"), str)):
            raise TraderError("Ордер OKX противоречит ожидаемому BTC-USDT-SWAP")
        filled = _dec(row.get("accFillSz") or "0", "accFillSz")
        avg = _dec(row.get("avgPx") or "0", "avgPx")
        if filled > 0 and avg <= 0:
            raise TraderError("Цена исполнения неизвестна")
        return SwapOrder(str(row.get("ordId")), client_id, row["side"], row["posSide"], row["state"], filled, avg)

    def place_oco(self, *, algo_client_id: str, side: str, pos_side: str, contracts: Decimal,
                  take_profit: Decimal, stop_loss: Decimal) -> str:
        row = self._post(self._PLACE_ALGO, {
            "instId": INST, "tdMode": "isolated", "side": side, "posSide": pos_side, "ordType": "oco",
            "sz": format(contracts, "f"), "algoClOrdId": algo_client_id,
            "tpTriggerPx": format(take_profit, "f"), "tpOrdPx": "-1",
            "slTriggerPx": format(stop_loss, "f"), "slOrdPx": "-1"})
        algo_id = row.get("algoId")
        if not isinstance(algo_id, str) or not _EXCHANGE_ID.fullmatch(algo_id):
            raise OrderUncertain("OKX не вернул algoId")
        return algo_id

    def place_stop_loss(self, *, algo_client_id: str, side: str, pos_side: str, contracts: Decimal,
                        stop_loss: Decimal) -> str:
        row = self._post(self._PLACE_ALGO, {
            "instId": INST, "tdMode": "isolated", "side": side, "posSide": pos_side, "ordType": "conditional",
            "sz": format(contracts, "f"), "algoClOrdId": algo_client_id,
            "slTriggerPx": format(stop_loss, "f"), "slOrdPx": "-1"})
        algo_id = row.get("algoId")
        if not isinstance(algo_id, str) or not _EXCHANGE_ID.fullmatch(algo_id):
            raise OrderUncertain("OKX не вернул algoId")
        return algo_id

    def get_swap_algo(self, algo_id: str) -> SwapAlgo:
        rows = self._get(self._ALGO_INFO, {"algoId": algo_id})
        if len(rows) != 1 or rows[0].get("algoId") != algo_id or rows[0].get("instId") != INST:
            raise TraderError("OCO фьючерса не найден однозначно")
        return SwapAlgo(algo_id, str(rows[0].get("state")), str(rows[0].get("actualSide") or ""))

    def cancel_swap_algo(self, algo_id: str) -> None:
        self._post(self._CANCEL_ALGOS, [{"algoId": algo_id, "instId": INST}])

    def get_position(self, pos_side: str) -> SwapPosition | None:
        rows = self._get(self._POSITIONS, {"instType": "SWAP", "instId": INST})
        found = None
        for row in rows:
            if row.get("instId") != INST or row.get("posSide") != pos_side or row.get("mgnMode") != "isolated":
                continue
            contracts = _dec(row.get("pos") or "0", "pos", signed=True)
            if contracts == 0:
                continue
            if found is not None or contracts < 0:
                raise TraderError("Позиция фьючерса противоречива")
            liq = row.get("liqPx")
            found = SwapPosition(pos_side, contracts, _dec(row.get("avgPx") or "0", "avgPx"),
                                 _dec(row.get("upl") or "0", "upl", signed=True),
                                 _dec(liq, "liqPx") if liq else None)
        return found

    def closed_position(self, pos_side: str, opened_at: datetime, not_after: datetime) -> dict[str, Any] | None:
        """The unique full close of this side whose own open time (`cTime`) is within 60s of our
        local `opened_at` and whose close time (`uTime`) falls in [`opened_at`, `not_after`].
        `not_after` must be the first local SETTLING timestamp (+ a small clock-skew margin), never
        the current wall clock, or an unrelated trade opened/closed days later during a fast replay
        can slip through just because it is still "in the past" relative to a fast-forwarded `now`."""
        rows = self._get(self._POS_HISTORY, {"instType": "SWAP", "instId": INST, "limit": "20"})
        open_ms, until_ms = _ms(opened_at), _ms(not_after)
        matches = []
        for row in rows:
            if (row.get("instId") != INST or row.get("posSide") != pos_side
                    or row.get("mgnMode") != "isolated" or str(row.get("type")) not in FULL_CLOSE_TYPES):
                continue
            c_ms, u_ms = _ms_int(row.get("cTime")), _ms_int(row.get("uTime"))
            if c_ms is None or u_ms is None:
                continue
            if abs(c_ms - open_ms) > 60_000 or not (open_ms <= u_ms <= until_ms):
                continue
            matches.append(row)
        if len(matches) > 1:
            raise TraderError("В истории OKX несколько закрытий позиции — результат неоднозначен")
        return matches[0] if matches else None


# --- journal ----------------------------------------------------------------------

@dataclass(frozen=True)
class FuturesPosition:
    id: int
    state: str              # OPENING, OPEN, CLOSING, SETTLING, CLOSED, VOID
    side: str               # long / short
    open_client_id: str
    close_client_id: str | None
    contracts: Decimal
    lever: int
    entry_price: Decimal | None
    stop_price: Decimal | None
    take_price: Decimal | None
    algo_id: str | None
    opened_at: str
    closed_at: str | None
    pnl_usdt: Decimal | None
    exit_reason: str | None
    decision_id: int | None


class FuturesStore:
    # Bounded busy-only retry for the one-time cold-start setup below: multiple
    # FuturesStore instances (separate threads/processes) can race to create the
    # same brand-new SQLite file, and the journal_mode switch to WAL can report
    # SQLITE_BUSY immediately rather than honoring busy_timeout. This never masks
    # any other failure: only "database is locked/busy" is retried, and only here.
    _SETUP_RETRIES = 20
    _SETUP_RETRY_SLEEP_S = 0.05

    def __init__(self, path: Path = DEFAULT_STATE_PATH) -> None:
        self.path = path
        self._setup_db()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        db.row_factory = sqlite3.Row
        # Belt-and-braces with the connect()-level timeout above: busy_timeout
        # makes SQLite itself wait/retry internally before BEGIN IMMEDIATE raises.
        db.execute("PRAGMA busy_timeout=5000")
        return db

    def _setup_db(self) -> None:
        """One-time (per FuturesStore instance) WAL mode + schema setup, kept off the
        per-transaction path in `_db()`. Running `PRAGMA journal_mode=WAL` and the
        `CREATE TABLE IF NOT EXISTS` schema on every transaction made concurrent
        callers (background step() vs a concurrent close_now()/resume(), or a second
        process) collide: the WAL switch needs a brief exclusive lock and used to raise
        `database is locked` immediately instead of waiting out `busy_timeout`. Doing it
        once, here, means ordinary `_db()` transactions never touch WAL/schema DDL."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        last_exc: sqlite3.OperationalError | None = None
        for _ in range(self._SETUP_RETRIES):
            try:
                with closing(self._connect()) as db:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.execute("BEGIN IMMEDIATE")
                    try:
                        db.execute("CREATE TABLE IF NOT EXISTS meta "
                                   "(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                        db.execute("""CREATE TABLE IF NOT EXISTS positions (
                            id INTEGER PRIMARY KEY AUTOINCREMENT, state TEXT NOT NULL, side TEXT NOT NULL,
                            open_client_id TEXT NOT NULL UNIQUE, close_client_id TEXT, contracts TEXT NOT NULL,
                            lever INTEGER NOT NULL, entry_price TEXT, stop_price TEXT, take_price TEXT,
                            algo_id TEXT, opened_at TEXT NOT NULL, closed_at TEXT, pnl_usdt TEXT,
                            exit_reason TEXT, decision_id INTEGER)""")
                        db.execute("""CREATE TABLE IF NOT EXISTS decisions (
                            id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, trigger TEXT NOT NULL,
                            action TEXT NOT NULL, confidence INTEGER NOT NULL, price TEXT NOT NULL,
                            detail TEXT NOT NULL)""")
                        db.execute("""CREATE TABLE IF NOT EXISTS events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, kind TEXT NOT NULL,
                            detail TEXT NOT NULL)""")
                        db.execute("COMMIT")
                    except BaseException:
                        db.execute("ROLLBACK")
                        raise
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) and "busy" not in str(exc):
                    raise
                last_exc = exc
                time.sleep(self._SETUP_RETRY_SLEEP_S)
        assert last_exc is not None
        raise last_exc

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    # meta (also the NewsFeed cursor interface)
    def get_meta(self, key: str) -> str | None:
        with self._db() as db:
            row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else row["value"]

    def set_meta(self, key: str, value: str | None) -> None:
        with self._db() as db:
            if value is None:
                db.execute("DELETE FROM meta WHERE key=?", (key,))
            else:
                db.execute("INSERT INTO meta(key, value) VALUES(?, ?) "
                           "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def event(self, now: datetime, kind: str, detail: str) -> None:
        with self._db() as db:
            db.execute("INSERT INTO events(at, kind, detail) VALUES(?, ?, ?)", (now.isoformat(), kind, detail))

    def count_events(self, kind: str) -> int:
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM events WHERE kind=?", (kind,)).fetchone()[0]

    @staticmethod
    def _position(row: sqlite3.Row | None) -> FuturesPosition | None:
        if row is None:
            return None
        def d(key: str) -> Decimal | None:
            return None if row[key] is None else Decimal(row[key])
        return FuturesPosition(row["id"], row["state"], row["side"], row["open_client_id"],
                               row["close_client_id"], Decimal(row["contracts"]), row["lever"],
                               d("entry_price"), d("stop_price"), d("take_price"), row["algo_id"],
                               row["opened_at"], row["closed_at"], d("pnl_usdt"), row["exit_reason"],
                               row["decision_id"])

    def active_position(self) -> FuturesPosition | None:
        with self._db() as db:
            rows = db.execute("SELECT * FROM positions WHERE state IN ('OPENING','OPEN','CLOSING','SETTLING') "
                              "ORDER BY id").fetchall()
        if len(rows) > 1:
            raise TraderError("В журнале больше одной активной позиции фьючерса")
        return self._position(rows[0] if rows else None)

    def closed_positions(self) -> list[FuturesPosition]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM positions WHERE state='CLOSED' ORDER BY id").fetchall()
        return [p for p in map(self._position, rows) if p is not None]

    def entries_on(self, day: str) -> int:
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM positions WHERE state!='VOID' AND substr(opened_at,1,10)=?",
                              (day,)).fetchone()[0]

    def create_opening(self, *, side: str, client_id: str, contracts: Decimal, lever: int,
                       now: datetime, decision_id: int | None) -> FuturesPosition:
        with self._db() as db:
            db.execute("INSERT INTO positions(state, side, open_client_id, contracts, lever, opened_at, decision_id) "
                       "VALUES('OPENING', ?, ?, ?, ?, ?, ?)",
                       (side, client_id, format(contracts, "f"), lever, now.isoformat(), decision_id))
            row = db.execute("SELECT * FROM positions WHERE open_client_id=?", (client_id,)).fetchone()
        position = self._position(row)
        assert position is not None
        return position

    def update(self, position_id: int, **fields: Any) -> None:
        allowed = {"state", "close_client_id", "contracts", "entry_price", "stop_price", "take_price",
                   "algo_id", "closed_at", "pnl_usdt", "exit_reason"}
        if not fields or set(fields) - allowed:
            raise ValueError("Unsupported futures position update")
        values = [format(v, "f") if isinstance(v, Decimal) else v for v in fields.values()]
        with self._db() as db:
            db.execute(f"UPDATE positions SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?",
                       (*values, position_id))

    def close_position(self, position_id: int, *, now: datetime, closed_at: str, pnl_usdt: Decimal,
                       exit_reason: str, close_detail: str, halt_reason: str | None = None) -> bool:
        """Atomically move SETTLING -> CLOSED, log the close event and, when `halt_reason` is given,
        set a persistent halt (unless one is already set — an existing halt is never overwritten).
        Returns False without touching anything when the row is no longer SETTLING: a repeated tick,
        a crash/restart replay or a race must never double-book PnL or double-fire the close event."""
        with self._db() as db:
            cursor = db.execute(
                "UPDATE positions SET state='CLOSED', closed_at=?, pnl_usdt=?, exit_reason=? "
                "WHERE id=? AND state='SETTLING'",
                (closed_at, format(pnl_usdt, "f"), exit_reason, position_id))
            if cursor.rowcount != 1:
                return False
            db.execute("INSERT INTO events(at, kind, detail) VALUES(?, 'CLOSE', ?)",
                      (now.isoformat(), close_detail))
            if halt_reason is not None:
                existing = db.execute("SELECT value FROM meta WHERE key='halted'").fetchone()
                if existing is None:
                    db.execute("INSERT INTO meta(key, value) VALUES('halted', ?) "
                              "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (halt_reason,))
                    db.execute("INSERT INTO events(at, kind, detail) VALUES(?, 'HALT', ?)",
                              (now.isoformat(), halt_reason))
            return True

    def record_halt(self, now: datetime, reason: str) -> None:
        """Atomically check-and-set the persistent halt, then always log its own HALT event, in a
        single transaction. Mirrors `persist_book_stop`'s atomicity, closing the TOCTOU window
        between `get_meta('halted')` and `set_meta('halted', ...)` that a background `step()` and
        a concurrent owner-requested `close_now()` (separate CLI invocation, same SQLite file)
        could otherwise race through. An existing halt — of any kind — is never overwritten: once
        set, the first recorded reason stays forever; this call still logs its own HALT event and
        notifies even when it lost the race, so the attempt is never silently dropped."""
        halt_reason = f"{now.isoformat()} {reason}"
        with self._db() as db:
            existing = db.execute("SELECT value FROM meta WHERE key='halted'").fetchone()
            if existing is None:
                db.execute("INSERT INTO meta(key, value) VALUES('halted', ?) "
                          "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (halt_reason,))
            db.execute("INSERT INTO events(at, kind, detail) VALUES(?, 'HALT', ?)",
                      (now.isoformat(), reason))

    def persist_book_stop(self, now: datetime, triggering_equity: Decimal) -> bool:
        """Atomically record the non-resumable BOOK_STOP halt and its event, BEFORE any exchange
        action (the forced close) is attempted, so the breach survives a crash mid-close. An
        existing halt — of any kind — is never overwritten: once set, the first recorded reason
        stays forever. Returns True only when this call is the one that actually set `halted`."""
        halt_reason = f"{now.isoformat()} BOOK_STOP"
        with self._db() as db:
            existing = db.execute("SELECT value FROM meta WHERE key='halted'").fetchone()
            persisted = existing is None
            if persisted:
                db.execute("INSERT INTO meta(key, value) VALUES('halted', ?) "
                          "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (halt_reason,))
                db.execute("INSERT INTO events(at, kind, detail) VALUES(?, 'HALT', ?)",
                          (now.isoformat(), halt_reason))
            db.execute("INSERT INTO events(at, kind, detail) VALUES(?, 'BOOK_STOP', ?)",
                      (now.isoformat(), f"equity {triggering_equity:.2f}"))
        return persisted

    def add_decision(self, *, now: datetime, trigger: str, action: str, confidence: int,
                     price: Decimal, detail: dict[str, Any]) -> int:
        with self._db() as db:
            cursor = db.execute("INSERT INTO decisions(at, trigger, action, confidence, price, detail) "
                                "VALUES(?, ?, ?, ?, ?, ?)", (now.isoformat(), trigger, action, confidence,
                                                             format(price, "f"),
                                                             json.dumps(detail, ensure_ascii=False)))
            return int(cursor.lastrowid)

    def recent_decisions(self, limit: int = 8) -> list[sqlite3.Row]:
        with self._db() as db:
            return db.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()[::-1]

    def decision_counts(self) -> dict[str, int]:
        with self._db() as db:
            rows = db.execute("SELECT action, COUNT(*) AS n FROM decisions GROUP BY action").fetchall()
        return {r["action"]: r["n"] for r in rows}


def futures_state_path_from_env(path: Path | None = None) -> Path:
    values = _read_env_file(path or Path(__file__).resolve().parents[1] / ".env")
    raw = values.get("OKX_FUTURES_STATE_PATH")
    return Path(raw) if raw else DEFAULT_STATE_PATH


# --- settings -----------------------------------------------------------------------

@dataclass(frozen=True)
class FuturesSettings:
    budget_usdt: Decimal = Decimal("1000")
    max_lever: int = 3
    book_stop_pct: Decimal = Decimal("0.5")            # halt when the book falls by this share
    max_loss_at_stop_pct: Decimal = Decimal("0.05")    # of the book, per trade, incl. fees
    max_entry_slippage_pct: Decimal = Decimal("0.005") # IOC limit cap on entry (0.5%)
    max_entries_per_day: int = 6
    min_confidence: int = 50
    decision_minute: int = 2                           # hourly review at HH:02 UTC
    min_impact: int = 2
    stop_range: tuple[Decimal, Decimal] = (Decimal("0.3"), Decimal("10"))    # % from entry
    take_range: tuple[Decimal, Decimal] = (Decimal("0.3"), Decimal("30"))
    order_poll_attempts: int = 10
    order_poll_delay: float = 0.5
    strategy: str = "ai"                                 # 'ai' (DeepSeek) or 'regime' (SMA50 daily)

    @classmethod
    def from_env_file(cls, path: Path | None = None) -> FuturesSettings:
        values = _read_env_file(path or Path(__file__).resolve().parents[1] / ".env")
        if values.get("OKX_FUTURES_ENABLED") != "1":
            raise ConfigError("Фьючерс-трейдер выключен: установите OKX_FUTURES_ENABLED=1 в .env")
        try:
            budget = Decimal(values.get("OKX_FUTURES_BUDGET_USDT", "1000"))
            lever = int(values.get("OKX_FUTURES_MAX_LEVER", "3"))
            stop = Decimal(values.get("OKX_FUTURES_BOOK_STOP_PCT", "0.5"))
            max_loss = Decimal(values.get("OKX_FUTURES_MAX_LOSS_PCT", "0.05"))
            max_slip = Decimal(values.get("OKX_FUTURES_MAX_SLIPPAGE_PCT", "0.005"))
        except (InvalidOperation, ValueError) as exc:
            raise ConfigError("Некорректные настройки OKX_FUTURES_*") from exc
        strategy = values.get("OKX_FUTURES_STRATEGY", "ai")
        if strategy not in ("ai", "regime"):
            raise ConfigError("OKX_FUTURES_STRATEGY должен быть 'ai' или 'regime'")
        if not (100 <= budget <= 100_000 and 1 <= lever <= 5 and Decimal("0.1") <= stop <= Decimal("0.9")
                and Decimal("0.005") <= max_loss <= Decimal("0.25")
                and Decimal("0.0005") <= max_slip <= Decimal("0.05")):
            raise ConfigError("OKX_FUTURES_*: бюджет 100..100000, плечо 1..5, стоп книги 0.1..0.9, риск 0.005..0.25, проскальзывание 0.0005..0.05")
        return cls(budget_usdt=budget, max_lever=lever, book_stop_pct=stop,
                   max_loss_at_stop_pct=max_loss, max_entry_slippage_pct=max_slip,
                   strategy=strategy)


# --- decision -----------------------------------------------------------------------

TRADER_PROMPT = """You are an experienced, aggressive discretionary crypto trader running a small book on the
BTC-USDT perpetual swap (OKX). You may go long or short, with 1x to {max_lever}x leverage, isolated margin.
You trade like a skilled human: you read the market, form a view, take risk when you see an edge,
cut losers, let winners run, and stay flat when there is nothing to do. You also remember your
recent decisions and trades, and learn from them.

Costs: taker fee {fee}% of notional per side; funding is paid every 8h (shorts receive it when it is positive).
Every trade must have a stop-loss and a take-profit; they are placed on the exchange.
Hard rules the system enforces whatever you answer: loss at the stop is capped at {max_loss}% of the
book (the size is cut to fit); at most {max_entries} entries per UTC day; if the book falls to
{book_floor} USDT the position is closed and you are stopped for good.

Decide now. Answer ONLY with JSON:
{{"action": "OPEN_LONG" | "OPEN_SHORT" | "CLOSE" | "HOLD",
 "confidence": 0-100,
 "leverage": 1-{max_lever} (for OPEN_*),
 "margin_pct": 5-100 (for OPEN_*: share of the book used as margin; notional = margin x leverage),
 "stop_loss_pct": 0.3-10 (for OPEN_*: distance from entry, %),
 "take_profit_pct": 0.3-30 (for OPEN_*: distance from entry, %),
 "reasons_ru": ["2-4 short reasons in Russian"],
 "lesson_ru": "optional: one sentence in Russian on what your recent results teach you"}}
OPEN_* only when flat. CLOSE / HOLD when a position is open (HOLD keeps it with its stop and target).
To reverse a position, CLOSE now; you will be asked again at the next review."""


@dataclass(frozen=True)
class FuturesDecision:
    action: str
    confidence: int
    leverage: int = 1
    margin_pct: Decimal = Decimal("0")
    stop_loss_pct: Decimal = Decimal("0")
    take_profit_pct: Decimal = Decimal("0")
    reasons_ru: tuple[str, ...] = ()
    lesson_ru: str = ""
    notes: tuple[str, ...] = ()       # hard-rule adjustments
    stop_only: bool = False           # regime: stop-loss-only conditional (no take-profit)

    def detail(self) -> dict[str, Any]:
        return {"leverage": self.leverage, "margin_pct": str(self.margin_pct),
                "stop_loss_pct": str(self.stop_loss_pct), "take_profit_pct": str(self.take_profit_pct),
                "reasons": list(self.reasons_ru), "lesson": self.lesson_ru, "notes": list(self.notes),
                "stop_only": self.stop_only}


def parse_decision(text: str) -> FuturesDecision:
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or data.get("action") not in ACTIONS:
        raise NewsError("Трейдер вернул некорректное решение")
    try:
        confidence = max(0, min(100, int(data.get("confidence", 0))))
        leverage = int(data.get("leverage") or 1)
        margin = Decimal(str(data.get("margin_pct") or 0))
        stop = Decimal(str(data.get("stop_loss_pct") or 0))
        take = Decimal(str(data.get("take_profit_pct") or 0))
    except (TypeError, ValueError, InvalidOperation):
        raise NewsError("Трейдер вернул некорректные числа") from None
    if not all(x.is_finite() for x in (margin, stop, take)):
        raise NewsError("Трейдер вернул некорректные числа")
    reasons = tuple(str(r)[:200] for r in (data.get("reasons_ru") or ())[:4])
    return FuturesDecision(data["action"], confidence, leverage, margin, stop, take, reasons,
                           str(data.get("lesson_ru") or "")[:300])


def apply_hard_rules(decision: FuturesDecision, *, settings: FuturesSettings, has_position: bool,
                     entries_today: int) -> FuturesDecision:
    """Clamp what the model may ask for; turn impossible actions into HOLD."""
    notes: list[str] = []
    action = decision.action
    if action in (OPEN_LONG, OPEN_SHORT) and has_position:
        action, _ = HOLD, notes.append("позиция уже открыта — вход невозможен")
    if action == CLOSE and not has_position:
        action, _ = HOLD, notes.append("позиции нет — закрывать нечего")
    if action in (OPEN_LONG, OPEN_SHORT) and entries_today >= settings.max_entries_per_day:
        action, _ = HOLD, notes.append(f"лимит {settings.max_entries_per_day} входов за сутки")
    if action in (OPEN_LONG, OPEN_SHORT) and decision.confidence < settings.min_confidence:
        action, _ = HOLD, notes.append(f"уверенность {decision.confidence}% ниже {settings.min_confidence}%")
    lever = max(1, min(settings.max_lever, decision.leverage))
    margin = max(Decimal("5"), min(Decimal("100"), decision.margin_pct))
    stop = max(settings.stop_range[0], min(settings.stop_range[1], decision.stop_loss_pct))
    if decision.stop_only:
        take = Decimal("0")            # no take-profit leg for stop-only entries
    else:
        take = max(settings.take_range[0], min(settings.take_range[1], decision.take_profit_pct))
    if action in (OPEN_LONG, OPEN_SHORT):
        if lever != decision.leverage:
            notes.append(f"плечо {decision.leverage}x → {lever}x")
        if decision.stop_only:
            if stop != decision.stop_loss_pct:
                notes.append(f"стоп приведён к {stop}%")
        elif stop != decision.stop_loss_pct or take != decision.take_profit_pct:
            notes.append(f"стоп/цель приведены к {stop}% / {take}%")
    return FuturesDecision(action, decision.confidence, lever, margin, stop, take,
                           decision.reasons_ru, decision.lesson_ru, decision.notes + tuple(notes),
                           stop_only=decision.stop_only)


class FuturesAnalyst:
    def __init__(self, api_key: str, transport: Callable[[Request, float], Any] | None = None,
                 model: str = "deepseek-reasoner") -> None:
        self._key = api_key
        self._model = model
        self._transport = transport or (lambda req, t: json.load(urlopen(req, timeout=t)))

    def decide(self, *, settings: FuturesSettings, situation: str) -> FuturesDecision:
        system = TRADER_PROMPT.format(max_lever=settings.max_lever, fee=TAKER_FEE * 100,
                                      max_loss=settings.max_loss_at_stop_pct * 100,
                                      max_entries=settings.max_entries_per_day,
                                      book_floor=settings.budget_usdt * (1 - settings.book_stop_pct))
        body = json.dumps({"model": self._model, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": situation}]}).encode("utf-8")
        request = Request(DEEPSEEK_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        try:
            reply = self._transport(request, 180)
            text = reply["choices"][0]["message"]["content"]
        except Exception as exc:
            raise NewsError(f"DeepSeek не ответил: {type(exc).__name__}") from None
        return parse_decision(text)


# --- trader -------------------------------------------------------------------------

@dataclass(frozen=True)
class Trigger:
    kind: str               # HOURLY, NEWS
    text: str               # what the model is told about the trigger
    label: str              # short Russian label for the journal and Telegram


@dataclass(frozen=True)
class FuturesReport:
    status: str             # HALTED, HOLD, OPENED, CLOSED, ERROR
    lines: tuple[str, ...]


class FuturesTrader:
    def __init__(self, *, client: FuturesClient, store: FuturesStore, settings: FuturesSettings,
                 analyst: FuturesAnalyst, instrument: Callable[[], SwapInstrument],
                 price: Callable[[], Decimal], market_text: Callable[[datetime], str],
                 feed: Any | None = None, notifier: Callable[[str], object] | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 sleeper: Callable[[float], None] | None = None,
                 daily_closes: Callable[[], Sequence[DailyClose]] | None = None) -> None:
        self.client = client
        self.store = store
        self.settings = settings
        self.analyst = analyst
        self.instrument = instrument
        self.price = price
        self.market_text = market_text
        self.feed = feed
        self.notifier = notifier
        self.clock = clock
        self.sleep = sleeper or time.sleep
        self.daily_closes = daily_closes
        self._lines: list[str] = []
        self._next_reconcile = datetime.min.replace(tzinfo=timezone.utc)

    # --- helpers ----------------------------------------------------------------
    def _say(self, line: str) -> None:
        self._lines.append(line)

    def _notify(self, text: str) -> None:
        if self.notifier is not None:
            try:
                self.notifier("OKX Demo фьючерс-трейдер: " + text)
            except Exception:
                pass

    def _report(self, status: str) -> FuturesReport:
        return FuturesReport(status, tuple(self._lines))

    def _halt(self, reason: str) -> FuturesReport:
        """Record a halt. A halt already on record — in particular a non-resumable BOOK_STOP set
        by `_reconcile` before it ever attempted the forced close — is never overwritten here: a
        later, unrelated failure (including an owner-requested manual close that then fails) only
        logs its own HALT event and notifies, it must not replace the original reason. The
        check-and-set itself is atomic (`record_halt`, one transaction) so a background `step()`
        and a concurrent manual `close_now()` can never both observe no-halt and race to each set
        their own reason — whichever commits first is the one that is kept, always."""
        now = self.clock()
        self.store.record_halt(now, reason)
        self._notify(f"ОСТАНОВКА. {reason}. Новые сделки запрещены до ручной проверки и команды "
                     f"--futures-resume.")
        self._say(f"HALTED: {reason}")
        return self._report("HALTED")

    def realized(self) -> Decimal:
        return sum(((p.pnl_usdt or ZERO) for p in self.store.closed_positions()), ZERO)

    def equity(self) -> Decimal:
        return self.settings.budget_usdt + self.realized()

    def book_floor(self) -> Decimal:
        return self.settings.budget_usdt * (1 - self.settings.book_stop_pct)

    def _wait(self, client_id: str) -> SwapOrder | None:
        order = None
        for _ in range(self.settings.order_poll_attempts):
            order = self.client.get_swap_order(client_id)
            if order is not None and order.terminal:
                return order
            self.sleep(self.settings.order_poll_delay)
        return order

    @staticmethod
    def _close_side(side: str) -> str:
        return "sell" if side == "long" else "buy"

    # --- loop -------------------------------------------------------------------
    def step(self) -> FuturesReport | None:
        """One loop tick; a report only when something happened."""
        self._lines = []
        if self.store.get_meta("halted"):
            return self._settle_after_halt()
        try:
            now = self.clock()
            if self.store.get_meta("start_price") is None:
                self.store.set_meta("start_price", format(self.price(), "f"))
                self.store.set_meta("started_at", now.isoformat())
            acted = False
            if now >= self._next_reconcile:
                self._next_reconcile = now + RECONCILE_EVERY
                acted = self._reconcile(now)
                if self.store.get_meta("halted"):
                    return self._report("HALTED")
            if self.settings.strategy == "regime":
                return self._regime_step(now) or (self._report("CLOSED") if acted else None)
            trigger = self._news_trigger(now) or self._hourly_trigger(now)
            if trigger is not None:
                return self._decide(trigger, now)
            return self._report("CLOSED") if acted else None
        except TraderError as exc:
            return self._halt(str(exc))
        except OrderUncertain as exc:
            return self._halt(f"Неопределённый результат торгового запроса: {exc}")
        except (DemoError, NewsError, ConfigError, ValueError, OSError) as exc:
            self._say(f"Тик пропущен: {exc}")
            return self._report("ERROR")

    def _settle_after_halt(self) -> FuturesReport | None:
        """A halted bot still reconciles read-only: it may confirm a SETTLING position the
        exchange already settled, or a CLOSING position whose original close order the exchange
        confirms terminal and fully filled. It never places or cancels an order/algo while halted,
        never guesses on a partial/pending/ambiguous result, and never clears the halt itself."""
        try:
            position = self.store.active_position()
            now = self.clock()
            if position is None or now < self._next_reconcile:
                return None
            self._next_reconcile = now + RECONCILE_EVERY
            if position.state == "CLOSING":
                return self._reconcile_closing_readonly(position, now)
            if position.state != "SETTLING":
                return None    # OPENING/OPEN while halted: exposure unresolved, nothing safe to do
            return self._report("CLOSED") if self._settle(position, now) else None
        except (TraderError, DemoError, OSError):
            return None

    def _reconcile_closing_readonly(self, position: FuturesPosition, now: datetime) -> FuturesReport | None:
        """Read-only promotion of a halted CLOSING row: only once the exchange confirms the
        original close order is terminal, filled in full, AND matches this position's own side/
        posSide does it move to SETTLING and then through the normal, read-only settlement (flat
        + unique matching history). No order or algo is ever placed or cancelled here."""
        assert position.close_client_id is not None
        order = self.client.get_swap_order(position.close_client_id)
        expected_side = self._close_side(position.side)
        if (order is None or not order.terminal or order.filled != position.contracts
                or order.side != expected_side or order.pos_side != position.side):
            return None     # unconfirmed, partial, mismatched or still pending — stay CLOSING, stay halted
        self.store.update(position.id, state="SETTLING", closed_at=now.isoformat())
        fresh = self.store.active_position()
        assert fresh is not None
        return self._report("CLOSED") if self._settle(fresh, now) else None

    def _hourly_trigger(self, now: datetime) -> Trigger | None:
        key = now.strftime("%Y-%m-%dT%H")
        if now.minute < self.settings.decision_minute or self.store.get_meta("last_hour") == key:
            return None
        self.store.set_meta("last_hour", key)
        return Trigger("HOURLY", "Scheduled hourly review (the 1H candle just closed).", "ежечасный обзор")

    def _news_trigger(self, now: datetime) -> Trigger | None:
        if self.feed is None:
            return None
        signal = self.feed.next_signal(now, self.settings.min_impact)
        if signal is None:
            return None
        published = signal.published_at or signal.seen_at
        text = (f"Breaking headline ({signal.source}, classified {signal.direction}, impact {signal.impact}/3, "
                f"published {(now - published).total_seconds() / 60:.0f} min ago): {signal.text[:800]}\n"
                f"Summary: {signal.summary}")
        return Trigger("NEWS", text, f"новость: {signal.summary[:120]}")

    # --- regime (deterministic daily SMA50) -------------------------------------
    def _regime_step(self, now: datetime) -> FuturesReport | None:
        """One regime evaluation per UTC day, after 00:02; deferred while a position is
        OPENING/CLOSING/SETTLING. Transient market-data errors propagate to step()'s existing
        ERROR path (never a halt, never a trade on stale/unconfirmed data)."""
        day_key = now.date().isoformat()
        if now.hour == 0 and now.minute < 2:
            return None
        if self.store.get_meta("last_regime_day") == day_key:
            return None
        position = self.store.active_position()
        if position is not None and position.state != "OPEN":
            return None  # defer: reconciliation will settle/flatten it first
        if self.daily_closes is None:
            self._say("Режим regime требует провайдер дневных свечей")
            return self._report("ERROR")
        signal = regime_signal(self.daily_closes())
        if position is None:
            return self._regime_flat(signal, now)
        return self._regime_open(signal, position, now)

    def _regime_flat(self, signal: RegimeSignal, now: datetime) -> FuturesReport:
        day_key = now.date().isoformat()
        if signal.signal == "FLAT":
            price = self.price()
            self.store.add_decision(now=now, trigger="REGIME", action=HOLD, confidence=100,
                                    price=price, detail=self._regime_detail(signal))
            self._say(f"режим SMA50: HOLD (закрытие {signal.close})")
            self.store.set_meta("last_regime_day", day_key)
            return self._report("HOLD")
        action = OPEN_LONG if signal.signal == "LONG" else OPEN_SHORT
        price = self.price()
        decision = self._regime_decision(action, now)
        decision_id = self.store.add_decision(
            now=now, trigger="REGIME", action=decision.action, confidence=100, price=price,
            detail={**decision.detail(), **self._regime_detail(signal)})
        self._say(f"режим SMA50: {decision.action} (закрытие {signal.close})")
        status = self._open(decision, decision_id, price, self._regime_header(signal))
        # Mark the day once the action completed (opened, or cleanly rejected/voided). If
        # _open raises, the day stays pending so a crash/restart re-evaluates it.
        self.store.set_meta("last_regime_day", day_key)
        return self._report(status)

    def _regime_open(self, signal: RegimeSignal, position: FuturesPosition, now: datetime) -> FuturesReport:
        day_key = now.date().isoformat()
        if signal.signal == position.side.upper():
            price = self.price()
            self.store.add_decision(now=now, trigger="REGIME", action=HOLD, confidence=100,
                                    price=price, detail=self._regime_detail(signal))
            self._say(f"режим SMA50: HOLD ({position.side.upper()}, закрытие {signal.close})")
            self.store.set_meta("last_regime_day", day_key)
            return self._report("HOLD")
        # Target FLAT or opposite: close at market and keep the day pending so the opposite
        # entry is attempted on a later tick once the position is confirmed flat.
        self._notify(self._regime_header(signal) + "\nЗакрываю позицию по сигналу режима.")
        settled = self._close(position, "SIGNAL")
        if not settled:
            self._say("Закрытие отправлено или уже выполнено биржей; результат будет "
                      "подтверждён на следующей сверке")
        return self._report("CLOSED" if settled else "HOLD")

    @staticmethod
    def _regime_detail(signal: RegimeSignal) -> dict[str, Any]:
        return {"signal": signal.signal, "close": str(signal.close),
                "sma_now": str(signal.sma_now), "sma_prev": str(signal.sma_prev)}

    def _regime_decision(self, action: str, now: datetime) -> FuturesDecision:
        raw = FuturesDecision(action, confidence=100, leverage=1,
                              margin_pct=TARGET_NOTIONAL_FRACTION * 100,
                              stop_loss_pct=STOP_DISTANCE_PCT,
                              take_profit_pct=Decimal("0"),
                              reasons_ru=("режим SMA50",), stop_only=True)
        return apply_hard_rules(raw, settings=self.settings, has_position=False,
                                entries_today=self.store.entries_on(now.date().isoformat()))

    @staticmethod
    def _regime_header(signal: RegimeSignal) -> str:
        return (f"📐 режим SMA50: {signal.signal} (закрытие {signal.close}, "
                f"SMA50 {signal.sma_now}, SMA50-10д {signal.sma_prev})")

    # --- decision ---------------------------------------------------------------
    def _situation(self, trigger: Trigger, now: datetime, price: Decimal,
                   position: FuturesPosition | None, live: SwapPosition | None) -> str:
        equity = self.equity()
        upl = live.upl if live is not None else ZERO
        lines = [f"Trigger: {trigger.text}", "",
                 f"Book: start {self.settings.budget_usdt} USDT, realized now {equity:.2f} USDT, "
                 f"unrealized {upl:+.2f}; stop-out level {self.book_floor():.0f} USDT.",
                 f"Entries today: {self.store.entries_on(now.date().isoformat())} of "
                 f"{self.settings.max_entries_per_day}.",
                 f"BTC-USDT-SWAP price where you trade (OKX Demo, it can differ from the live market by ~1%): {price}"]
        if position is not None and position.entry_price is not None:
            held = (now - datetime.fromisoformat(position.opened_at)).total_seconds() / 3600
            lines.append(f"Open position: {position.side.upper()} {position.contracts} contracts "
                         f"({position.contracts * self.instrument().ct_val} BTC) at {position.lever}x from "
                         f"{position.entry_price}, stop {position.stop_price}, target {position.take_price}, "
                         f"liquidation {live.liq_price if live else 'n/a'}, held {held:.1f} h, "
                         f"unrealized {upl:+.2f} USDT.")
        else:
            lines.append("Open position: none (flat).")
        closed = self.store.closed_positions()[-5:]
        if closed:
            lines.append("Your last trades:")
            lines += [f"- {p.opened_at[:16]} {p.side} {p.lever}x from {p.entry_price}: {p.exit_reason}, "
                      f"PnL {p.pnl_usdt:+.2f} USDT" for p in closed]
        decisions = self.store.recent_decisions(8)
        if decisions:
            lines.append("Your recent decisions:")
            lines += [f"- {d['at'][5:16]} {d['trigger']}: {d['action']} ({d['confidence']}%) at {d['price']}"
                      for d in decisions]
        lines += ["", "Market context (live OKX market; use it for direction, not for exact levels):",
                  self.market_text(now)]
        return "\n".join(lines)

    def _decide(self, trigger: Trigger, now: datetime) -> FuturesReport:
        position = self.store.active_position()
        if position is not None and position.state != "OPEN":
            self._say(f"Решение отложено: позиция в состоянии {position.state}")
            return self._report("HOLD")
        price = self.price()
        live = self.client.get_position(position.side) if position is not None else None
        raw = self.analyst.decide(settings=self.settings,
                                  situation=self._situation(trigger, now, price, position, live))
        decision = apply_hard_rules(raw, settings=self.settings, has_position=position is not None,
                                    entries_today=self.store.entries_on(now.date().isoformat()))
        decision_id = self.store.add_decision(now=now, trigger=trigger.kind, action=decision.action,
                                              confidence=decision.confidence, price=price,
                                              detail={**decision.detail(), "asked": raw.action,
                                                      "trigger": trigger.label})
        self._say(f"{trigger.label}: {decision.action} ({decision.confidence}%)"
                  + (f" — {'; '.join(decision.reasons_ru)}" if decision.reasons_ru else ""))
        header = self._describe(trigger, raw, decision, price)
        if decision.action in (OPEN_LONG, OPEN_SHORT):
            status = self._open(decision, decision_id, price, header)
            return self._report(status)
        if decision.action == CLOSE and position is not None:
            self._notify(header + "\nЗакрываю позицию.")
            settled = self._close(position, "SIGNAL")
            if not settled:
                self._say("Закрытие отправлено или уже выполнено биржей; результат будет "
                          "подтверждён на следующей сверке")
            return self._report("CLOSED" if settled else "HOLD")
        if trigger.kind == "NEWS" or raw.action != decision.action:
            self._notify(header)
        return self._report("HOLD")

    @staticmethod
    def _describe(trigger: Trigger, raw: FuturesDecision, decision: FuturesDecision, price: Decimal) -> str:
        label = {OPEN_LONG: "ЛОНГ", OPEN_SHORT: "ШОРТ", CLOSE: "ЗАКРЫТЬ", HOLD: "ЖДАТЬ"}
        lines = [f"🧠 {trigger.label} → {label[decision.action]} (уверенность {decision.confidence}%), "
                 f"цена {price:.1f}"]
        if raw.action != decision.action:
            lines.append(f"Модель хотела {label[raw.action]}, правило: {'; '.join(decision.notes)}")
        lines += [f"• {r}" for r in decision.reasons_ru]
        if decision.lesson_ru:
            lines.append(f"Урок: {decision.lesson_ru}")
        return "\n".join(lines)

    # --- entry ------------------------------------------------------------------
    def _open(self, decision: FuturesDecision, decision_id: int, price: Decimal, header: str) -> str:
        now = self.clock()
        side = "long" if decision.action == OPEN_LONG else "short"
        instrument = self.instrument()
        if instrument.state not in ("live", "None"):
            self._say(f"Вход пропущен: инструмент в состоянии {instrument.state}")
            return "HOLD"
        lever = min(decision.leverage, int(instrument.max_lever))
        equity = self.equity()
        notional = equity * decision.margin_pct / 100 * lever
        loss_rate = decision.stop_loss_pct / 100 + 2 * TAKER_FEE
        cap = equity * self.settings.max_loss_at_stop_pct
        notes = []
        if notional * loss_rate > cap:
            notional = cap / loss_rate
            notes.append(f"размер урезан: убыток на стопе ≤ {cap:.0f} USDT")
        _, usdt = self.client.get_balances()
        if notional / lever > usdt.available * Decimal("0.9"):
            notional = usdt.available * Decimal("0.9") * lever
            notes.append("размер урезан: свободный USDT на счёте")
        contracts = _floor(notional / (price * instrument.ct_val), instrument.lot)
        if contracts < instrument.min_size:
            self._say(f"Вход пропущен: {contracts} контрактов меньше минимума {instrument.min_size}")
            return "HOLD"
        self.client.set_leverage(lever, side)
        client_id = "FT" + uuid4().hex[:30]
        position = self.store.create_opening(side=side, client_id=client_id, contracts=contracts, lever=lever,
                                             now=now, decision_id=decision_id)
        if side == "long":
            limit_price = _tick(price * (1 + self.settings.max_entry_slippage_pct), instrument.tick, ROUND_UP)
        else:
            limit_price = _tick(price * (1 - self.settings.max_entry_slippage_pct), instrument.tick, ROUND_DOWN)
        self.store.event(now, "OPEN_SENT", f"{client_id} {side} {contracts} {lever}x ioc@{limit_price}")
        try:
            self.client.place_ioc_limit(client_id=client_id, side="buy" if side == "long" else "sell",
                                        pos_side=side, contracts=contracts, limit_price=limit_price)
        except DemoApiCodeError as exc:
            self.store.update(position.id, state="VOID", exit_reason=f"REJECTED {exc.code}")
            self._say(f"Вход отклонён OKX (код {exc.code})")
            self._notify(header + f"\nOKX отклонил ордер (код {exc.code}).")
            return "HOLD"
        order = self._wait(client_id)
        if order is None or not order.terminal:
            raise TraderError("IOC-вход не подтвердился вовремя")
        opened = self._protect(position, order, decision.stop_loss_pct, decision.take_profit_pct,
                               decision.stop_only)
        if not opened:
            self._notify(header + f"\nВход отменён: цена ушла за лимит проскальзывания ({limit_price}).")
        if opened:
            fresh = self.store.active_position()
            assert fresh is not None
            exit_text = (f"стоп {fresh.stop_price}" if decision.stop_only
                         else f"стоп {fresh.stop_price}, цель {fresh.take_price}")
            self._notify(header + ("\n" + "; ".join(notes) if notes else "") +
                         f"\nОткрыт {side.upper()} {fresh.contracts} контр. "
                         f"({fresh.contracts * instrument.ct_val} BTC) {lever}x по {fresh.entry_price}; "
                         f"{exit_text}.")
        return "OPENED" if opened else "HOLD"

    def _protect(self, position: FuturesPosition, order: SwapOrder,
                 stop_pct: Decimal, take_pct: Decimal, stop_only: bool = False) -> bool:
        if order.pos_side != position.side or order.side != ("buy" if position.side == "long" else "sell"):
            raise TraderError("Ордер входа противоречит позиции")
        if order.filled == 0:
            self.store.update(position.id, state="VOID", exit_reason="NOT_FILLED")
            self._say("Вход не исполнился")
            return False
        tick = self.instrument().tick
        sign = 1 if position.side == "long" else -1
        stop = _tick(order.avg_price * (1 - sign * stop_pct / 100), tick, ROUND_DOWN if sign > 0 else ROUND_UP)
        take_px = _tick(order.avg_price * (1 + sign * take_pct / 100), tick, ROUND_UP if sign > 0 else ROUND_DOWN)
        take = None if stop_only else take_px
        self.store.update(position.id, contracts=order.filled, entry_price=order.avg_price,
                          stop_price=stop, take_price=take)
        protect_label = "стоп-лоссом" if stop_only else "SL/TP"
        try:
            if stop_only:
                algo_id = self.client.place_stop_loss(algo_client_id="FA" + position.open_client_id[2:],
                                                      side=self._close_side(position.side),
                                                      pos_side=position.side,
                                                      contracts=order.filled, stop_loss=stop)
                algo = self.client.get_swap_algo(algo_id)
                if algo.state not in ("live", "pause"):
                    raise TraderError(f"Стоп-ордер не активен ({algo.state})")
            else:
                algo_id = self.client.place_oco(algo_client_id="FA" + position.open_client_id[2:],
                                                side=self._close_side(position.side), pos_side=position.side,
                                                contracts=order.filled, take_profit=take_px, stop_loss=stop)
                algo = self.client.get_swap_algo(algo_id)
                if algo.state not in ("live", "pause"):
                    raise TraderError(f"OCO не активен ({algo.state})")
        except (DemoError, TraderError) as exc:
            confirmed = self._emergency_close(position.id)
            if confirmed:
                raise TraderError(
                    f"Защита {protect_label} не установлена ({exc}); аварийный ордер закрытия исполнен в "
                    f"полном объёме на своей стороне — фактическая плоская позиция будет "
                    f"подтверждена по истории биржи на следующей сверке") from None
            raise TraderError(
                f"Защита {protect_label} не установлена ({exc}); аварийное закрытие НЕ подтверждено — "
                f"позиция может оставаться открытой и без защиты") from None
        self.store.update(position.id, state="OPEN", algo_id=algo_id)
        if stop_only:
            self.store.event(self.clock(), "OPEN", f"{position.side} {order.filled} @ {order.avg_price} "
                                                   f"SL {stop} algo {algo_id}")
            self._say(f"ОТКРЫТ {position.side.upper()} {order.filled} контр. по {order.avg_price}; SL {stop}")
        else:
            self.store.event(self.clock(), "OPEN", f"{position.side} {order.filled} @ {order.avg_price} "
                                                   f"SL {stop} TP {take_px} algo {algo_id}")
            self._say(f"ОТКРЫТ {position.side.upper()} {order.filled} контр. по {order.avg_price}; "
                      f"SL {stop}, TP {take_px}")
        return True

    def _emergency_close(self, position_id: int) -> bool:
        """Best-effort market close after entry/protection failed. Returns True only once the
        exchange confirms the close order is terminal and filled in full; a caller must never
        claim the position is closed on a False result — it stays CLOSING, unconfirmed.
        A DemoError/OSError at placement OR while polling the result (timeout, lost response)
        is equally inconclusive: either way the position stays CLOSING for the next reconcile."""
        position = self.store.active_position()
        if position is None or position.id != position_id:
            return False
        close_id = "FT" + uuid4().hex[:30]
        self.store.update(position.id, state="CLOSING", close_client_id=close_id, exit_reason="EMERGENCY")
        try:
            self.client.place_market(client_id=close_id, side=self._close_side(position.side),
                                     pos_side=position.side, contracts=position.contracts)
            order = self._wait(close_id)
        except (DemoError, OSError):
            return False   # order may never have reached the exchange, or its outcome is unknown
        expected_side = self._close_side(position.side)
        return (order is not None and order.terminal and order.filled == position.contracts
                and order.side == expected_side and order.pos_side == position.side)

    # --- exit ---------------------------------------------------------------------
    def _close(self, position: FuturesPosition, reason: str) -> bool:
        """Cancel the protective OCO and close at market. Returns True only once the exchange
        confirms the position flat and the close is fully booked (settled) — a False result
        (order filled but not yet booked, or the algo state unconfirmed) must never be reported
        to the owner as closed/flat, only as 'order sent/filled, settlement pending'."""
        assert position.algo_id is not None
        try:
            try:
                self.client.cancel_swap_algo(position.algo_id)
            except DemoApiCodeError:
                pass  # may have just triggered; the state below decides
            algo = self.client.get_swap_algo(position.algo_id)
        except (DemoError, OSError) as exc:
            # cancellation/state of the protective OCO is now unknown: it may be live, cancelled
            # or triggered — never guess and never place a close order on top of that uncertainty
            raise TraderError(
                f"Не удалось подтвердить отмену OCO перед закрытием ({exc}); "
                f"состояние защиты неизвестно") from None
        if algo.state == "effective":
            self._say("OCO сработал одновременно с решением закрыть; сверка на следующем тике")
            self.store.update(position.id, state="SETTLING", closed_at=self.clock().isoformat())
            return False
        if algo.state != "canceled":
            raise TraderError(f"Не удалось снять OCO перед закрытием ({algo.state})")
        close_id = "FT" + uuid4().hex[:30]
        self.store.update(position.id, state="CLOSING", close_client_id=close_id, exit_reason=reason)
        self.store.event(self.clock(), "CLOSE_SENT", f"{close_id} {reason}")
        try:
            self.client.place_market(client_id=close_id, side=self._close_side(position.side),
                                     pos_side=position.side, contracts=position.contracts)
            order = self._wait(close_id)
        except (DemoError, OSError) as exc:
            # the protective OCO is already cancelled by this point: an unconfirmed close order
            # (lost response, timeout, OSError) must never be reported as a plain ERROR — it
            # leaves the position exposed with no SL/TP
            raise TraderError(
                f"OCO снят, но ордер закрытия не подтверждён ({exc}); "
                f"позиция может остаться без защиты") from None
        if order is None or not order.terminal or order.filled != position.contracts:
            raise TraderError("Рыночное закрытие не подтвердилось полностью")
        expected_side = self._close_side(position.side)
        if order.side != expected_side or order.pos_side != position.side:
            raise TraderError(
                f"Ордер закрытия не соответствует позиции (side={order.side}/{order.pos_side}, "
                f"ожидалось {expected_side}/{position.side})")
        self.store.update(position.id, state="SETTLING", closed_at=self.clock().isoformat())
        fresh = self.store.active_position()
        if fresh is None:
            return False
        return self._settle(fresh, self.clock())

    def close_now(self) -> FuturesReport:
        """Owner-requested exit at market."""
        self._lines = []
        try:
            now = self.clock()
            self._reconcile(now)
            position = self.store.active_position()
            if position is None:
                self._say("Открытой позиции нет")
                return self._report("HOLD")
            if position.state != "OPEN":
                raise TraderError(f"Позиция в состоянии {position.state}; закрыть вручную нельзя")
            settled = self._close(position, "MANUAL")
            if not settled:
                self._say("Закрытие отправлено или уже выполнено биржей; результат будет "
                          "подтверждён на следующей сверке")
            return self._report("CLOSED" if settled else "HOLD")
        except TraderError as exc:
            return self._halt(str(exc))
        except OrderUncertain as exc:
            return self._halt(f"Неопределённый результат торгового запроса: {exc}")
        except (DemoError, OSError) as exc:
            self._say(f"Закрытие не выполнено: {exc}")
            return self._report("ERROR")

    # --- reconciliation -------------------------------------------------------------
    def _reconcile(self, now: datetime) -> bool:
        """Bring the journal in line with OKX; True when a position was closed."""
        position = self.store.active_position()
        if position is None:
            return False
        age = now - datetime.fromisoformat(position.opened_at)
        if position.state == "OPENING":
            order = self.client.get_swap_order(position.open_client_id)
            if order is None or not order.terminal:
                if age < PENDING_GRACE:
                    return False
                if order is None:
                    self.store.update(position.id, state="VOID", exit_reason="NOT_PLACED")
                    self._say("Незавершённый вход не дошёл до OKX; запись аннулирована")
                    return False
                raise TraderError("Рыночный вход не завершился")
            if order.filled == 0:
                self.store.update(position.id, state="VOID", exit_reason="NOT_FILLED")
                return False
            raise TraderError("Вход исполнен, но защита не подтверждена после перезапуска")
        if position.state == "CLOSING":
            assert position.close_client_id is not None
            order = self.client.get_swap_order(position.close_client_id)
            if order is None or not order.terminal:
                raise TraderError("Состояние закрытия позиции неизвестно")
            expected_side = self._close_side(position.side)
            if (order.filled != position.contracts or order.side != expected_side
                    or order.pos_side != position.side):
                raise TraderError(
                    f"Ордер закрытия подтверждён частично или не соответствует позиции "
                    f"(заполнено {order.filled} из {position.contracts})")
            self.store.update(position.id, state="SETTLING", closed_at=now.isoformat())
            position = self.store.active_position()
            assert position is not None
        if position.state == "SETTLING":
            return self._settle(position, now)
        # OPEN
        live = self.client.get_position(position.side)
        if live is None:
            self.store.update(position.id, state="SETTLING", closed_at=now.isoformat())
            fresh = self.store.active_position()
            assert fresh is not None
            return self._settle(fresh, now)
        if live.contracts != position.contracts:
            raise TraderError(f"На бирже {live.contracts} контрактов вместо {position.contracts}")
        assert position.algo_id is not None
        algo = self.client.get_swap_algo(position.algo_id)
        if algo.state not in ("live", "pause", "effective"):
            raise TraderError(f"Защитный OCO в состоянии {algo.state}; позиция может быть без защиты")
        if algo.state in ("live", "pause") and self.equity() + live.upl <= self.book_floor():
            triggering_equity = self.equity() + live.upl    # the actual number that tripped the stop
            now_halt = self.clock()
            # Persist the non-resumable halt and its event BEFORE the first exchange action below
            # (the forced close). If persistence itself fails, stop here — surface the error and
            # retry on the next tick — rather than act on the exchange with no durable record of
            # the breach. Once persisted, even a crash mid-_close (not just a caught TraderError)
            # leaves BOOK_STOP in place after a restart, and no later failure here or in a manual
            # close (see `_halt`) may overwrite it.
            self.store.persist_book_stop(now_halt, triggering_equity)
            try:
                closed = self._close(position, "BOOK_STOP")
            except TraderError as exc:
                closed = False
                self._say(f"СТОП КНИГИ: закрытие не подтверждено ({exc})")
            if closed:
                self._notify(f"СТОП КНИГИ: капитал упал до {triggering_equity:.2f} USDT "
                             f"(порог {self.book_floor():.0f}). Позиция закрыта, эксперимент остановлен.")
                self._say("СТОП КНИГИ: позиция закрыта, торговля остановлена")
            else:
                self._notify(f"СТОП КНИГИ: капитал упал до {triggering_equity:.2f} USDT "
                             f"(порог {self.book_floor():.0f}). Закрытие ещё не подтверждено как "
                             f"полностью выполненное; торговля остановлена без возможности возобновления.")
                self._say("СТОП КНИГИ: закрытие не подтверждено, торговля остановлена до проверки")
            return closed
        return False

    def _settle(self, position: FuturesPosition, now: datetime) -> bool:
        opened_at = datetime.fromisoformat(position.opened_at)
        started = datetime.fromisoformat(position.closed_at or now.isoformat())
        live = self.client.get_position(position.side)
        if live is not None:
            if now - started > SETTLE_TIMEOUT:
                raise TraderError("Биржа показывает всё ещё открытую позицию при расчёте закрытия")
            return False
        # `started` (the first local SETTLING timestamp), not `now`, bounds the exchange's close time:
        # `now` keeps advancing on every retry/replay tick and would let an unrelated trade opened or
        # closed days later slip through just because it still lies in the past relative to `now`.
        row = self.client.closed_position(position.side, opened_at, started + timedelta(seconds=60))
        if row is None:
            if now - started > SETTLE_TIMEOUT:
                raise TraderError("Закрытая позиция не появилась в истории OKX")
            return False
        c_ms, u_ms = _ms_int(row.get("cTime")), _ms_int(row.get("uTime"))
        if c_ms is None or u_ms is None:
            raise TraderError("OKX вернул закрытие с некорректным временем")
        raw_open_px = row.get("openAvgPx")
        if raw_open_px is not None and position.entry_price is not None:
            open_px = _dec(raw_open_px, "openAvgPx")
            if open_px != position.entry_price:
                raise TraderError(f"Цена входа в истории OKX {open_px} не совпадает с {position.entry_price}")
        raw_close_size = row.get("closeTotalPos")
        if raw_close_size is None:
            raise TraderError("OKX не вернул размер закрытой позиции")
        close_size = _dec(raw_close_size, "closeTotalPos")
        if close_size != position.contracts:
            raise TraderError(f"Размер закрытия {close_size} не совпадает с позицией {position.contracts}")
        raw_pnl = row.get("realizedPnl")
        if raw_pnl is None:
            raise TraderError("OKX не вернул realizedPnl закрытой позиции")
        pnl = _dec(raw_pnl, "realizedPnl", signed=True)
        raw_close_px = row.get("closeAvgPx")
        if raw_close_px is None:
            raise TraderError("OKX не вернул цену закрытия")
        close_px = _dec(raw_close_px, "closeAvgPx")
        if close_px <= 0:
            raise TraderError("OKX вернул некорректную цену закрытия")
        reason = position.exit_reason
        row_type = str(row.get("type"))
        if row_type == "3":
            reason = "LIQUIDATION"
        elif row_type == "6":
            reason = "ADL"
        elif reason is None and position.algo_id:
            algo = self.client.get_swap_algo(position.algo_id)
            reason = {"tp": "TAKE_PROFIT", "sl": "STOP_LOSS"}.get(algo.actual_side, "EXCHANGE")
            if algo.state in ("live", "pause"):
                if self.store.get_meta("halted") is not None:
                    # halted: read-only only — never cancel/POST, even to tidy up an orphan OCO
                    reason = "EXTERNAL"
                    self._say("Обнаружен активный защитный OCO по уже закрытой позиции; трейдер "
                             "остановлен — отмена НЕ выполнена, требуется ручная проверка")
                    self._notify("Позиция закрыта биржей, но защитный OCO всё ещё активен. Трейдер "
                                "остановлен: отмена НЕ выполнена автоматически — снимите OCO вручную "
                                "и проверьте счёт.")
                else:
                    self.client.cancel_swap_algo(position.algo_id)   # closed by hand on OKX: drop the orphan
                    reason = "EXTERNAL"
        reason = reason or "EXCHANGE"
        forced = reason in ("LIQUIDATION", "ADL")
        close_time = datetime.fromtimestamp(u_ms / 1000, tz=timezone.utc).isoformat()
        halt_reason = f"{now.isoformat()} {reason}" if forced else None
        booked = self.store.close_position(
            position.id, now=now, closed_at=close_time, pnl_usdt=pnl.quantize(Decimal("0.00000001")),
            exit_reason=reason, close_detail=f"{reason} {position.side} @ {close_px} pnl {pnl}",
            halt_reason=halt_reason)
        if not booked:
            self._say("Закрытие уже учтено ранее; повторный тик пропущен")
            return False
        label = {"TAKE_PROFIT": "цель", "STOP_LOSS": "стоп-лосс", "SIGNAL": "решение трейдера",
                 "BOOK_STOP": "стоп книги", "MANUAL": "команда владельца", "LIQUIDATION": "ЛИКВИДАЦИЯ",
                 "ADL": "ADL", "EMERGENCY": "аварийное закрытие", "EXTERNAL": "закрыта вне бота"}.get(reason, reason)
        self._say(f"ЗАКРЫТ {position.side.upper()} ({label}) по {close_px}; PnL {pnl:+.2f} USDT")
        self._notify(f"Закрыт {position.side.upper()} ({label}) по {close_px}. PnL {pnl:+.2f} USDT "
                     f"(с комиссиями и фандингом). Книга {self.equity():.2f} USDT.")
        if forced:
            self._say(f"HALTED: {reason}")
            self._notify(f"ОСТАНОВКА. Биржа принудительно закрыла позицию ({label}). Новые сделки "
                         f"запрещены до ручной проверки и команды --futures-resume.")
        return True


def resume(store: FuturesStore, phrase: str, now: datetime) -> bool:
    """Atomically re-validate eligibility and clear the halt in a single BEGIN IMMEDIATE
    transaction. The old code read `halted`, counted BOOK_STOP events, read the active position
    and only then wrote the clear/RESUME event as *separate* `_db()` transactions; a concurrent
    `step()` could persist a fresh BOOK_STOP halt (or a new active/SETTLING row) in the gap
    between those reads and the write, and this call would still clear the halt it had already
    judged resumable before the race. Doing every check, the conditional clear and the RESUME
    event inside one transaction closes that window: SQLite's writer lock held by BEGIN IMMEDIATE
    serializes this against any other `_db()` writer on the same file for its whole duration."""
    if phrase != RESUME_PHRASE:
        return False
    with store._db() as db:
        row = db.execute("SELECT value FROM meta WHERE key='halted'").fetchone()
        halted = None if row is None else row["value"]
        if halted is None or "BOOK_STOP" in halted:
            return False     # the book stop ends the experiment; it is not resumable
        book_stops = db.execute("SELECT COUNT(*) FROM events WHERE kind='BOOK_STOP'").fetchone()[0]
        if book_stops > 0:
            # A book breach happened even if its own halt reason lost the TOCTOU race against a
            # concurrent generic `_halt()` call and so never made it into the `halted` text itself:
            # `persist_book_stop` always logs a BOOK_STOP event unconditionally, win or lose. Once
            # any such event exists, the experiment is over for good — never resumable on a
            # reason-string technicality.
            return False
        active_rows = db.execute(
            "SELECT id FROM positions WHERE state IN ('OPENING','OPEN','CLOSING','SETTLING')").fetchall()
        if len(active_rows) > 1:
            raise TraderError("В журнале больше одной активной позиции фьючерса")
        if active_rows:
            return False     # any local active row (OPENING/OPEN/CLOSING/SETTLING) means exposure
                              # is not yet confirmed flat — never resume while uncertain
        db.execute("DELETE FROM meta WHERE key='halted'")
        db.execute("INSERT INTO events(at, kind, detail) VALUES(?, 'RESUME', 'manual')", (now.isoformat(),))
        return True


def run_forever(trader: FuturesTrader, *, on_report: Callable[[FuturesReport], None],
                on_heartbeat: Callable[[bool], None], tick: float = 2.0,
                sleeper: Callable[[float], None] = time.sleep) -> None:
    last_beat = 0.0
    errors = 0
    while True:
        report = trader.step()
        if report is not None:
            on_report(report)
            errors = errors + 1 if report.status == "ERROR" else 0
        if time.monotonic() - last_beat >= 60:
            on_heartbeat(errors < 3)
            last_beat = time.monotonic()
        sleeper(tick)


def _position_line(active: FuturesPosition) -> str:
    """One-line position summary; stop-only positions show no take-profit leg."""
    take = "" if active.take_price is None else f", TP {active.take_price}"
    return (f"{active.state} {active.side.upper()} {active.contracts} контр. {active.lever}x "
            f"от {active.entry_price}, SL {active.stop_price}{take}")


def summary_lines(store: FuturesStore, settings: FuturesSettings, price: Decimal | None) -> list[str]:
    """Book, trades and the buy-and-hold comparison for status and reports."""
    closed = store.closed_positions()
    pnl = sum(((p.pnl_usdt or ZERO) for p in closed), ZERO)
    equity = settings.budget_usdt + pnl
    halted = store.get_meta("halted")
    active = store.active_position()
    wins = sum(1 for p in closed if (p.pnl_usdt or 0) > 0)
    lines = [f"  стратегия: {settings.strategy}",
             f"  статус: {'HALTED — ' + halted if halted else 'работает'}",
             f"  книга {equity:.2f} USDT из {settings.budget_usdt} ({(equity / settings.budget_usdt - 1) * 100:+.1f}%), "
             f"сделок {len(closed)} (прибыльных {wins})",
             "  позиция: " + ("нет" if active is None else _position_line(active))]
    start = store.get_meta("start_price")
    if start and price:
        hold = (price / Decimal(start) - 1) * 100
        lines.append(f"  для сравнения: BTC на Demo-рынке с начала эксперимента {hold:+.1f}% "
                     f"(с {Decimal(start):.0f} до {price:.0f})")
    reasons: dict[str, int] = {}
    for p in closed:
        reasons[p.exit_reason or "?"] = reasons.get(p.exit_reason or "?", 0) + 1
    if reasons:
        lines.append("  выходы: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())))
    counts = store.decision_counts()
    if counts:
        lines.append("  решения: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return lines
