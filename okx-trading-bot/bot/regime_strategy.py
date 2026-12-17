"""Deterministic daily SMA50 long/short regime strategy (pure, offline).

Pure stdlib + ``decimal`` only: no network, no trading/exchange client, no
credential access. This module turns fully-closed, UTC-aligned daily candles
into a single signal used by the Demo futures trader behind the (default OFF)
``OKX_FUTURES_STRATEGY=regime`` flag.

The formula is the exact ``bot.regime_paper`` hypothesis, unchanged:

    LONG  if last close > SMA50 and SMA50 is rising over the last 10 days
    SHORT if last close < SMA50 and SMA50 is falling over the last 10 days
    FLAT  otherwise

where ``sma_now`` is the mean of the last 50 closes and ``sma_prev`` is the
mean of the 50 closes *ending 10 days earlier*. The two 50-day windows DO
overlap (by 40 of their 50 days); they differ only in the oldest 10 vs. the
newest 10 days, which is exactly what makes ``sma_prev`` a 10-day-lagged
trend reference for ``sma_now`` rather than an independent average. Only
fully-confirmed daily candles are ever consulted; anything unconfirmed,
misaligned, non-positive or non-finite is rejected rather than traded on.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Sequence

SMA_PERIOD = 50
TREND_LOOKBACK = 10
TARGET_NOTIONAL_FRACTION = Decimal("0.5")
STOP_DISTANCE_PCT = Decimal("2")
# The reviewed regime_paper has no take-profit leg: entries are protected by a
# stop-loss-only conditional algo and exit on the next signal (or the stop), so
# there is deliberately no TAKE_DISTANCE_PCT constant here.

DAY_MS = 86_400_000
_MIN_CLOSES = SMA_PERIOD + TREND_LOOKBACK  # 60: first index with a decision


@dataclass(frozen=True)
class DailyClose:
    day: date
    close: Decimal


@dataclass(frozen=True)
class RegimeSignal:
    """The daily decision plus the numbers that produced it (immutable)."""

    signal: str          # "LONG" | "SHORT" | "FLAT"
    last_day: date
    close: Decimal
    sma_now: Decimal
    sma_prev: Decimal


def parse_confirmed_daily_closes(rows) -> list[DailyClose]:
    """Parse OKX ``/market/candles`` (bar ``1Dutc``) rows into ascending daily closes.

    Each row is a list/tuple of ``len >= 9``; ``row[8] == "1"`` marks a fully
    confirmed candle (a ``"0"`` is today's still-open candle and is skipped,
    never traded). Kept rows must be UTC-aligned to midnight, have a positive
    finite close, and — once sorted ascending — form a strict one-day sequence
    with no gaps or duplicates. At least 60 confirmed candles are required.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("дневные свечи OKX: ожидался список строк")
    closes: list[DailyClose] = []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) < 9:
            raise ValueError(f"дневная свеча {i}: некорректная строка")
        if row[8] != "1":
            continue  # unconfirmed (in-progress) candle — never traded on
        try:
            ts = int(row[0])
        except (TypeError, ValueError):
            raise ValueError(f"дневная свеча {i}: некорректный ts") from None
        if ts % DAY_MS != 0:
            raise ValueError(f"дневная свеча {i}: ts не выровнен по UTC-полуночи")
        try:
            close = Decimal(str(row[4]))
        except (InvalidOperation, ValueError):
            raise ValueError(f"дневная свеча {i}: некорректная цена закрытия") from None
        if not close.is_finite() or close <= 0:
            raise ValueError(f"дневная свеча {i}: цена закрытия должна быть конечной и положительной")
        day = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).date()
        closes.append(DailyClose(day=day, close=close))
    closes.sort(key=lambda c: c.day)
    for prev, cur in zip(closes, closes[1:]):
        if cur.day - prev.day != timedelta(days=1):
            raise ValueError("дневные свечи: пропуск или дубликат дня")
    if len(closes) < _MIN_CLOSES:
        raise ValueError(
            f"нужно ≥{_MIN_CLOSES} подтверждённых дневных свечей, получено {len(closes)}"
        )
    return closes


def regime_signal(closes: Sequence[DailyClose]) -> RegimeSignal:
    """Compute the regime signal for the most recent close (exact paper formula)."""
    n = len(closes)
    if n < _MIN_CLOSES:
        raise ValueError(
            f"нужно ≥{_MIN_CLOSES} подтверждённых дневных свечей для сигнала, получено {n}"
        )
    prices = [c.close for c in closes]
    last = closes[-1]
    period = Decimal(SMA_PERIOD)
    sma_now = sum(prices[-SMA_PERIOD:], Decimal(0)) / period
    sma_prev = sum(prices[-(SMA_PERIOD + TREND_LOOKBACK):-TREND_LOOKBACK], Decimal(0)) / period
    close = last.close
    if close > sma_now and sma_now > sma_prev:
        sig = "LONG"
    elif close < sma_now and sma_now < sma_prev:
        sig = "SHORT"
    else:
        sig = "FLAT"
    return RegimeSignal(sig, last.day, close, sma_now, sma_prev)


def signal_for(closes: Sequence[DailyClose]) -> str:
    """The regime signal string ("LONG"/"SHORT"/"FLAT") for the latest close."""
    return regime_signal(closes).signal
