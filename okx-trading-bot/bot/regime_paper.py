"""Offline BTC-USDT-SWAP long/short regime research bot and backtester.

Pure stdlib, no network access, no trading/exchange client, no credential
access, and this module never commits anything to version control.
Funding payments are explicitly NOT modeled (paper/offline research only).

Hypothesis (fixed, not optimized):
    LONG  if today's close > SMA50 and SMA50 is rising over the last 10 days
    SHORT if today's close < SMA50 and SMA50 is falling over the last 10 days
    FLAT  otherwise

Decisions use only fully-closed daily candles; the resulting signal is acted
on at the *next* day's open (no look-ahead). Sizing targets 50% of equity as
notional (no leverage) with a fixed quantity set at entry. A simple 1%-of-
equity stop (== 2% adverse price move at 50% notional) is checked every day
before any favorable intrabar move is considered; an adverse overnight gap
through the stop is filled at that day's (worse) open. Commission (5bps) +
slippage (5bps) = 10bps per side is charged on every entry, every exit,
and both legs of a same-day reversal.

Strict same-day chronology (no time travel) for a position carried into
today:
  1. Gap-stop check using ONLY today's open. If the open already gapped
     through the stop, the carried position is closed at that (worse) open
     and same-direction re-entry is suppressed for the rest of today (a
     stop-out cannot be immediately re-opened using information -- today's
     low/high -- that, chronologically, has not happened yet at the open).
  2. Execute yesterday's closed-candle signal (exit/hold/reversal) at
     today's open. A signal-driven exit/flip takes priority over any stop
     that might trigger later in the day: if the signal says to be flat (or
     reversed) today, the position is gone at the open and today's low/high
     is never consulted for it.
  3. Exactly one intraday stop check, using today's low/high, against
     *whatever position exists after step 2* -- a carried position that
     survived the gap check, or a brand-new position opened in step 2. A
     stop can therefore still fire the same day a new/reversed position was
     opened, but never causes a same-day re-entry in the same direction.

Usage:
    python3 -m bot.regime_paper PATH.csv

Input CSV: header exactly "ts,open,high,low,close". ts is an integer UTC
day-epoch in milliseconds for a completed daily candle, strictly ascending
with no gaps (consecutive rows exactly one day apart). Any violation of the
schema or OHLC consistency is rejected with a clear error.
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional

DAY_MS = 86_400_000
SMA_PERIOD = 50
TREND_LOOKBACK = 10
WARMUP = SMA_PERIOD - 1 + TREND_LOOKBACK  # 59: first index with a decision
TARGET_FRACTION = 0.5                      # of equity, as notional, no leverage
STOP_EQUITY_FRACTION = 0.01                # 1% equity stop
STOP_PRICE_FRACTION = STOP_EQUITY_FRACTION / TARGET_FRACTION  # 2% price move
COST_RATE = 0.0005 + 0.0005                # 5bps commission + 5bps slippage / side
STARTING_EQUITY = 10_000.0

# ---- Hypothetical funding-rate sensitivity bands (disclosure only) -------
# These bands are a clearly-labeled, HYPOTHETICAL "what if funding always
# went against us" sensitivity overlay. They are NOT a claim about actual
# historical OKX funding rates (which are not fetched/used anywhere in this
# offline module), and they never change the strategy's signals, entries,
# exits, or stops -- they are computed once, after simulate(), purely as a
# post-hoc cost subtracted from the (unchanged) base-case trades/equity for
# reporting. "Adverse" means the assumed funding direction always costs the
# position money, for BOTH a long and a short position, which is the
# conservative (worst-plausible, not expected) assumption since real
# perpetual-swap funding can be positive or negative for either side.
#
# Timing assumption: perpetual swaps typically settle funding every 8
# hours (3 times/day). This module only has daily OHLC candles with no
# intraday open/close clock time, so there is no way to know how many of a
# day's three funding timestamps a position actually spanned. The
# conservative (adverse-biased) assumption applied here is to bill a FULL
# day's 3 funding periods for every calendar day a position has ANY
# exposure, including the entry day and the exit day even when the entry
# and exit are the same day (a "partial day" is never billed less than a
# full day). This over-counts rather than under-counts, consistent with
# the "adverse" framing.
FUNDING_PERIOD_HOURS = 8
FUNDING_PERIODS_PER_DAY = 24 // FUNDING_PERIOD_HOURS  # 3
FUNDING_SENSITIVITY_BPS = (1, 3)  # bps per 8h period, on absolute notional

USAGE = "Usage: python3 -m bot.regime_paper PATH.csv"


class InputError(ValueError):
    """Raised when the input CSV fails validation."""


class Candle:
    __slots__ = ("ts", "o", "h", "l", "c")

    def __init__(self, ts: int, o: float, h: float, l: float, c: float):
        self.ts, self.o, self.h, self.l, self.c = ts, o, h, l, c

    def __repr__(self):  # pragma: no cover - debug aid only
        return f"Candle({self.ts},{self.o},{self.h},{self.l},{self.c})"


class Trade:
    def __init__(self, side: str, entry_idx: int, entry_price: float, qty: float,
                 entry_cost: float):
        self.side = side
        self.entry_idx = entry_idx
        self.entry_price = entry_price
        self.qty = qty
        self.entry_cost = entry_cost
        self.exit_idx: Optional[int] = None
        self.exit_price: Optional[float] = None
        self.reason: Optional[str] = None
        self.pnl: Optional[float] = None


class _Position:
    def __init__(self, side, qty, entry_price, stop_price, entry_idx):
        self.side = side
        self.qty = qty
        self.entry_price = entry_price
        self.stop_price = stop_price
        self.entry_idx = entry_idx


# ---------------------------------------------------------------- parsing --

def read_candles(path: str) -> List[Candle]:
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise InputError("empty file")
        if header != ["ts", "open", "high", "low", "close"]:
            raise InputError(f"bad header, expected ts,open,high,low,close got {header}")
        rows = list(reader)
    if not rows:
        raise InputError("no data rows")

    candles: List[Candle] = []
    for n, row in enumerate(rows):
        if len(row) != 5:
            raise InputError(f"row {n}: expected 5 columns, got {len(row)}")
        ts_raw, o_raw, h_raw, l_raw, c_raw = row
        if not _is_int_str(ts_raw):
            raise InputError(f"row {n}: ts must be an integer, got {ts_raw!r}")
        ts = int(ts_raw)
        try:
            o, h, l, c = (float(x) for x in (o_raw, h_raw, l_raw, c_raw))
        except ValueError:
            raise InputError(f"row {n}: non-numeric OHLC value")
        for name, v in (("open", o), ("high", h), ("low", l), ("close", c)):
            if v != v or v in (float("inf"), float("-inf")):
                raise InputError(f"row {n}: non-finite {name}")
            if v <= 0:
                raise InputError(f"row {n}: non-positive {name}")
        if h < o or h < c or h < l or l > o or l > c or l > h:
            raise InputError(f"row {n}: inconsistent OHLC (high/low out of range)")
        candles.append(Candle(ts, o, h, l, c))

    if candles[0].ts % DAY_MS != 0:
        raise InputError("ts of the first row is not aligned to a UTC day boundary")
    for n in range(1, len(candles)):
        gap = candles[n].ts - candles[n - 1].ts
        if gap != DAY_MS:
            raise InputError(
                f"row {n}: non-contiguous/non-ascending ts (gap={gap}ms, expected {DAY_MS}ms)"
            )
    return candles


def _is_int_str(s: str) -> bool:
    s = s.strip()
    if s.startswith(("+", "-")):
        s = s[1:]
    return s.isdigit() and s != ""


# ---------------------------------------------------------------- signals --

def generate_signals(candles: List[Candle]) -> List[str]:
    """One signal per candle, decided only from closes up to that index."""
    closes = [c.c for c in candles]
    n = len(closes)
    signals = ["FLAT"] * n
    for i in range(WARMUP, n):
        sma_now = _sma(closes, i)
        sma_prev = _sma(closes, i - TREND_LOOKBACK)
        if closes[i] > sma_now and sma_now > sma_prev:
            signals[i] = "LONG"
        elif closes[i] < sma_now and sma_now < sma_prev:
            signals[i] = "SHORT"
        else:
            signals[i] = "FLAT"
    return signals


def _sma(closes: List[float], idx: int) -> float:
    window = closes[idx - SMA_PERIOD + 1: idx + 1]
    return sum(window) / SMA_PERIOD


# --------------------------------------------------------------- backtest --

def _cost(qty: float, price: float, rate: float) -> float:
    return qty * price * rate


def simulate(candles: List[Candle], signals: List[str], cost_rate: float = COST_RATE,
             starting_equity: float = STARTING_EQUITY) -> Dict:
    """Walk-forward day-by-day simulation. Decisions act at the next open."""
    if starting_equity != starting_equity or starting_equity in (float("inf"), float("-inf")):
        raise InputError(f"starting_equity must be a finite number, got {starting_equity!r}")
    if starting_equity <= 0:
        raise InputError(
            f"starting_equity must be positive (a wiped-out/negative account cannot start "
            f"trading), got {starting_equity!r}"
        )
    n = len(candles)
    equity = starting_equity
    position: Optional[_Position] = None
    current_trade: Optional[Trade] = None
    trades: List[Trade] = []
    equity_curve: List[tuple] = []  # (ts, mark-to-market equity) at daily close
    insolvent = False
    insolvent_idx: Optional[int] = None

    def close_position(exit_idx: int, exit_price: float, reason: str):
        nonlocal equity, position, current_trade, insolvent, insolvent_idx
        sign = 1.0 if position.side == "LONG" else -1.0
        gross = position.qty * (exit_price - position.entry_price) * sign
        exit_cost = _cost(position.qty, exit_price, cost_rate)
        equity += gross - exit_cost
        current_trade.exit_idx = exit_idx
        current_trade.exit_price = exit_price
        current_trade.reason = reason
        current_trade.pnl = gross - current_trade.entry_cost - exit_cost
        trades.append(current_trade)
        position = None
        current_trade = None
        # Insolvency: a wiped-out account cannot keep trading, and a
        # negative equity figure must never be used to size a future
        # position (that would silently flip a negative qty -- "shorting"
        # the next trade by accident -- and imply an impossible recovery
        # from a blown account). Once equity is zero or below, floor it at
        # 0.0 and latch the halt permanently; it is never un-set below.
        if equity <= 0:
            if not insolvent:
                insolvent = True
                insolvent_idx = exit_idx
            equity = 0.0

    for k in range(1, n):
        candle = candles[k]

        # Permanently halted: insolvency already declared on an earlier
        # day. No gap-stop check, no signal execution, no new entries, no
        # intraday stop -- equity stays floored at 0.0 for every remaining
        # day. Trading never resumes.
        if insolvent:
            equity_curve.append((candle.ts, 0.0))
            continue

        # 1. Gap-stop check for a position carried into today, using ONLY
        #    today's open (no low/high here -- that would be time travel:
        #    peeking at the rest of the day before the open has even been
        #    acted on). An adverse gap through the stop is filled at the
        #    (worse) open, and same-direction re-entry is suppressed today.
        gap_stopped_side: Optional[str] = None
        if position is not None:
            sp = position.stop_price
            if position.side == "LONG" and candle.o <= sp:
                gap_stopped_side = position.side
                close_position(k, candle.o, "stop_gap")
            elif position.side == "SHORT" and candle.o >= sp:
                gap_stopped_side = position.side
                close_position(k, candle.o, "stop_gap")

        # The gap-stop close above may itself have wiped the account out.
        # A same-day reversal must NOT be allowed to re-open a position
        # (using a negative/zero equity figure to size it) just because
        # the signal says so later in this same step -- insolvency halts
        # trading immediately, including the reversal that would otherwise
        # happen right below.
        if insolvent:
            equity_curve.append((candle.ts, 0.0))
            continue

        # 2. Act on yesterday's closed-day decision at today's open.
        #    A signal-driven exit/flip takes priority over any stop that
        #    might fire later today; same-direction re-entry right after a
        #    gap-stop on this same day is explicitly suppressed.
        desired = signals[k - 1]
        current_side = position.side if position is not None else "FLAT"
        if desired != current_side:
            if position is not None:
                close_position(k, candle.o, "signal_flip")
            # The signal-flip close above may also have wiped the account
            # out; do not open a new/reversed position on a dead account.
            if insolvent:
                equity_curve.append((candle.ts, 0.0))
                continue
            if desired != "FLAT" and desired != gap_stopped_side:
                entry_price = candle.o
                qty = (TARGET_FRACTION * equity) / entry_price
                entry_cost = _cost(qty, entry_price, cost_rate)
                equity -= entry_cost
                stop_mult = (1 - STOP_PRICE_FRACTION) if desired == "LONG" else (1 + STOP_PRICE_FRACTION)
                stop_price = entry_price * stop_mult
                position = _Position(desired, qty, entry_price, stop_price, k)
                current_trade = Trade(desired, k, entry_price, qty, entry_cost)

        # 3. Exactly one intraday stop check, using today's low/high, for
        #    whatever position exists now -- carried-and-survived-the-gap,
        #    or brand new/reversed in step 2. This cannot cause a same-day
        #    re-entry: a stop-out here simply leaves the position flat for
        #    the rest of today.
        if position is not None:
            sp = position.stop_price
            if position.side == "LONG" and candle.l <= sp:
                close_position(k, sp, "stop_intrabar")
            elif position.side == "SHORT" and candle.h >= sp:
                close_position(k, sp, "stop_intrabar")

        # 4. Mark equity at today's close for the daily equity curve.
        if insolvent:
            mark_equity = 0.0
        elif position is not None:
            sign = 1.0 if position.side == "LONG" else -1.0
            unrealized = position.qty * (candle.c - position.entry_price) * sign
            mark_equity = equity + unrealized
        else:
            mark_equity = equity
        equity_curve.append((candle.ts, mark_equity))

    # Force a final close for valuation: no position is left unresolved.
    if position is not None and not insolvent:
        close_position(n - 1, candles[-1].c, "final_close")
        if equity_curve:
            equity_curve[-1] = (candles[-1].ts, 0.0 if insolvent else equity)

    return {
        "trades": trades,
        "equity_curve": equity_curve,
        "final_equity": equity,
        "starting_equity": starting_equity,
        "insolvent": insolvent,
        "insolvent_idx": insolvent_idx,
    }


# ----------------------------------------------------------------- stats --

def max_drawdown(equity_curve: List[tuple]) -> float:
    """Max drawdown measured on daily-close equity marks (fraction, not %)."""
    peak = None
    mdd = 0.0
    for _, eq in equity_curve:
        if peak is None or eq > peak:
            peak = eq
        if peak:
            dd = (peak - eq) / peak
            if dd > mdd:
                mdd = dd
    return mdd


def funding_sensitivity(candles: List[Candle], trades: List[Trade],
                         equity_curve: List[tuple], starting_equity: float,
                         rate_bps: float) -> Dict:
    """Hypothetical ADVERSE funding sensitivity overlay for one bps band.

    This is a disclosure-only "what if" layer applied AFTER an unchanged
    simulate() run -- it never touches signals, entries, exits, or stops
    (no strategy change). It charges ``rate_bps`` per 8h funding period on
    each trade's absolute notional (``qty * entry_price``, the same fixed
    notional the strategy actually held), for every calendar day the trade
    had exposure (including the entry day and the exit day, conservatively
    billed as a full day each even for a same-day round trip -- see the
    module-level comment for the timing/partial-day rationale). The
    assumed funding direction always opposes the position, for LONG and
    for SHORT alike ("both directions" of the strategy, not a claim about
    the real sign of funding). ``rate_bps=0`` reproduces the original
    zero-funding scenario exactly (zero added cost, unchanged equity).

    Costs are counted exactly once per trade per held day (no double
    counting across trades, and this overlay is never combined with the
    separate double-trading-costs stress case).

    Guards non-positive equity: if the hypothetical funding drain would
    push the adjusted mark-to-market equity to zero or below at some
    point, that point is flagged (``nonpositive_equity_hit`` /
    ``nonpositive_equity_idx``) and equity is floored at 0.0 from then on
    for the purpose of this sensitivity report -- this view is not a
    re-simulation of a blown account, just a bounded cost projection.
    """
    rate_per_period = rate_bps / 10_000.0
    day_cost: Dict[int, float] = {}
    long_cost = 0.0
    short_cost = 0.0
    for t in trades:
        if t.exit_idx is None:
            continue  # should not happen post-simulate(), but never crash
        notional = abs(t.qty) * t.entry_price
        per_day_cost = notional * rate_per_period * FUNDING_PERIODS_PER_DAY
        days_held = t.exit_idx - t.entry_idx + 1  # entry/exit days each billed in full
        total_trade_cost = per_day_cost * days_held
        if t.side == "LONG":
            long_cost += total_trade_cost
        else:
            short_cost += total_trade_cost
        for idx in range(t.entry_idx, t.exit_idx + 1):
            day_cost[idx] = day_cost.get(idx, 0.0) + per_day_cost

    adjusted_curve: List[tuple] = []
    cum_cost = 0.0
    nonpositive_idx: Optional[int] = None
    floored = False
    for i, (ts, eq) in enumerate(equity_curve):
        idx = i + 1  # equity_curve[i] corresponds to candles[i + 1]
        cum_cost += day_cost.get(idx, 0.0)
        adj_eq = eq - cum_cost
        if adj_eq <= 0:
            if nonpositive_idx is None:
                nonpositive_idx = idx
            adj_eq = 0.0
            floored = True
        elif floored:
            # Once genuinely blown (by this hypothetical overlay), keep the
            # report floored rather than letting a later positive mark
            # imply an impossible recovery from zero equity.
            adj_eq = 0.0
        adjusted_curve.append((ts, adj_eq))

    final_equity = adjusted_curve[-1][1] if adjusted_curve else starting_equity
    return {
        "rate_bps": rate_bps,
        "long_funding_cost": long_cost,
        "short_funding_cost": short_cost,
        "total_funding_cost": long_cost + short_cost,
        "final_equity": final_equity,
        "return_pct": (final_equity / starting_equity - 1) * 100 if starting_equity > 0 else 0.0,
        "max_drawdown_pct": max_drawdown(adjusted_curve) * 100,
        "nonpositive_equity_hit": nonpositive_idx is not None,
        "nonpositive_equity_idx": nonpositive_idx,
    }


def buy_hold_return(candles: List[Candle], start_idx: int = 0) -> float:
    """Buy & hold return from candles[start_idx].open to the last close.

    Callers comparing this to the strategy should use ``start_idx`` equal to
    the first index at which the strategy could actually act (the first
    open after warmup), so both lines start from the same tradable day.
    This benchmark is 100%-exposure and cost-free/funding-free by
    definition; it is NOT an apples-to-apples PnL comparison with the
    strategy, which targets 50% notional and pays entry/exit costs -- see
    the disclosure printed alongside it.
    """
    first_open = candles[start_idx].o
    last_close = candles[-1].c
    return (last_close - first_open) / first_open


def summarize(trades: List[Trade]) -> Dict:
    long_trades = [t for t in trades if t.side == "LONG"]
    short_trades = [t for t in trades if t.side == "SHORT"]
    stop_outs = [t for t in trades if t.reason in ("stop_gap", "stop_intrabar")]
    return {
        "long_net_pnl": sum(t.pnl for t in long_trades),
        "short_net_pnl": sum(t.pnl for t in short_trades),
        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "stop_outs": len(stop_outs),
        "total_trades": len(trades),
    }


def split_by_year(candles: List[Candle], equity_curve: List[tuple],
                   starting_equity: float) -> Dict[int, Dict]:
    year_points: Dict[int, List[float]] = {}
    year_eligible: Dict[int, int] = {}
    for i, (ts, eq) in enumerate(equity_curve):
        year = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).year
        year_points.setdefault(year, []).append(eq)
        # equity_curve[i] corresponds to candles[i + 1] (the loop in
        # simulate() starts at k=1). A day is only actually *eligible* for
        # trading -- not just present in the calendar -- once its signal
        # came from a fully warmed-up decision, i.e. candle index > WARMUP.
        # Without this, a year dominated by the 59-day warmup (e.g. a
        # dataset that starts partway through a year) reports a
        # "trading_days" count that silently includes days the strategy
        # could never have acted on.
        candle_idx = i + 1
        if candle_idx > WARMUP:
            year_eligible[year] = year_eligible.get(year, 0) + 1
    out: Dict[int, Dict] = {}
    prev_end = starting_equity
    for year in sorted(year_points):
        vals = year_points[year]
        end = vals[-1]
        out[year] = {
            "start_equity": prev_end,
            "end_equity": end,
            "return_pct": (end / prev_end - 1) * 100 if prev_end else 0.0,
            "trading_days": len(vals),
            "eligible_days": year_eligible.get(year, 0),
        }
        prev_end = end
    return out


# ------------------------------------------------------------------ report --

def build_report(path: str) -> Dict:
    candles = read_candles(path)
    if len(candles) <= WARMUP + 1:
        raise InputError(
            f"need at least {WARMUP + 2} daily candles ({WARMUP}-day warmup plus "
            f"one actionable day), got {len(candles)}"
        )
    signals = generate_signals(candles)
    base = simulate(candles, signals, COST_RATE, STARTING_EQUITY)
    stress = simulate(candles, signals, COST_RATE * 2, STARTING_EQUITY)

    def _case(result):
        return {
            **summarize(result["trades"]),
            "final_equity": result["final_equity"],
            "starting_equity": result["starting_equity"],
            "return_pct": (result["final_equity"] / result["starting_equity"] - 1) * 100,
            "max_drawdown_pct": max_drawdown(result["equity_curve"]) * 100,
            "insolvent": result.get("insolvent", False),
            "insolvent_idx": result.get("insolvent_idx"),
        }

    # The strategy's first possible action is at the open of the day right
    # after the warmup decision index (signals[:WARMUP] are always FLAT, so
    # the earliest non-forced signal is signals[WARMUP], acted at the open
    # of candles[WARMUP + 1]). The benchmark must start there too, or it
    # silently benefits from warmup days the strategy could never trade.
    benchmark_start_idx = WARMUP + 1
    eligible_days = len(candles) - benchmark_start_idx  # excludes the warmup window

    funding_bands = {
        bps: funding_sensitivity(candles, base["trades"], base["equity_curve"],
                                  STARTING_EQUITY, bps)
        for bps in FUNDING_SENSITIVITY_BPS
    }
    funding_note = (
        "HYPOTHETICAL sensitivity only, not a historical claim: this module "
        "fetches no real funding-rate data. Bands of 1bps and 3bps per 8h "
        "funding period are applied to each trade's absolute notional as an "
        "always-adverse cost, in both directions (charged whether the "
        "strategy is LONG or SHORT), on top of the unchanged base-case "
        "trades -- no signal, entry, exit, or stop logic changes. Daily "
        "candles carry no intraday clock time, so every calendar day of "
        "exposure (including a same-day entry+exit, i.e. a partial day) is "
        "conservatively billed a full day's 3 funding periods. Costs are "
        "counted once per trade per held day and never combined with the "
        "separate double-trading-costs stress case. rate_bps=0 reproduces "
        "the original zero-funding scenario exactly."
    )

    return {
        "n_candles": len(candles),
        "period": (candles[0].ts, candles[-1].ts),
        "warmup_days": WARMUP,
        "eligible_days": eligible_days,
        "next_target": signals[-1],
        "base": _case(base),
        "stress_double_costs": _case(stress),
        "funding_sensitivity": funding_bands,
        "funding_sensitivity_note": funding_note,
        "hold_benchmark_return_pct": buy_hold_return(candles, benchmark_start_idx) * 100,
        "hold_benchmark_start_ts": candles[benchmark_start_idx].ts,
        "hold_benchmark_note": (
            "Buy & hold starts at the first executable open after warmup "
            "(same start as the strategy), is 100%-exposure (vs. the "
            "strategy's 50% target notional), and excludes both trading "
            "costs and funding -- it is a directional reference only, not "
            "a like-for-like PnL comparison."
        ),
        "by_year": split_by_year(candles, base["equity_curve"], STARTING_EQUITY),
    }


def _fmt_ts(ts: int) -> str:
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def print_report(report: Dict, out=None) -> None:
    out = sys.stdout if out is None else out
    b, s = report["base"], report["stress_double_costs"]
    start_ts, end_ts = report["period"]
    p = lambda *a: print(*a, file=out)
    p(f"Period: {_fmt_ts(start_ts)} .. {_fmt_ts(end_ts)} "
      f"({report['n_candles']} daily candles, {report['warmup_days']}-day warmup)")
    p(f"Eligible days (excludes {report['warmup_days']}-day warmup): {report['eligible_days']}")
    p(f"Next target signal (for the day after the last closed candle): {report['next_target']}")
    p("Funding payments are excluded from this model's base/stress cases "
      "(not applicable offline) -- see the hypothetical funding sensitivity "
      "bands below for a disclosed what-if impact estimate.")
    p("")
    p("-- Base case: 5bps commission + 5bps slippage per side --")
    p(f"Trades: {b['total_trades']} (long={b['long_trades']}, short={b['short_trades']}, "
      f"stop-outs={b['stop_outs']})")
    p(f"Long net PnL: {b['long_net_pnl']:.2f}  Short net PnL: {b['short_net_pnl']:.2f}")
    p(f"Final equity: {b['final_equity']:.2f} (start {b['starting_equity']:.2f}), "
      f"return {b['return_pct']:.2f}%")
    p(f"Max daily-close drawdown: {b['max_drawdown_pct']:.2f}%")
    if b["insolvent"]:
        p(f"  [INSOLVENT] Equity reached zero or below at candle index "
          f"{b['insolvent_idx']} -- trading was permanently halted from that "
          f"point on; no recovery from a wiped-out account is modeled.")
    p(f"Buy & hold benchmark return (from {_fmt_ts(report['hold_benchmark_start_ts'])}, "
      f"the strategy's first executable open): {report['hold_benchmark_return_pct']:.2f}%")
    p(f"  Note: {report['hold_benchmark_note']}")
    p("")
    p("-- Stress case: costs doubled (10bps commission + 10bps slippage per side) --")
    p(f"Trades: {s['total_trades']} (long={s['long_trades']}, short={s['short_trades']}, "
      f"stop-outs={s['stop_outs']})")
    p(f"Long net PnL: {s['long_net_pnl']:.2f}  Short net PnL: {s['short_net_pnl']:.2f}")
    p(f"Return: {s['return_pct']:.2f}%  Max daily-close drawdown: {s['max_drawdown_pct']:.2f}%")
    p("")
    p("-- Hypothetical funding sensitivity bands (NOT historical, disclosure only) --")
    p(f"  {report['funding_sensitivity_note']}")
    for bps in sorted(report["funding_sensitivity"]):
        fb = report["funding_sensitivity"][bps]
        flag = "  [NONPOSITIVE EQUITY HIT -- floored at 0]" if fb["nonpositive_equity_hit"] else ""
        p(f"  {bps}bps/8h: long_cost={fb['long_funding_cost']:.2f} "
          f"short_cost={fb['short_funding_cost']:.2f} "
          f"total_cost={fb['total_funding_cost']:.2f} "
          f"final_equity={fb['final_equity']:.2f} return={fb['return_pct']:.2f}% "
          f"max_dd={fb['max_drawdown_pct']:.2f}%{flag}")
    p("")
    p("-- By calendar year (base case) --")
    for year, stats in sorted(report["by_year"].items()):
        p(f"{year}: start={stats['start_equity']:.2f} end={stats['end_equity']:.2f} "
          f"return={stats['return_pct']:.2f}% days={stats['trading_days']} "
          f"eligible_days={stats['eligible_days']}")


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        report = build_report(argv[0])
    except InputError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError:
        print(f"File not found: {argv[0]}", file=sys.stderr)
        return 1
    print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
