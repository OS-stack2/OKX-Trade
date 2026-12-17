# Claude Worklog — OKX trading bot

## 2026-12-16 — Lead review round 2: exact top-code, VOID-before-GET, clock/day ordering, retry-chain SQL (fix/demo-band-1216)

Four concrete blockers from the lead's review of the 449-test build, all TDD (RED tests added
first, then the fix, then full suite green).

**(1) `bot/demo_trader.py` `_post`: `row_confirmed` required exact top-level code `"1"`.**
Previously accepted any `top_code != "0"` alongside a clean per-row sCode, so a batch
partial-success code `"2"` (nonsensical for a single order), the ambiguous system code `"50004"`,
or outright malformed top codes (`"garbage"`) could all wrongly confirm a definitive per-order
rejection. Now requires the EXACT string `"1"` — OKX's own documented "order failed" marker.
Test: `test_top_code_not_exactly_one_never_confirms_row_even_with_clean_row_scode` (row sCode
`51006`, nonstring `clOrdId`, three non-`"1"` top codes) — all three must raise `OrderUncertain`,
leaving the row exactly OPENING for `_reconcile`, never VOIDed or retried.

**(2) `bot/futures_trader.py` `_attempt_entry`/`_retry_check`: VOID never precedes an
independent GET confirmation.** The `except DemoApiCodeError` handler used to VOID the position
straight from the POST response's own rejection code. New `_confirm_rejection(client_id, side)`
runs an independent `get_swap_order` lookup FIRST: only a genuinely absent order, or one
explicitly `canceled`/`mmp_canceled` with zero fill AND matching our own side/posSide, allows the
VOID; a read error, an actually-filled or still-active order, or a side/posSide mismatch all
preserve OPENING for reconciliation (no VOID, no retry). `_retry_check`'s own absence check had
the same gap (`order.terminal and order.filled == 0` wrongly accepted a self-contradicting
`"filled"` state with zero fill, and never checked side/posSide) — tightened the same way. Tests:
`test_filled_order_despite_rejection_envelope_is_never_voided`,
`test_read_error_during_independent_confirmation_preserves_opening`,
`test_canceled_but_wrong_side_from_independent_confirmation_preserves_opening` (full-trader,
`tests/test_futures_price_band.py`) and `RetryCheckIndependentVerificationTests` (unit-level,
`tests/test_tdd_final_revision.py`). The existing 51006/VOID/retry suite (genuinely-absent
clOrdId) still passes unchanged — `_confirm_rejection` returns `True` for a not-found lookup.

**(3) `bot/futures_trader.py` `_attempt_entry`'s final pre-POST guard: halt-then-clock ordering,
actual-send window start, day check for every strategy.** The clock used to judge band
staleness/OPEN_SENT was read BEFORE the (potentially blocking) `get_meta("halted")` call, so a
slow halt lookup could leave a stale "now_send" that wrongly judged an already-stale band as
fresh. Halt is now checked first; the clock is read only after, right up to the OPEN_SENT write
(never journaled for an attempt that aborts in this gate, on either attempt — no false
OPEN_SENT). `first_started` — the retry window's and the new generic day-check's anchor — is now
set to the ACTUAL first-send instant (after every write above), never the earlier decision time
the method received; the day check (`first_started.date() != now_send.date()`) now applies on
attempt 2 for the default AI strategy too, not only the regime strategy's own `day_key`. Tests:
`test_blocking_halt_check_catches_band_staleness_with_post_check_clock`,
`test_retry_window_starts_at_actual_first_send_not_decision_time`,
`test_day_change_voids_retry_attempt_even_for_the_default_ai_strategy`.

**(4) `bot/futures_trader.py` `FuturesStore.reserve_opening`: the retry-link SELECT now requires
`retry_of IS NULL` and a matching `side`.** The SELECT backing a retry's `retry_of` link only
checked the referenced row's own VOID/51006/day/decision_id — never that it was itself an
ORIGINAL attempt, so a rejected retry could be retried again, chaining an unbounded number of
attempts instead of exactly one ever; nor did it check `side`, so a long retry could in principle
link to a short original VOID. Tests: `test_reserve_opening_rejects_retry_of_a_retry_chain`,
`test_reserve_opening_rejects_retry_with_mismatched_side`.

**Verification.** Targeted: `python -m unittest tests.test_tdd_final_revision
tests.test_futures_price_band -v` — 63/63 green. Full suite:
`python -m unittest discover -s tests -q` — 462 tests (449 + 13 new), green. `git diff --check`
clean. Scope: offline/TDD only, on worktree branch `fix/demo-band-1216`; `git fetch origin` run
(no new commits on `origin/main`); no commit/push/reset, no VPS, no `.env`, no real orders;
all prior uncommitted changes preserved and extended.

## 2026-12-16 — Deterministic daily SMA50 regime strategy (feat/regime-strategy-1216)

Added a default-OFF, deterministic long/short regime strategy to the Demo
futures trader, behind `OKX_FUTURES_STRATEGY=regime` (default `ai` — the
existing DeepSeek path is byte-identical and untouched).

**What changed**
- New pure module `bot/regime_strategy.py` (stdlib + `decimal` only, no
  network/client): `parse_confirmed_daily_closes` (OKX `1Dutc` rows, confirmed
  only, UTC-midnight aligned, positive finite close, strict 1-day spacing,
  ≥60 candles) and `signal_for`/`regime_signal` implementing the exact
  `regime_paper` formula (LONG iff close > SMA50 and SMA50 rising over 10d;
  SHORT iff close < SMA50 and SMA50 falling; else FLAT).
- `bot/futures_trader.py`: `FuturesSettings.strategy` (`ai`/`regime`,
  validated from `OKX_FUTURES_STRATEGY`), `FuturesTrader.daily_closes`
  callable, and a regime path in `step()` that skips the analyst/news feed,
  evaluates once per UTC day after 00:02 (meta key `last_regime_day`),
  defers while OPENING/CLOSING/SETTLING, records HOLD/OPEN decisions via
  `store.add_decision(trigger="REGIME")`, opens 1x at 50% notional with a 2%
  stop protected by a **stop-loss-only conditional algo** (`ordType="conditional"`,
  `slTriggerPx`/`slOrdPx` only — no take-profit), and closes (`SIGNAL`) on
  FLAT/opposite keeping the day pending so a flip is attempted on the next
  tick. Transient data errors surface as ERROR (never a halt);
  halted/resume/BOOK_STOP invariants are shared, not forked.
- `main.py`: passes a `daily_closes` callable built from
  `public.get_swap_daily_candles(limit=100)` through `parse_confirmed_daily_closes`
  (public `OkxError` mapped to `OSError` so it is treated as transient). The
  spot `get_daily_candles` getter is unchanged and stays reserved for the
  trend bot / AI context.
- Tests: `tests/test_regime_strategy.py` (25) and `tests/test_futures_regime.py`
  (14), reusing the `test_futures_trader` FakeSwap harness (extended to model
  conditional stop-only algos and their `sl` trigger); the AI path keeps an
  explicit OCO guard test so the stop-only conditional never leaks into it.

**Execution differences vs. the offline paper (`bot/regime_paper.py`) — corrected**
- *Entry timing.* The paper fills at **the next day's open** after the prior
  day's signal; the live trader fills **at the Demo market price when the
  00:02 UTC tick runs**, via an IOC limit with a slippage cap — close to, but
  not exactly, the exchange's own daily-open print, and subject to the
  `max_entry_slippage_pct` reject-or-clip path the AI entries already use.
- *Chronology.* The paper's gap-stop-then-signal-then-intraday-stop ordering
  for a carried position has no live equivalent: the live trader has no
  separate "today's open" step and no intrabar stop simulation — OKX's own
  conditional stop-loss algo (not the paper's daily-close check) is what
  actually protects an open position intrabar.
- *Market.* Both now read **BTC-USDT-SWAP** daily candles (fixed 2026-12-16:
  the live wiring previously read the **spot** `BTC-USDT` 1Dutc series via
  `get_daily_candles`, while the strategy trades the swap — see
  `bot/okx_client.get_swap_daily_candles` below).
- *Take-profit / funding*, as before: the paper has no TP (matched live via
  the stop-loss-only conditional algo) and does not model funding (the
  paper's funding bands are disclosure-only; real Demo funding/fees come
  from OKX positions history at settlement).

## 2026-12-16 — Regime safety guards (fix/regime-guards-1216, offline/TDD)

Antigravity review (`2026-12-16-okx-regime-strategy.md`) found two blocking
issues before Demo deployment; both are fixed here, offline, with tests that
replay the bad state before patching.

- **P0 — `_regime_flat()` could turn a hard-rule `HOLD` into an unintended
  SHORT.** It called `self._open(decision, ...)` unconditionally; `_open`
  then did `side = "long" if decision.action == OPEN_LONG else "short"`, so
  a `HOLD`/`CLOSE` decision (e.g. `apply_hard_rules` downgrading an entry
  because of `max_entries_per_day`) silently became a SHORT order. Fixed in
  two places: `_regime_flat()` now records `HOLD`, marks `last_regime_day`,
  and returns without calling `_open()` whenever `decision.action not in
  (OPEN_LONG, OPEN_SHORT)`; `_open()` itself now raises `TraderError` (→ HALT,
  never a trade) if handed anything but `OPEN_LONG`/`OPEN_SHORT` — defense in
  depth against any other caller making the same mistake. No fallback short.
- **P1 — missing freshness check let `_regime_step()` trade on stale,
  unconfirmed, or future-dated candles.** `_regime_step()` now requires
  `signal.last_day == now.date() - timedelta(days=1)` (the previous UTC
  calendar day) before dispatching to either the flat-entry or the
  open-position (close/flip) path. A mismatch — stale, "yesterday" still
  unconfirmed, or a future/today-dated row — reports `ERROR` with no mark and
  no trade/close/cancel; `last_regime_day` stays unset so the next tick
  retries once fresh, confirmed data arrives. Never a halt.
- **Market mismatch.** Added `OkxClient.get_swap_daily_candles` (public
  `BTC-USDT-SWAP` 1Dutc) and wired it into `main.py`'s regime `daily_closes`
  callable in place of the spot `get_daily_candles`. The spot getter and the
  AI/trend-bot paths are untouched.
- **Docs.** Fixed an inaccurate docstring in `bot/regime_strategy.py`: the
  `sma_now`/`sma_prev` 50-day windows **do** overlap (by 40 of 50 days), they
  are not disjoint — the previous comment claimed the opposite.
- **Tests:** `tests/test_futures_regime.py` grew from 14 to 25 (max-entries
  block in both directions with no POST/no position, no duplicate entry on
  restart same day, direct `_open()` rejecting `HOLD`/`CLOSE` with no
  exchange effects, stale/unconfirmed/future candles while flat and while
  holding an open position — no close/cancel sent, fresh-data retry after a
  stale `ERROR`, and the 00:02 UTC gate). New `tests/test_okx_client.py` (4)
  asserts the actual requested URL (`instId`/`bar`) via a fake transport for
  both the new swap getter and the unchanged spot getter. Full suite:
  `python -m unittest discover -s tests -q` green.
- **Scope:** offline/TDD only, on worktree branch `fix/regime-guards-1216`;
  no commit/push/PR/deploy, no `.env`, no real API calls.

**Rollback**
- `OKX_FUTURES_STRATEGY=ai` (or unset) + restart the service → unchanged AI path.
- Code revert: `git revert <commit>` on this branch; `bot/regime_strategy.py`,
  `bot/futures_trader.py`, `main.py` and the two test files are all in one commit.

## 2026-12-16 — Review fix: single-attempt retry price, strict flat, atomic day reservation (fix/demo-band-1216)

A review of the in-progress price-band work on this worktree found six blocking bugs before
Demo deployment; all fixed here, offline, TDD-first against the FakeSwap transport.

- **Retry price computed twice from two different bands.** `_retry_check` refreshed the market
  price and then `_attempt_entry` fetched a THIRD band for the retry send, recomputing the cap
  from the refreshed price instead of the original one — repro: 100→100.4 long produced 100.9
  (> the 100.5 original cap); 100→99.6 short produced 99.2 (< the 99.5 original floor). Fixed:
  one band fetch inside `_retry_check`, one final price computed there (intersecting the
  ORIGINAL price's slippage cap with the fresh band, inward tick buffer), returned to
  `_attempt_entry` and used as-is — no second band fetch, and a result identical to the first
  attempt's own price is treated as no retry at all.
- **Flatness/pending check was two separate, non-strict GETs.** The retry precondition only
  checked isolated long/short `get_position()` twice (a TOCTOU-prone pair of calls that also
  silently skips net/cross rows). Added `FuturesClient.get_swap_pending_orders()` (GET
  orders-pending, `instId`+`instType=SWAP`, enforced empty) and `is_flat()` (one strict
  positions fetch covering every row for the instrument, any posSide/mgnMode); both gate the
  retry now.
- **`_post`'s top-level-code fallback could fake an unambiguous 51006.** A malformed success
  envelope or a top-level-only code (no per-row sCode) was indistinguishable from a genuine
  per-order rejection, so it could wrongly VOID/retry an IOC. `_post` now flags
  `row_confirmed`/`row_client_id` on `DemoApiCodeError`; `place_ioc_limit` is strict for IOC
  only — anything not a confirmed, id-matching single row becomes `OrderUncertain`, which
  `_attempt_entry` leaves exactly OPENING for `_reconcile` (no VOID, no retry, no halt).
- **OPENING was created before the price-band preflight.** An invalid/stale/disabled band used
  to create an orphan OPENING row waiting on the grace-period VOID. The band fetch now runs
  BEFORE any journal write; a DemoError here creates zero rows and surfaces as a transient
  ERROR. Regime failures (band preflight or daily-candle fetch) now also back off
  (`_bump_regime_backoff`: 5s→10s→...→5min, persisted) instead of retrying every tick.
- **The regime day was only "reserved" after `_open()` returned.** A crash between the first
  attempt's VOID and a would-be retry left `last_regime_day` unset, so a restart could start an
  entirely fresh attempt cycle for the same UTC day. New `FuturesStore.reserve_opening()`
  atomically checks no halt/no active position/(for the regime day) not already reserved, marks
  `last_regime_day`, and inserts the OPENING row in one `BEGIN IMMEDIATE` transaction — for BOTH
  attempts, not just the first. A final send-time gate (halt / UTC day / 0..5s retry window)
  runs again right before the actual IOC POST, after every network call above it.
- **Journal entries.** `OPEN_SENT` now also records the actual band bounds used for the
  attempt; VOID/REJECTED entries stay sanitized (two numeric bounds max via
  `_sanitize_band_bounds`, never a raw message).
- **Tests.** Fixed two tests that unintentionally exercised the no-op "retry with an identical
  price" bug (the band never actually moved) — the band now genuinely changes before the retry
  in `test_single_retry_on_unambiguous_51006_then_succeeds`, and
  `test_restart_after_51006_void_does_not_retry_fresh` now correctly expects no retry at all
  for an unchanged band. Added: pending-order and strict-flat (net/cross row) retry blocks,
  ambiguous top-level-code-only rejection (never VOIDed/retried), invalid band before the first
  attempt (zero journal rows), a late halt between reservation and send (clean VOID, no POST),
  and a regime-strategy crash-after-VOID-before-retry restart test (no duplicate attempt, day
  stays reserved). Full suite: `python -m unittest discover -s tests -q` — 431 tests, green.
  `git diff --check` clean.
- **Scope:** offline/TDD only, on worktree branch `fix/demo-band-1216`; `git fetch origin` run
  (no new commits on `origin/main`); no commit/push/reset, no VPS, no `.env`, no real orders.
