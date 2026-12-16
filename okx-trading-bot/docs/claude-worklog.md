# Claude Worklog — OKX trading bot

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
  `public.get_daily_candles(limit=100)` through `parse_confirmed_daily_closes`
  (public `OkxError` mapped to `OSError` so it is treated as transient).
- Tests: `tests/test_regime_strategy.py` (25) and `tests/test_futures_regime.py`
  (14), reusing the `test_futures_trader` FakeSwap harness (extended to model
  conditional stop-only algos and their `sl` trigger); the AI path keeps an
  explicit OCO guard test so the stop-only conditional never leaks into it.

**Divergence from the offline paper**
- The paper has **no take-profit**; the live regime entry now matches this —
  a stop-loss-only conditional algo (2% stop, no TP), signal exit, and costs
  from OKX positions history at settlement.
- The live trader does **not model funding** (real Demo funding/fees come from
  OKX positions history at settlement); the paper's funding bands are
  disclosure-only. This is the only remaining divergence.

**Rollback**
- `OKX_FUTURES_STRATEGY=ai` (or unset) + restart the service → unchanged AI path.
- Code revert: `git revert <commit>` on this branch; `bot/regime_strategy.py`,
  `bot/futures_trader.py`, `main.py` and the two test files are all in one commit.
