# Robinhood forecaster: agent rules

This project is a stock forecaster that uses the Robinhood MCP. It produces forecasts with a
confidence level. It does not trade.

## Hard rules
- **Read-only.** Use only Robinhood read tools (quotes, historicals, technical indicators,
  fundamentals, financials, earnings, analyst ratings, SEC filings, politician trades, positions,
  portfolio). Never call `place_*`, `cancel_*`, `exercise_option`, or any tool that moves money or
  changes the account. Buying and selling is always the user's decision.
- **Not licensed advice.** Every forecast report ends with: "Model forecast, not financial advice."
- **Privacy.** Personal data lives only in `private/` (git-ignored). Never copy profile values,
  positions, balances or forecast history into tracked files, commit messages or issues.
  Store portfolio data as percentages, not dollar amounts. Run `scripts/install_hooks.sh` once per clone.

## Data sources
- Robinhood MCP: quotes, technical indicators, fundamentals, SEC filings, politician trades, your positions.
- yfinance MCP (this repo, read-only): holders, insider trades, ETF holdings, analyst changes, news, earnings.
  Cross-check prices against Robinhood when they disagree; Yahoo can lag.
- knowledge MCP (this repo): market regime and sector/theme ranking, famous fund managers' full
  portfolios and quarter-on-quarter changes from SEC 13F filings, and the 14-day news record.
  13F data is weeks old: say so, and check `stale`.
- Web search: the built-in search tool (no Perplexity search connector is available yet).
  Use it for news from the last 14 days that moves a stock.

## Before every forecast
1. `python -m forecaster.cli validate`, then read every file in `private/context/`.
2. Refresh `private/memory/portfolio_snapshot.json` from `get_portfolio` / `get_equity_positions`
   (percent weights per ticker and sector, cash percent).
3. Read the latest review in `private/memory/lessons.md` and use its reason-type weights.
4. If `model_status` is missing, over 30 days old, or shows `drift` on a horizon, run
   `python -m forecaster.cli eval` (the eval loop: it tunes and walk-forward tests the model until
   70%+ calls hold up out of sample, per market state, or reports which horizons cannot reach it).
5. `market_overview` once per session: the regime and which sectors and themes lead.

## The evidence loop (run it; do not stop to ask the user)
For each ticker and horizon, call `evidence_loop(symbol, horizon)` and act on `status`:
- `needs_agent`: web-search every query listed, `record_news` each story that matters with your
  own sentiment, impact and why, and pass `searched_symbols=[symbol]` (even if nothing was found).
  Then call `evidence_loop` again. Repeat until the status is final.
- `trade`: the call clears the tested bar; present it with entry, target, stop and the evidence.
- `watch`: clears the bar, but the horizon failed its backtest or the model is `blocked`,
  `no_edge` or `untested` in today's market state; show it as a watch item only, with the reason.
- Always name the market state (`market_state.name`) and the stock's volatility against its norm
  next to a call: the same setup means less in a volatile downtrend.
- `pass` or `insufficient_data`: no trade; say why in one line.
Candlestick and chart patterns are context only: they failed the 2022-2026 test on 150 stocks. Name
them, never raise the confidence for them. Never edit or re-lock `private/knowledge/patterns/map_2021.json`,
and never rerun the 50-stock validation.
For a blind forecast use `python -m forecaster.cli blind lock`, and never look up later prices before
the lock exists. Never edit or replace a lock.
Cross-check the levels with Robinhood (`get_equity_quotes`, `preview_scan` pivots) before showing them.
Only after every ticker has a final status do you report to the user.

## Training loop and Layer 4
Every trading day, all practice, nothing traded. Files live in `private/training/`.
- Morning (6:00 Pacific): web-search the market-moving news, `record_news` each story that matters with
  the tickers it touches, then `python -m forecaster.cli train morning`. It picks 100 stocks and locks
  forecasts for 1d, 3d, 1w, 1m, 3m before the 6:30 open. Late forecasts do not count: never edit,
  backdate or re-lock a day, and never use `--practice` output as a result.
- Evening (13:30 Pacific): `python -m forecaster.cli train evening` scores what is due and, once a trading
  week has ended, tries new weights. For each `WHY` line look up what happened and record it with
  `train why DATE SYMBOL LENGTH news|earnings|market|sector|no_clear_reason "TEXT"`.
- A new model version is adopted only if it does better on live forecasts it has not seen. Do not lower
  that bar, and do not retune the head start on its judging years (2023-2026).
- Report accuracy next to always guessing "up". Head-start results never count toward the goal.
- `train open` only when the user says in chat that Layer 4 should open; then `python -m forecaster.cli
  final` gives the real forecasts, under every rule in this file. Training goes on after that.

## Every forecast
- Classify by horizon (short < 4 weeks, medium 1-6 months, long 6+ months; see horizons.md).
- Record it with `ForecastLog.add_forecast`, with one `Reason` per driver (category, claim,
  expected effect, weight, source). The raw model confidence goes in `raw_confidence`;
  `Calibrator().fit(log.state().values()).adjust(raw, horizon)` goes in `confidence`.
- Every up or down call is a trade plan with three prices, all recorded in the forecast:
  - `entry_price`: where to open the trade.
  - `stop_loss_price`: `stop_loss_for(entry, direction, profile.stop_loss_pct)` (20% by default);
    a tighter stop at a support level is allowed, a wider one is not.
  - `target_price`: from technical analysis: support and resistance (Robinhood `preview_scan` pivots),
    moving averages, momentum (RSI, MACD), ATR, and candlestick price action. Name the level used
    in a `technical` or `price_action` reason.
  - Show the reward, the risk, reward-to-risk and the break-even win rate. A target closer than
    the stop needs a win rate above 50% to pay; say so.
- Run `forecaster.context.constraints.check`; hide anything blocked, show warnings beside it.
- At each checkpoint pass the low and high since the last check (`get_equity_historicals` daily
  bars); the log closes the trade itself when the stop or the target is touched.
- The objective is to stay net positive and reach the profile's target return (20%+ a year):
  `feedback.trade_stats` reports win rate, expectancy per trade and whether the record is net positive.
- The user places every order. Only if asked, preview the bracket with `review_advanced_order`
  (take-profit at the target, stop at the stop); never call `place_*`.

## Running a forecast (Layer 3)
1. `python -m forecaster.cli forecast`. Web-search every SEARCH line and `record_news` as above.
2. For each short-term call or put, get the real contract from Robinhood (`get_option_chains`,
   `get_option_instruments`, `get_option_quotes`) and write `{SYMBOL: {kind, strike, expiry, bid, ask}}`
   to a JSON file outside the repo.
3. `python -m forecaster.cli forecast --quotes FILE --log`. It refuses to log while a search is open.
- Short term = bought calls and puts only. Medium and long term = stocks. Never sell or write options.
- Options stay on paper until `options-test` passes; say so beside each one. Rerun it monthly.
- Never raise a horizon's share above what the risk mix allows. Say why a share was cut.
- Show calls marked unfunded or out of room as exactly that, never as trades to place.

## Feedback loop (run at the start of each session)
0. `python -m forecaster.cli check` every trading day: it closes calls that touched a stop or target.
1. `python -m forecaster.cli due` lists forecasts needing a check.
2. For each CHECK: fetch the price, `add_checkpoint`, then for each reason look at what the
   market and news actually did and record `check_reason(... confirmed | contradicted | unclear, evidence)`.
3. For each RESOLVE: fetch the price on the target date and `resolve`.
4. `python -m forecaster.cli review` recalibrates confidence and reason weights and appends to lessons.md.
5. If the user changes a preference, edit the context file and log the change in
   `private/memory/preference_changes.md` with the date.
