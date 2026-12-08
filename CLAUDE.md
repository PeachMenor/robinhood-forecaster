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
4. `market_overview` once per session: the regime (risk on or off) and which sectors and themes lead.
5. For each ticker: `collect_news` for it and SPY, then web-search the last 14 days for what moved
   it and `record_news` each story that matters, with your own sentiment, impact and why.
   Then read `news_window`. Add `famous_moves` (13F) and `get_insider_trades` (Form 4).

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

## Feedback loop (run at the start of each session)
1. `python -m forecaster.cli due` lists forecasts needing a check.
2. For each CHECK: fetch the price, `add_checkpoint`, then for each reason look at what the
   market and news actually did and record `check_reason(... confirmed | contradicted | unclear, evidence)`.
3. For each RESOLVE: fetch the price on the target date and `resolve`.
4. `python -m forecaster.cli review` recalibrates confidence and reason weights and appends to lessons.md.
5. If the user changes a preference, edit the context file and log the change in
   `private/memory/preference_changes.md` with the date.
