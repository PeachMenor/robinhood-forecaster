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

## Before every forecast
1. `python -m forecaster.cli validate`, then read every file in `private/context/`.
2. Refresh `private/memory/portfolio_snapshot.json` from `get_portfolio` / `get_equity_positions`
   (percent weights per ticker and sector, cash percent).
3. Read the latest review in `private/memory/lessons.md` and use its reason-type weights.

## Every forecast
- Classify by horizon (short < 4 weeks, medium 1-6 months, long 6+ months; see horizons.md).
- Record it with `ForecastLog.add_forecast`, with one `Reason` per driver (category, claim,
  expected effect, weight, source). The raw model confidence goes in `raw_confidence`;
  `Calibrator().fit(log.state().values()).adjust(raw, horizon)` goes in `confidence`.
- Run `forecaster.context.constraints.check`; hide anything blocked, show warnings beside it.

## Feedback loop (run at the start of each session)
1. `python -m forecaster.cli due` lists forecasts needing a check.
2. For each CHECK: fetch the price, `add_checkpoint`, then for each reason look at what the
   market and news actually did and record `check_reason(... confirmed | contradicted | unclear, evidence)`.
3. For each RESOLVE: fetch the price on the target date and `resolve`.
4. `python -m forecaster.cli review` recalibrates confidence and reason weights and appends to lessons.md.
5. If the user changes a preference, edit the context file and log the change in
   `private/memory/preference_changes.md` with the date.
