# Robinhood forecaster

A read-only stock forecasting agent for Claude, built on the Robinhood MCP connector. It forecasts
US stocks over short, medium and long horizons with a confidence level drawn from technicals,
fundamentals, current news and the trades of well-known investors and politicians, then checks its
own forecasts against what the market actually did.

> Model forecasts, not financial advice. The agent never places orders.

## Layers

| Layer | Status | What it does |
|---|---|---|
| 1. Context and memory | done | Investor profile split into seven files, hard limits, forecast log, feedback loop |
| 2. Knowledge | done | Market map, 14-day news record, famous fund managers' full portfolios (13F) |
| 3. Forecasting | done | Trade plans per horizon, a risk mix that shrinks when results are poor, a daily check of open calls |
| Training loop | running | 100 stocks forecast every trading morning through Layers 1-3, scored when due, lessons fed back |
| 4. Final forecasts | built, closed | Real forecasts from the three trained layers, once the user opens it |

### Layer 1

- `context/templates/`: blank versions of the seven context files (profile, risk tolerance,
  interests, withdrawal timeline, hedging policy, return objectives, horizons). Your filled-in
  copies live in `private/context/`, which git ignores.
- `forecaster/context/`: loads and checks the context files, and turns them into hard limits
  every forecast must pass (position and sector caps, exclusions, options or margin, cash needed
  for upcoming withdrawals).
- `forecaster/memory/forecast_log.py`: an append-only log of every forecast, its reasons, the
  price checks while it is open, whether each reason actually played out, and the final result.
  Every up or down call carries an entry, a target from technical analysis and a stop loss
  (20% from entry by default, set by `stop_loss_pct`). A check that shows the day's low and high
  closes the trade when either level is touched, as target hit, stop hit or expired.
- `forecaster/memory/feedback.py`: the feedback loop. It measures calibration (when the agent said
  70%, was it right 70% of the time?), recalibrates confidence per horizon, scores each kind of
  reason by how often it played out, and labels each call as right or wrong for the right or wrong reasons.
  It also reports trade results: win rate, average win and loss, expectancy per trade, the
  break-even win rate and whether the record is net positive.
- `forecaster/privacy/guard.py`: blocks personal or financial data from being committed.

### Layer 2

A second MCP server, `forecaster/knowledge/` (`python -m forecaster.knowledge.server`):

| Tool | Returns |
|---|---|
| `market_overview` | Market regime (SPY against its 50- and 200-day averages, VIX), the 11 sectors and theme ETFs ranked against SPY |
| `theme_members` | Stocks in a theme (AI, semiconductors, quantum, clean energy, nuclear, cybersecurity, innovation) or sector |
| `list_fund_managers` | The fund managers tracked |
| `fund_portfolio` | A manager's whole portfolio from the latest SEC 13F filing |
| `fund_changes` | New, added, reduced and exited positions against the quarter before |
| `famous_moves` | Which tracked managers hold a stock and whether they bought or sold it |
| `collect_news` | Pulls Yahoo headlines into the local news record |
| `record_news` | Adds headlines found by web search, with the agent's own reading |
| `news_window` | The last 14 days of news, newest first, with a net tone per ticker |
| `evidence_loop` | Gathers evidence for a ticker until the call is trade, watch or pass |
| `model_status` | The last eval loop's results per horizon |

#### The eval loop and the evidence loop

`python -m forecaster.cli eval` is the **eval loop**. For about 60 stocks and ETFs and every week of
10 years or more, it computes the technical signals with data up to that day only (trend, momentum,
RSI, room to resistance, relative strength, market regime, the stock's volatility against its own
norm, and whether VIX is rising), plans a long trade with the live entry, target and stop rules, and
walks it forward. It searches signal weights, target distance and stop rule (20% fixed, below
support, or sized to the stock's volatility), and calibrates the score into a win probability.

It is tested **walk-forward**: the second half of history is cut into four periods, and each is
judged by a model trained only on the years before it, so the test runs from the end of the 2022
bear market through the 2025 volatility spike (the 2020 crash is in the training years). A horizon passes only if the trades it rates at the
bar (70%, or the average trade's win rate plus 3 points if higher) win that often, make money, beat
taking every trade, and still hold up in the latest period (no drift). If a horizon fails, it adds
more stocks, then more years, and tries again.

**Changing markets.** Every past trade is tagged with the market state it was taken in: SPY above or
below its 200-day average, and VIX under or over 20. The model gets a separate calibration and trade
bar for each state, pulled toward the overall curve where history is thin, so a 75% in a volatile
downtrend is what volatile downtrends delivered. A state where the walk-forward trades lost money
(`blocked`), where they won no more often than every trade in that state (`no_edge`: the market
did the work, not the model), or that has fewer than 15 trades over 8 different weeks at the bar
(`untested`) produces watch items only.
A single pass can be luck: the search starts from random signal weights. So the model averages the
ten best weight sets instead of using the winner, and the whole test is repeated from five random
starts. A horizon must pass at least four of them.

Results go to `private/memory/model_params.json` and `eval_report.md`.

#### Candlestick patterns and the blind test

`forecaster/knowledge/candles.py` finds 20 patterns (hammer, hanging man, engulfing, harami, morning
and evening star, three soldiers and crows, three mountains and rivers, and others).
`python -m forecaster.cli candles SPY` lists the latest ones and what followed each in the past,
compared with similar days without the pattern. As a ninth signal they did not improve the trades
picked out of sample, so they are shown beside a call and do not move its confidence.

`python -m forecaster.cli blind lock SPY 2026-05-31` predicts the next monthly candles from prices up
to that date only, tuned on earlier months, and saves them with a fingerprint. `blind reveal` then
fetches what happened and scores it against the plain average month and "no change". It refuses to
run without a lock or if the lock was edited.

#### The pattern test

`forecaster/knowledge/patterns.py` finds 73 patterns: TA-Lib's 61 candlesticks and 12 chart shapes
(head and shoulders, triangles, double tops and others, using the published rules of Lo, Mamaysky and
Wang). `pattern_study.py` learned what each one was worth on 100 S&P 500 stocks from 2021 prices only,
locked that map with a fingerprint, traded it on the same stocks from 2022 to 2026, then on 50 stocks it
had never seen. "Edge" is the return per trade minus that of similar stocks on the same day.

| Run, 2022-2026 | Trades | Edge per trade | t | Good years |
|---|---|---|---|---|
| The 100 mapped stocks | 31,909 | -0.012% | -0.15 | 1 of 5 |
| 50 new stocks | 15,938 | -0.042% | -1.07 | 0 of 5 |

It failed: the rule was an edge with t of 2 or more and at least 3 good years. The textbook meanings
failed too. Patterns are therefore shown as context and never change a confidence. Yahoo has no prices
for delisted stocks, so these results lean optimistic.

`evidence_loop` (or `python -m forecaster.cli dossier NVDA short`) is the **evidence loop** for one
ticker. It starts from the calibrated technical probability for today's market state, gathers the regime, sector, earnings,
fundamentals, analysts, insiders, 13F moves and news, and nudges the probability by each (small,
bounded nudges that the feedback loop resizes as calls resolve). It keeps going until the call is
a trade, a watch item or a pass; when only web-search news is missing it hands the agent the
queries. Dossiers are saved to `private/knowledge/dossiers/`.

13F filings come from SEC EDGAR, which asks for a contact address in the User-Agent. Put one in
`private/.env` as `SEC_USER_AGENT="robinhood-forecaster <contact email>"` (a throwaway address is fine).
Filings are cached in `.cache/sec/`. They show long US positions at quarter end, filed up to 45 days
later, so they are weeks old; `stale` marks a manager whose latest filing is over 200 days old.
The tracked managers are listed in `private/knowledge_settings.yaml` (defaults in `sec13f.py`).
The news record lives in `private/knowledge/news.jsonl`. Insider trades (Form 4) come from the
yfinance server's `get_insider_trades`.

### Layer 3

`python -m forecaster.cli forecast` runs the evidence loop on the stocks in your profile's themes and turns the results
into sized trade plans, saved to `private/reports/`. The code is in `forecaster/forecast/`.

- **Short term** (under 4 weeks): bought calls and puts only, about 35 days to expiry, held 10 trading
  days. Nothing is ever sold short or written.
- **Medium and long term**: stocks, with an entry, a target from technical levels and a stop.

**The risk mix cuts itself.** Each horizon starts from the share of the portfolio your profile gives
it. That share shrinks, down to zero, when the horizon's test results, its live record or the
portfolio's drawdown are poor. Position, sector, speculative and margin limits are applied after that.

**Options are paper only for now.** `python -m forecaster.cli options-test` walks the option rule
through 14,707 past setups with estimated option prices:

| | Trades | Average return | Won | Compared with |
|---|---|---|---|---|
| Calls | 713 | +3.6% | 38% | +4.0% for a call on every stock |
| Puts | 775 | -15.6% | 31% | |

Neither passed, so they are logged and scored on paper with no money behind them.

`python -m forecaster.cli check` reads the prices since the last check for every open call and
closes any that touched a stop or target. It rechecks the reasons daily for short calls, weekly for
medium and monthly for long. Run it every trading day.

### The training loop

Code in `forecaster/training/`, results in `private/training/`.

- **Morning** (`train morning`): picks 100 stocks, 50 in the news and 50 rotating through the S&P 500, and forecasts
  each at 1 day, 3 days, 1 week, 1 month and 3 months. Each forecast is up or down with a confidence and an expected
  move. The day is saved with a fingerprint before the 9:30 ET open. A late run is refused.
- **Evening** (`train evening`): scores what has come due, from the open of the forecast day to the close of its last
  day, and prints the scoreboard: the 10 most confident calls of each day next to always guessing "up".
- **Weekly**: tries refitted price signals and refitted evidence weights for each length. A change is adopted only if it
  does better on live forecasts it has not seen, over at least 5 separate periods with t of 2 or more. In a test on 60
  sets of pure noise, none got through when the weights were already right. Long lengths learn slowly for this reason:
  weights for 1 month can first change after many months, and those for 3 months after more than a year.
- **Back into the layers**: Layer 1's `lessons.md` gets what worked, what misled and why the worst calls failed;
  Layer 2's evidence loop scales each source by the weight that survived; Layer 3 uses both.

`train headstart` made the first model by replaying 200 stocks from 2016. Settings and the confidence scale came from
2019-2022; 2023-2026 judged them:

| Length | Most confident tenth right | They said | Always guessing up |
|---|---|---|---|
| 1 day | 51.2% | 51.1% | 51.1% |
| 3 days | 52.7% | 53.5% | 52.7% |
| 1 week | 53.6% | 54.8% | 53.7% |
| 1 month | 55.2% | 58.1% | 55.8% |
| 3 months | 59.2% | 60.5% | 60.2% |

So price signals alone do not beat guessing "up". Any edge has to come from the news and other evidence, which only
live mornings can test. Yahoo has no delisted stocks, so these numbers lean optimistic.

### Layer 4

`python -m forecaster.cli final` takes the stocks the trained model is surest about that morning, runs them through the
evidence loop and Layer 3's entry, target, stop and sizing, and keeps the calls where the trained model agrees. It is
closed until the user runs `train open`, which shows what each length still misses (suggested bar: 75% of the most
confident calls right, better than always "up", profitable after costs, 60 days). Training goes on after that.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m forecaster.cli init       # creates private/ from the templates
.venv/bin/python -m forecaster.cli validate
scripts/install_hooks.sh                      # privacy check before every commit and push
.venv/bin/python -m pytest -q
```

Then connect the Robinhood MCP in Claude and open this folder; `CLAUDE.md` tells the agent what to do.

## yfinance MCP server

A read-only MCP server for Yahoo Finance data lives in `forecaster/yfinance_mcp/` (MCP Python SDK v2).
Copy `.mcp.example.json` to `.mcp.json`, fill in the absolute path, and Claude Code picks it up
for this folder. Run it by hand with `python -m forecaster.yfinance_mcp.server`.

| Tool | Returns |
|---|---|
| `get_quote` | Price, day and 52-week range, moving averages, volume, market cap, beta, sector |
| `get_stock_metrics` | Any Yahoo field by name, with suggestions for unknown names |
| `get_price_history` | Adjusted OHLCV bars, up to 400 |
| `get_fundamentals` | Valuation, growth, margins, balance sheet, dividends, ownership |
| `get_analyst_view` | Price targets, consensus rating, recent upgrades and downgrades |
| `get_holders` | Top 10 institutional and mutual-fund holders, with change since last filing |
| `find_fund_positions` | Which of up to 60 stocks list a given fund among their top 10 holders |
| `get_insider_trades` | Form 4 trades classed as buy, sell, award, exercise or gift; flags cluster buying |
| `get_fund_holdings` | Top holdings and sector weights of an ETF or mutual fund (e.g. ARKK) |
| `get_news` | Headlines and links from the last N days |
| `get_earnings` | Next earnings date and estimates, recent EPS surprises |

Yahoo shows only the 10 largest holders of each stock, so `find_fund_positions` finds a fund's large
positions, not its whole portfolio. Full portfolios come from SEC 13F filings (Layer 2).
Yahoo data is unofficial and can be delayed. Offline tests use fake tickers; `YF_LIVE=1 pytest`
adds a live check. The tool set was inspired by
[9nate-drake/mcp-yfinance](https://github.com/9nate-drake/mcp-yfinance); this is a separate implementation.

## Commands

| Command | What it does |
|---|---|
| `python -m forecaster.cli init` | Create `private/` from the templates (never overwrites) |
| `python -m forecaster.cli validate` | Check your context files |
| `python -m forecaster.cli due` | List open forecasts that need a price or reason check |
| `python -m forecaster.cli review` | Recalibrate and append a review to `private/memory/lessons.md` |
| `python -m forecaster.cli eval` | Run the eval loop (a few minutes) |
| `python -m forecaster.cli dossier NVDA short` | Run the evidence loop for one ticker and horizon |
| `python -m forecaster.cli forecast [SYMBOLS] [--quotes FILE] [--log]` | Build the report; `--log` records the calls |
| `python -m forecaster.cli train headstart\|morning\|evening\|score\|why\|open\|close` | The training loop |
| `python -m forecaster.cli final [--quotes FILE] [--log]` | Layer 4's real forecasts, once open |
| `python -m forecaster.cli check` | Check every open call against its stop and target |
| `python -m forecaster.cli options-test` | Test the calls and puts rule on past prices |
| `python -m forecaster.cli patterns NVDA` | Show the patterns on a stock's latest bars |
