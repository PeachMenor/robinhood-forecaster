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
| 2. Knowledge | planned | Market map, 14-day news window, famous portfolios (13F, Form 4, politician trades) |
| 3. Forecasting | planned | Scores per horizon, confidence, monitoring and backtests |

### Layer 1

- `context/templates/`: blank versions of the seven context files (profile, risk tolerance,
  interests, withdrawal timeline, hedging policy, return objectives, horizons). Your filled-in
  copies live in `private/context/`, which git ignores.
- `forecaster/context/`: loads and checks the context files, and turns them into hard limits
  every forecast must pass (position and sector caps, exclusions, options or margin, cash needed
  for upcoming withdrawals).
- `forecaster/memory/forecast_log.py`: an append-only log of every forecast, its reasons, the
  price checks while it is open, whether each reason actually played out, and the final result.
- `forecaster/memory/feedback.py`: the feedback loop. It measures calibration (when the agent said
  70%, was it right 70% of the time?), recalibrates confidence per horizon, scores each kind of
  reason by how often it played out, and labels each call as right or wrong for the right or wrong reasons.
- `forecaster/privacy/guard.py`: blocks personal or financial data from being committed.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install pyyaml pytest
.venv/bin/python -m forecaster.cli init       # creates private/ from the templates
.venv/bin/python -m forecaster.cli validate
scripts/install_hooks.sh                      # privacy check before every commit and push
.venv/bin/python -m pytest -q
```

Then connect the Robinhood MCP in Claude and open this folder; `CLAUDE.md` tells the agent what to do.

## Commands

| Command | What it does |
|---|---|
| `python -m forecaster.cli init` | Create `private/` from the templates (never overwrites) |
| `python -m forecaster.cli validate` | Check your context files |
| `python -m forecaster.cli due` | List open forecasts that need a price or reason check |
| `python -m forecaster.cli review` | Recalibrate and append a review to `private/memory/lessons.md` |
