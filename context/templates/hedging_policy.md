---
cash_buffer_pct: 10                 # target cash on top of emergency cash
hedge_trigger_drawdown_pct: 10      # start hedging after the portfolio falls this much
max_hedge_pct: 15                   # largest share of the portfolio used for hedges
allowed_hedges: [cash, defensive_sectors]   # cash | defensive_sectors | inverse_etf | protective_puts
---
# Hedging policy

protective_puts needs options_allowed: true in risk_tolerance.md.
