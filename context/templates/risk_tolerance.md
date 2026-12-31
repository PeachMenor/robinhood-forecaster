---
risk_score: 5                       # 1 (very cautious) to 10 (very aggressive)
max_portfolio_drawdown_pct: 20      # largest peak-to-trough drop you can live with
max_position_pct: 10                # largest share of the portfolio in one stock
max_sector_pct: 30                  # largest share in one sector
options_allowed: false
options_use: hedging                 # hedging | short_term (short-term calls may buy calls or puts; never sell options)
max_option_premium_pct: 2           # most of the portfolio one option trade can lose (its whole premium)
margin_allowed: false
min_confidence_to_show: 0.55        # hide forecasts below this calibrated confidence
stop_loss_pct: 20                   # default stop loss, percent from entry; no call may use a wider one
min_confidence_to_trade: 0.70       # the eval loop tunes and tests the model against this bar
---
# Risk tolerance

Notes on how you reacted to past drawdowns, if useful.
