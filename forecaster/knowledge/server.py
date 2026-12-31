"""Knowledge-layer MCP server. Run with:  python -m forecaster.knowledge.server

Market map (sectors, themes, regime), famous fund managers' full portfolios from SEC 13F
filings, and a 14-day news record. Nothing here can trade. The two news tools write only
to the local, git-ignored file private/knowledge/news.jsonl.
"""
from __future__ import annotations

import functools
from dataclasses import asdict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import backtest, evidence, market, sec13f
from .news import NewsStore

app = MCPServer(
    name="knowledge",
    instructions=(
        "Knowledge layer for the forecaster: market map, fund managers' 13F portfolios and a news record. "
        "13F positions are quarter-end snapshots filed up to 45 days later; check 'stale'. "
        "Record web-search headlines with record_news so Layer 3 can use them. Not financial advice; cannot trade."
    ),
)
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=True, idempotentHint=True)
LOCAL_WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True)


def tool(annotations: ToolAnnotations):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except (ValueError, KeyError) as e:
                raise ToolError(str(e)) from e
        return app.tool(annotations=annotations)(wrapper)
    return deco


@tool(READ)
def market_overview() -> dict:
    """Market regime (SPY trend, VIX) and the 11 sectors and theme ETFs ranked by return against SPY."""
    return market.overview()


@tool(READ)
def theme_members(theme: str, limit: int = 15) -> dict:
    """Stocks in a theme (ai, semiconductors, quantum, clean_energy, nuclear, cybersecurity, innovation)
    or a sector (technology, energy, ...): hand-picked core names plus the theme ETFs' top holdings."""
    return market.theme_members(theme, limit)


@tool(READ)
def list_fund_managers() -> dict:
    """The famous fund managers tracked, with their SEC filer and CIK."""
    return {"managers": [asdict(m) for m in sec13f.load_managers()]}


@tool(READ)
def fund_portfolio(manager: str, top: int = 25) -> dict:
    """A manager's full portfolio from the latest 13F filing (e.g. 'Buffett', 'Ackman', 'ARK',
    or a CIK number): every position with ticker, value and weight."""
    return sec13f.portfolio(manager, top)


@tool(READ)
def fund_changes(manager: str, include_unchanged: bool = False) -> dict:
    """What a manager bought and sold last quarter: new, added, reduced and exited positions,
    comparing the two latest 13F filings."""
    return sec13f.changes(manager, include_unchanged)


@tool(READ)
def famous_moves(symbol: str) -> dict:
    """Which tracked managers hold a stock, how big a share of their portfolio it is,
    and whether they bought or sold it last quarter."""
    return sec13f.famous_moves(symbol)


@tool(LOCAL_WRITE)
def collect_news(symbols: list[str], days: int = 14) -> dict:
    """Pull Yahoo headlines for up to 40 symbols into the local news record (SPY or QQQ = market news)."""
    return NewsStore().collect(symbols, days)


@tool(LOCAL_WRITE)
def record_news(items: list[dict], searched_symbols: list[str] | None = None) -> dict:
    """Add headlines found by web search to the local news record. Each item: title, date (ISO),
    url, publisher, symbols (tickers it moves; empty = whole market), and optionally your own
    sentiment (bullish|bearish|neutral), impact (low|medium|high) and why.
    searched_symbols: tickers you searched for, even if you found nothing worth recording;
    the evidence loop waits for this before it decides."""
    st = NewsStore()
    out = st.record(items, source="web_search") if items else {"added": 0, "updated": 0}
    if searched_symbols:
        st.mark_searched(searched_symbols)
        out["searched"] = [s.upper() for s in searched_symbols]
    return out


@tool(LOCAL_WRITE)
def evidence_loop(symbol: str, horizon: str) -> dict:
    """Gather evidence for one ticker and horizon (short|medium|long) until the call can be
    decided: trade, watch, pass, or needs_agent (web-search the listed queries, call
    record_news with searched_symbols, then run this again). Returns the confidence, how it
    was built, entry/target/stop levels and every round of the loop. Saves the dossier locally."""
    from ..context.schema import load_profile
    from ..memory.feedback import category_weights
    from ..training.model import source_multipliers
    from ..memory.forecast_log import ForecastLog
    from ..cli import CONTEXT_DIR, FORECAST_LOG
    p = load_profile(CONTEXT_DIR)
    cw = {**category_weights(list(ForecastLog(FORECAST_LOG).state().values())), **source_multipliers(horizon)}
    return evidence.run(symbol, horizon, stop_pct=p.stop_loss_pct, category_weights=cw)


@tool(READ)
def model_status() -> dict:
    """Results of the last eval loop: for each horizon whether 70%+ calls held up in the
    walk-forward test, the trade bar, win rates per test period (drift) and per market state
    (uptrend/downtrend x calm/volatile; only 'ok' states can produce trades), and the weights. Run `python -m forecaster.cli eval` to refresh."""
    params = backtest.load_params()
    if not params:
        raise ValueError("No eval results yet: run  python -m forecaster.cli eval")
    return {"created": params["created"], "stop_pct": params["stop_pct"],
            "horizons": {h: {k: r[k] for k in ("met", "trade_threshold", "stage", "weights", "target_scale",
                                                "stop_mode", "base_win_rate", "test_high_confidence", "test_buckets",
                                                "folds", "drift", "state_test", "restarts")
                             if k in r} | {"market_states": {n: {k: x[k] for k in ("trade_threshold", "status",
                                                                                     "out_of_sample")}
                                                 for n, x in (r.get("states") or {}).items()}}
                       for h, r in params["horizons"].items()}}


@tool(READ)
def news_window(symbol: str | None = None, days: int = 14, include_market: bool = True) -> dict:
    """Recorded news from the last `days` days, newest first, with a net tone per ticker.
    Give a symbol to see only its news (plus market-wide news unless include_market is false)."""
    return NewsStore().window(symbol, days, include_market)


def main() -> None:
    app.run("stdio")


if __name__ == "__main__":
    main()
