"""yfinance MCP server (read-only). Run with:  python -m forecaster.yfinance_mcp.server"""
from __future__ import annotations

import functools

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import data

app = MCPServer(
    name="yfinance",
    instructions=(
        "Read-only market data from Yahoo Finance (unofficial, may be delayed). "
        "Holder lists show only the top 10 holders per stock; use SEC 13F filings for a fund's full portfolio. "
        "Nothing here is financial advice and nothing here can trade."
    ),
)
RO = ToolAnnotations(readOnlyHint=True, openWorldHint=True, idempotentHint=True)


def readonly_tool(fn):
    """Register a read-only tool whose expected failures reach the model as a clear message."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, KeyError) as e:
            raise ToolError(str(e)) from e
    return app.tool(annotations=RO)(wrapper)


@readonly_tool
def get_quote(symbol: str) -> dict:
    """Current price, day and 52-week range, moving averages, volume, market cap, beta, sector and industry."""
    return data.quote(symbol)


@readonly_tool
def get_stock_metrics(symbol: str, metrics: list[str] | None = None) -> dict:
    """Any Yahoo 'info' fields by exact camelCase name (e.g. trailingPE, targetMedianPrice).
    Leave metrics empty to list every available field. Unknown names come back with suggestions."""
    return data.metrics(symbol, metrics)


@readonly_tool
def get_price_history(symbol: str, period: str = "1mo", interval: str = "1d") -> dict:
    """Split- and dividend-adjusted OHLCV bars. period: 1d 5d 1mo 3mo 6mo 1y 2y 5y 10y ytd max.
    interval: 1m 5m 15m 30m 1h 1d 1wk 1mo (minute bars only for recent periods). At most 400 bars."""
    return data.price_history(symbol, period, interval)


@readonly_tool
def get_fundamentals(symbol: str) -> dict:
    """Valuation, growth, profitability, balance sheet, dividends and ownership in one call."""
    return data.fundamentals(symbol)


@readonly_tool
def get_analyst_view(symbol: str, days: int = 90) -> dict:
    """Analyst price targets, consensus rating, and upgrades/downgrades from the last `days` days."""
    return data.analyst_view(symbol, days)


@readonly_tool
def get_holders(symbol: str) -> dict:
    """Ownership breakdown plus the top 10 institutional and top 10 mutual-fund holders,
    with the change in shares since their previous filing."""
    return data.holders(symbol)


@readonly_tool
def find_fund_positions(holder: str, symbols: list[str]) -> dict:
    """Reverse lookup: which of up to 60 symbols list this holder (e.g. 'Berkshire', 'ARK Investment')
    among their top-10 holders. Not a full portfolio; use SEC 13F filings for that."""
    return data.find_fund_positions(holder, symbols)


@readonly_tool
def get_insider_trades(symbol: str, days: int = 90, insider: str | None = None) -> dict:
    """Form 4 insider transactions from the last `days` days, each classed as buy, sell, award,
    exercise or gift. Filter by insider name (e.g. 'Musk'). Flags cluster buying (3+ buyers)."""
    return data.insider_trades(symbol, days, insider)


@readonly_tool
def get_fund_holdings(symbol: str) -> dict:
    """Top holdings and sector weights of an ETF or mutual fund (e.g. ARKK, QTUM, SMH)."""
    return data.fund_holdings(symbol)


@readonly_tool
def get_news(symbol: str, days: int = 14) -> dict:
    """Recent news headlines for a symbol from the last `days` days: date, title, publisher, link."""
    return data.news(symbol, days)


@readonly_tool
def get_earnings(symbol: str) -> dict:
    """Next earnings date and estimates, plus recent reported EPS against estimates (surprise %)."""
    return data.earnings(symbol)


def main() -> None:
    app.run("stdio")


if __name__ == "__main__":
    main()
