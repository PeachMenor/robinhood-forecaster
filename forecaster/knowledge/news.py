"""A dated record of market-moving news, kept in private/knowledge/news.jsonl.

Headlines come from two places: Yahoo (collect(), automatic per ticker) and web search
(the agent passes what it found to record()). Each item is tagged with the tickers it is
about and whether it is bullish, bearish or neutral. A simple word list gives a first
tag; when the agent has read the story it records its own tag, which wins.

Layer 3 reads window(): the last 14 days, newest first, with a net tone per ticker.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..yfinance_mcp import data

ROOT = Path(__file__).resolve().parent.parent.parent
NEWS_FILE = ROOT / "private" / "knowledge" / "news.jsonl"
SENTIMENTS = {"bullish", "bearish", "neutral"}
IMPACTS = {"low", "medium", "high"}
MARKET = "MARKET"     # tag for news about the whole market (Fed, CPI, tariffs ...)

BULL = {"beat", "beats", "surge", "surges", "soar", "soars", "jump", "jumps", "rally", "rallies", "record",
        "upgrade", "upgrades", "upgraded", "raise", "raises", "raised", "boost", "boosts", "wins", "win",
        "approval", "approved", "buyback", "outperform", "strong", "growth", "partnership", "contract",
        "expands", "breakthrough", "bullish", "higher", "gain", "gains", "tops", "exceeds", "rebound"}
BEAR = {"miss", "misses", "missed", "plunge", "plunges", "drop", "drops", "fall", "falls", "slump", "slumps",
        "downgrade", "downgrades", "downgraded", "cut", "cuts", "lawsuit", "probe", "investigation", "recall",
        "warning", "warns", "weak", "layoffs", "bearish", "lower", "loss", "losses", "decline", "declines",
        "tariff", "tariffs", "ban", "halt", "delay", "delays", "fraud", "sell-off", "selloff", "short"}
HIGH_IMPACT = {"earnings", "guidance", "fda", "acquire", "acquisition", "merger", "sec", "doj", "bankruptcy",
               "fed", "rate", "cpi", "inflation", "tariff", "tariffs", "ban", "export", "downgrade", "upgrade"}


def lexicon_tone(text: str) -> tuple[str, str]:
    words = set(re.findall(r"[a-z\-]+", text.lower()))
    score = len(words & BULL) - len(words & BEAR)
    tone = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
    impact = "high" if words & HIGH_IMPACT else "medium" if score else "low"
    return tone, impact


def _id(url: str | None, title: str) -> str:
    key = (url or "").split("?")[0] or re.sub(r"\W+", " ", title.lower()).strip()
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


class NewsStore:
    def __init__(self, path: Path | str = NEWS_FILE):
        self.path = Path(path)

    def _load(self) -> dict[str, dict]:
        items: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    it = json.loads(line)
                    if it["id"] in items:          # a later line updates the item (merged tags)
                        items[it["id"]].update(it)
                    else:
                        items[it["id"]] = it
        return items

    def record(self, items: list[dict], source: str = "web_search") -> dict:
        """Add headlines. Each item: title (required), date, url, publisher, symbols,
        and optionally sentiment, impact and why (the agent's own reading)."""
        existing = self._load()
        added = updated = 0
        lines = []
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for raw in items:
            title = (raw.get("title") or "").strip()
            if not title:
                continue
            symbols = sorted({s.strip().upper() for s in raw.get("symbols") or [] if s and s.strip()}) or [MARKET]
            tone, impact = lexicon_tone(title + " " + (raw.get("summary") or ""))
            item = {"id": _id(raw.get("url"), title), "date": raw.get("date"), "title": title,
                    "publisher": raw.get("publisher"), "url": raw.get("url"), "symbols": symbols,
                    "sentiment": tone, "impact": impact, "tagged_by": "lexicon", "why": None,
                    "source": raw.get("source") or source, "recorded_at": now}
            if raw.get("sentiment"):
                if raw["sentiment"] not in SENTIMENTS:
                    raise ValueError(f"sentiment must be one of {sorted(SENTIMENTS)}")
                item.update(sentiment=raw["sentiment"], tagged_by="agent", why=raw.get("why"))
            if raw.get("impact"):
                if raw["impact"] not in IMPACTS:
                    raise ValueError(f"impact must be one of {sorted(IMPACTS)}")
                item["impact"] = raw["impact"]
            old = existing.get(item["id"])
            if old:
                merged = sorted(set(old["symbols"]) | set(symbols))
                agent_tag = item["tagged_by"] == "agent"
                if merged == old["symbols"] and not agent_tag:
                    continue
                patch = {"id": item["id"], "symbols": merged}
                if agent_tag:
                    patch.update(sentiment=item["sentiment"], impact=item["impact"], tagged_by="agent", why=item["why"])
                lines.append(patch)
                old.update(patch)
                updated += 1
            else:
                existing[item["id"]] = item
                lines.append(item)
                added += 1
        if lines:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                for it in lines:
                    f.write(json.dumps(it) + "\n")
        return {"added": added, "updated": updated, "total": len(existing)}

    # ---- web-search bookkeeping: the evidence loop needs to know a search was done,
    # even when it found nothing worth recording.
    @property
    def _searches_path(self) -> Path:
        return self.path.with_name("news_searches.json")

    def mark_searched(self, symbols: list[str]) -> None:
        p = self._searches_path
        done = json.loads(p.read_text()) if p.exists() else {}
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for sym in symbols:
            done[sym.strip().upper()] = now
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(done, indent=1))

    def last_searched(self, symbol: str) -> datetime | None:
        p = self._searches_path
        if not p.exists():
            return None
        return _parse_date(json.loads(p.read_text()).get(symbol.strip().upper()))

    def collect(self, symbols: list[str], days: int = 14) -> dict:
        """Pull Yahoo headlines for each symbol (SPY counts as market news) into the store."""
        if len(symbols) > 40:
            raise ValueError("At most 40 symbols per call")
        added = updated = 0
        errors = {}
        for sym in symbols:
            try:
                arts = data.news(sym, days)["articles"]
            except Exception as e:
                errors[sym] = str(e)
                continue
            tag = MARKET if sym.upper() in {"SPY", "^GSPC", "QQQ"} else sym.upper()
            r = self.record([{**a, "symbols": [tag]} for a in arts], source="yahoo")
            added += r["added"]
            updated += r["updated"]
        return {"added": added, "updated": updated, "errors": errors or None}

    def window(self, symbol: str | None = None, days: int = 14, include_market: bool = True,
               limit: int = 60) -> dict:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        sym = symbol.strip().upper() if symbol else None
        rows = []
        for it in self._load().values():
            d = _parse_date(it.get("date") or it.get("recorded_at"))
            if d is None or d < cutoff:
                continue
            if sym and sym not in it["symbols"] and not (include_market and MARKET in it["symbols"]):
                continue
            rows.append(it)
        rows.sort(key=lambda it: it.get("date") or it.get("recorded_at") or "", reverse=True)
        tone: dict[str, dict] = defaultdict(
            lambda: {"bullish": 0, "bearish": 0, "neutral": 0, "high_impact": 0, "net_score": 0})
        weight = {"low": 1, "medium": 2, "high": 3}
        for it in rows:
            for s in it["symbols"]:
                t = tone[s]
                t[it["sentiment"]] += 1
                t["high_impact"] += it["impact"] == "high"
                t["net_score"] += {"bullish": 1, "bearish": -1}.get(it["sentiment"], 0) * weight[it["impact"]]
        return {"symbol": sym, "days": days, "count": len(rows), "tone_by_symbol": dict(tone),
                "items": rows[:limit],
                "note": "tagged_by 'lexicon' is a word-list guess from the headline; 'agent' means the story was read. "
                        "net_score: bullish minus bearish, weighted by impact (low 1, medium 2, high 3)."}
