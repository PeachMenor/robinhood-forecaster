"""Full portfolios of famous fund managers from SEC 13F-HR filings, and how they changed.

A 13F lists every US-listed stock, ETF and listed option a large manager held at quarter
end. It is filed up to 45 days after the quarter ends, so it shows positions that are
6 to 20 weeks old, and it leaves out shorts, cash, bonds and foreign shares.

SEC rules for automated access: a User-Agent with a contact address (we use a random
hashed one from private/.env, SEC_USER_AGENT) and at most 10 requests a second.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import ssl
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / ".cache" / "sec"
SUBMISSIONS_TTL = 6 * 3600        # filing lists change at most a few times a quarter
TICKERS_TTL = 7 * 24 * 3600
MIN_INTERVAL = 0.15               # seconds between SEC requests (under 10 a second)


# ---- HTTP with cache --------------------------------------------------------

def _user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        env = ROOT / "private" / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("SEC_USER_AGENT="):
                    ua = line.split("=", 1)[1].strip().strip('"')
    if not ua:
        raise ValueError("SEC_USER_AGENT is not set: add it to private/.env "
                         '(e.g. SEC_USER_AGENT="robinhood-forecaster <contact email>")')
    return ua


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_last_request = 0.0


def _http_get(url: str) -> bytes:
    global _last_request
    wait = MIN_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    try:
        with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as r:
            return r.read()
    finally:
        _last_request = time.monotonic()


fetch: Callable[[str], bytes] = _http_get  # tests replace this


def _cached(url: str, ttl: float | None) -> bytes:
    """Filings never change once filed (ttl=None keeps them forever); lists are refreshed."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[-1])
    if path.exists() and (ttl is None or time.time() - path.stat().st_mtime < ttl):
        return path.read_bytes()
    body = fetch(url)
    path.write_bytes(body)
    return body


# ---- fund managers ----------------------------------------------------------

@dataclass
class Manager:
    name: str
    filer: str
    cik: int


DEFAULT_MANAGERS = [
    Manager("Warren Buffett", "Berkshire Hathaway", 1067983),
    Manager("Bill Ackman", "Pershing Square Capital", 1336528),
    Manager("Michael Burry", "Scion Asset Management", 1649339),
    Manager("Stanley Druckenmiller", "Duquesne Family Office", 1536411),
    Manager("Cathie Wood", "ARK Investment Management", 1697748),
    Manager("David Tepper", "Appaloosa Management", 1656456),
]


def load_managers(settings: Path | None = None) -> list[Manager]:
    settings = settings or ROOT / "private" / "knowledge_settings.yaml"
    if settings.exists():
        import yaml
        data = yaml.safe_load(settings.read_text()) or {}
        rows = data.get("fund_managers") or []
        if rows:
            return [Manager(r["name"], r.get("filer", r["name"]), int(r["cik"])) for r in rows]
    return list(DEFAULT_MANAGERS)


def find_manager(query: str, managers: list[Manager] | None = None) -> Manager:
    managers = managers or load_managers()
    q = query.strip().lower()
    if q.isdigit():
        for m in managers:
            if m.cik == int(q):
                return m
        return Manager(f"CIK {int(q)}", f"CIK {int(q)}", int(q))
    hits = [m for m in managers if q in m.name.lower() or q in m.filer.lower()]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(m.name for m in managers)
    if not hits:
        raise ValueError(f"No tracked manager matches {query!r}. Tracked: {names}. A CIK number also works.")
    raise ValueError(f"{query!r} matches several managers: {', '.join(m.name for m in hits)}")


# ---- filings ----------------------------------------------------------------

@dataclass
class Filing:
    accession: str
    filed: str
    period: str          # quarter-end date the holdings are as of
    form: str


def filings_13f(cik: int, limit: int = 8) -> list[Filing]:
    """Most recent 13F-HR filings, newest first. An amendment (13F-HR/A) replaces the
    original for its quarter only when it is a full restatement, so originals are preferred."""
    data = json.loads(_cached(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", SUBMISSIONS_TTL))
    rec = data["filings"]["recent"]
    by_period: dict[str, Filing] = {}
    for form, acc, filed, period in zip(rec["form"], rec["accessionNumber"], rec["filingDate"], rec["reportDate"]):
        if form == "13F-HR" and period not in by_period:
            by_period[period] = Filing(acc, filed, period, form)
    return sorted(by_period.values(), key=lambda f: f.period, reverse=True)[:limit]


@dataclass
class Holding:
    issuer: str
    title_of_class: str
    cusip: str
    value_usd: float
    shares: float
    put_call: str = ""                   # "", "PUT" or "CALL"
    ticker: str | None = None
    ticker_candidates: list[str] = field(default_factory=list)
    weight_pct: float = 0.0

    @property
    def key(self) -> tuple[str, str]:
        return self.cusip, self.put_call


def _text(el, tag: str, ns: str) -> str:
    found = el.find(f"{ns}{tag}")
    return (found.text or "").strip() if found is not None else ""


def parse_information_table(xml: bytes) -> list[Holding]:
    """Parse the information table and merge rows for the same security (managers often
    split one position across several rows by sub-adviser)."""
    root = ET.fromstring(xml)
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    merged: dict[tuple, Holding] = {}
    for row in root.iter(f"{ns}infoTable"):
        sh = row.find(f"{ns}shrsOrPrnAmt")
        h = Holding(
            issuer=_text(row, "nameOfIssuer", ns),
            title_of_class=_text(row, "titleOfClass", ns),
            cusip=_text(row, "cusip", ns).upper(),
            value_usd=float(_text(row, "value", ns) or 0),
            shares=float(_text(sh, "sshPrnamt", ns) or 0) if sh is not None else 0.0,
            put_call=_text(row, "putCall", ns).upper(),
        )
        if h.key in merged:
            merged[h.key].value_usd += h.value_usd
            merged[h.key].shares += h.shares
        else:
            merged[h.key] = h
    holdings = list(merged.values())
    total = sum(h.value_usd for h in holdings) or 1.0
    for h in holdings:
        h.weight_pct = round(h.value_usd / total * 100, 3)
    return sorted(holdings, key=lambda h: h.value_usd, reverse=True)


def holdings_for(cik: int, filing: Filing) -> list[Holding]:
    acc = filing.accession.replace("-", "")
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}"
    index = json.loads(_cached(f"{base}/index.json", None))
    names = [i["name"] for i in index["directory"]["item"]]
    tables = [n for n in names if n.lower().endswith(".xml") and n.lower() != "primary_doc.xml"]
    if not tables:
        raise ValueError(f"Filing {filing.accession} has no information table")
    holdings = parse_information_table(_cached(f"{base}/{tables[0]}", None))
    map_tickers(holdings)
    return holdings


# ---- issuer name -> ticker --------------------------------------------------
# 13F rows carry a CUSIP and an abbreviated issuer name ("ALLY FINL INC"); the SEC's free
# ticker list has full names ("Ally Financial Inc."). We match on normalised names and
# leave the ticker empty when unsure rather than guess.

ABBREV = {
    "FINL": "FINANCIAL", "HLDGS": "HOLDINGS", "HLDG": "HOLDING", "INTL": "INTERNATIONAL",
    "TECHNOLOGIES": "TECHNOLOGY", "TECH": "TECHNOLOGY", "GRP": "GROUP", "SYS": "SYSTEMS",
    "COMMUNICATIONS": "COMMUNICATION", "COMMUNICATNS": "COMMUNICATION", "MGMT": "MANAGEMENT",
    "SVCS": "SERVICES", "PPTYS": "PROPERTIES", "PETE": "PETROLEUM", "PHARMACEUTICALS": "PHARMACEUTICAL",
    "PHARMA": "PHARMACEUTICAL", "AMER": "AMERICA", "NATL": "NATIONAL", "BANCORPORATION": "BANCORP",
    "ENTMT": "ENTERTAINMENT", "SOLUTIONS": "SOLUTION", "SCIENCES": "SCIENCE", "LABS": "LABORATORIES",
    "MTRS": "MOTORS", "RES": "RESOURCES", "MED": "MEDICAL", "ENGR": "ENGINEERING", "PRODS": "PRODUCTS",
    "INDS": "INDUSTRIES", "CHEM": "CHEMICAL", "ELEC": "ELECTRIC", "BK": "BANK", "PWR": "POWER",
    "MATLS": "MATERIALS", "MFG": "MANUFACTURING", "MNG": "MINING", "HLDNGS": "HOLDINGS", "PAC": "PACIFIC",
    "COS": "COMPANIES", "MANUFACTU": "MANUFACTURING", "MANUFAC": "MANUFACTURING", "SEMICONDUCTOR": "SEMICONDUCTOR",
}
DROP = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "LP", "LLC", "SA", "NV",
        "AG", "SE", "THE", "NEW", "DEL", "DE", "CL", "CLASS", "A", "B", "C", "COM", "SHS", "ORD", "ADR",
        "SPONSORED", "ETF", "TR", "TRUST", "HOLDINGS", "HOLDING", "GROUP", "N", "V", "L", "P", "PL",
        "PUBLIC", "SPA", "MTN", "BE", "AND"}

# Companies with several share classes: the CUSIP says which class the fund holds.
CUSIP_TICKERS = {
    "02079K305": "GOOGL", "02079K107": "GOOG", "084670108": "BRK-A", "084670702": "BRK-B",
    "35137L105": "FOXA", "35137L204": "FOX", "526057104": "LEN", "526057302": "LEN-B",
    "98954M101": "ZG", "98954M200": "Z", "530909100": "LLYVA", "530909308": "LLYVK",
    "369604301": "GE", "422806109": "HEI", "422806208": "HEI-A",
}
STALE_AFTER_DAYS = 200        # a 13F older than this means the manager may have stopped filing


def normalise(name: str) -> str:
    """Upper case, expand abbreviations, drop legal suffixes and sort the words, so
    'HORTON D R INC /DE/' and 'D R HORTON INC' give the same key."""
    name = re.sub(r"\s*/.*$", "", name.upper())          # 'VERISIGN INC/CA', 'NU HOLDINGS LTD/CAYMAN'
    words = re.sub(r"[^A-Z0-9 ]", " ", name.replace("&", " AND ")).split()
    words = [ABBREV.get(w, w) for w in words]
    return " ".join(sorted(w for w in words if w not in DROP))


def _plain(t: str) -> bool:
    """Common shares, not preferreds, warrants, units, rights or foreign OTC lines."""
    return "-" not in t and not re.search(r"(W|WS|WW|WT|U|R|RT)$", t[-2:] if len(t) > 3 else "") \
        and not (len(t) == 5 and t[-1] in "FY")


_ticker_index: dict[str, list[str]] | None = None


def ticker_index() -> dict[str, list[str]]:
    global _ticker_index
    if _ticker_index is None:
        rows = json.loads(_cached("https://www.sec.gov/files/company_tickers.json", TICKERS_TTL)).values()
        idx: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            idx[normalise(r["title"])].append(r["ticker"].upper())
        _ticker_index = dict(idx)
    return _ticker_index


def map_tickers(holdings: list[Holding]) -> None:
    idx = ticker_index()
    keys = list(idx)
    for h in holdings:
        if h.cusip in CUSIP_TICKERS:
            h.ticker = CUSIP_TICKERS[h.cusip]
            h.ticker_candidates = [h.ticker]
            continue
        n = normalise(h.issuer)
        cands = idx.get(n)
        if not cands and n:
            close = difflib.get_close_matches(n, keys, n=1, cutoff=0.92)
            cands = idx[close[0]] if close else None
        if not cands:
            continue
        plain = [t for t in cands if _plain(t)] or cands
        h.ticker_candidates = cands
        # One common-share ticker left: use it. Several (a multi-class company not in
        # CUSIP_TICKERS): leave the choice to the caller rather than guess.
        short = [t for t in plain if len(t) <= 4]
        h.ticker = plain[0] if len(plain) == 1 else (short[0] if len(short) == 1 else None)


# ---- portfolio views ----------------------------------------------------------

def _stale(period: str) -> bool:
    from datetime import date
    return (date.today() - date.fromisoformat(period)).days > STALE_AFTER_DAYS


def _holding_dict(h: Holding) -> dict:
    return {"issuer": h.issuer, "ticker": h.ticker, "ticker_candidates": h.ticker_candidates or None,
            "class": h.title_of_class, "cusip": h.cusip, "put_call": h.put_call or None,
            "value_usd": h.value_usd, "shares": h.shares, "weight_pct": h.weight_pct}


def portfolio(manager: str, top: int = 25) -> dict:
    m = find_manager(manager)
    filings = filings_13f(m.cik, limit=1)
    if not filings:
        raise ValueError(f"No 13F-HR filings found for {m.filer} (CIK {m.cik})")
    f = filings[0]
    hs = holdings_for(m.cik, f)
    top = max(1, min(top, 200))
    return {"manager": m.name, "filer": m.filer, "cik": m.cik, "as_of": f.period, "filed": f.filed,
            "stale": _stale(f.period),
            "positions": len(hs), "total_value_usd": sum(h.value_usd for h in hs),
            "top_10_weight_pct": round(sum(h.weight_pct for h in hs[:10]), 2),
            "holdings": [_holding_dict(h) for h in hs[:top]],
            "unmatched_tickers": sum(1 for h in hs if not h.ticker),
            "note": "Positions at quarter end, filed up to 45 days later. Long US positions only: "
                    "no shorts, cash, bonds or foreign shares. PUT/CALL rows are option exposure."}


@dataclass
class Change:
    holding: Holding
    action: str          # new | added | reduced | exited | unchanged
    shares_change_pct: float | None
    prev_weight_pct: float


def compare(current: list[Holding], previous: list[Holding]) -> list[Change]:
    prev = {h.key: h for h in previous}
    out = []
    for h in current:
        p = prev.pop(h.key, None)
        if p is None:
            out.append(Change(h, "new", None, 0.0))
            continue
        pct = (h.shares - p.shares) / p.shares * 100 if p.shares else None
        action = "unchanged" if pct is not None and abs(pct) < 0.5 else ("added" if (pct or 0) > 0 else "reduced")
        out.append(Change(h, action, round(pct, 2) if pct is not None else None, p.weight_pct))
    for p in prev.values():
        gone = Holding(p.issuer, p.title_of_class, p.cusip, 0.0, 0.0, p.put_call, p.ticker, p.ticker_candidates, 0.0)
        out.append(Change(gone, "exited", -100.0, p.weight_pct))
    return out


def changes(manager: str, include_unchanged: bool = False) -> dict:
    m = find_manager(manager)
    fs = filings_13f(m.cik, limit=2)
    if len(fs) < 2:
        raise ValueError(f"Need two quarters of 13F filings for {m.filer}; found {len(fs)}")
    cur, prev = holdings_for(m.cik, fs[0]), holdings_for(m.cik, fs[1])
    rows = compare(cur, prev)
    order = {"new": 0, "exited": 1, "added": 2, "reduced": 3, "unchanged": 4}
    rows.sort(key=lambda c: (order[c.action], -max(c.holding.weight_pct, c.prev_weight_pct)))
    counts = defaultdict(int)
    for c in rows:
        counts[c.action] += 1
    return {"manager": m.name, "filer": m.filer, "as_of": fs[0].period, "compared_with": fs[1].period,
            "filed": fs[0].filed, "stale": _stale(fs[0].period), "counts": dict(counts),
            "changes": [{**_holding_dict(c.holding), "action": c.action,
                         "shares_change_pct": c.shares_change_pct, "prev_weight_pct": c.prev_weight_pct}
                        for c in rows if include_unchanged or c.action != "unchanged"]}


def famous_moves(symbol: str) -> dict:
    """Which tracked managers hold this stock, and whether they bought or sold it last quarter."""
    sym = symbol.strip().upper()
    out, errors = [], {}
    for m in load_managers():
        try:
            fs = filings_13f(m.cik, limit=2)
            if not fs:
                continue
            cur = holdings_for(m.cik, fs[0])
            prev = holdings_for(m.cik, fs[1]) if len(fs) > 1 else []
            for c in compare(cur, prev):
                if sym == c.holding.ticker or sym in c.holding.ticker_candidates:
                    out.append({"manager": m.name, "filer": m.filer, "as_of": fs[0].period,
                                "stale": _stale(fs[0].period),
                                "action": c.action, "put_call": c.holding.put_call or None,
                                "shares_change_pct": c.shares_change_pct,
                                "weight_pct": c.holding.weight_pct, "prev_weight_pct": c.prev_weight_pct})
        except Exception as e:  # one manager failing should not hide the others
            errors[m.name] = str(e)
    return {"symbol": sym, "moves": out, "errors": errors or None,
            "note": "From the two latest 13F filings of each tracked manager; positions are weeks old."}
