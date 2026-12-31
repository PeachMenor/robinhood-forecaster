"""Command line for the context and memory layer.

  python -m forecaster.cli init       copy templates into private/ (never overwrites)
  python -m forecaster.cli validate   check the private context files
  python -m forecaster.cli due        list open forecasts that need a price or reason check
  python -m forecaster.cli review     run the feedback loop and append it to lessons.md
  python -m forecaster.cli candles SYMBOL     candlestick patterns now, and what followed them before
  python -m forecaster.cli blind lock|reveal SYMBOL DATE   blind monthly-candle forecast, then the score
  python -m forecaster.cli eval       tune and backtest the model until 70%+ calls hold up (minutes)
  python -m forecaster.cli dossier NVDA short   run the evidence loop for one ticker and horizon
  python -m forecaster.cli forecast [NVDA AMD ...] [--log] [--quotes FILE]   calls, sizes and the risk mix
  python -m forecaster.cli check      update open calls: stops, targets, expiries, reasons
  python -m forecaster.cli options-test         would short-term calls and puts have made money?
  python -m forecaster.cli patterns [SYMBOL]    the 2021 pattern map's test, or a stock's patterns now
"""
from __future__ import annotations

import shutil
import sys
from datetime import date
from pathlib import Path

from .context.schema import CONTEXT_FILES, ContextError, load_profile
from .memory.feedback import summary_markdown
from .memory.forecast_log import ForecastLog

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "context" / "templates"
PRIVATE = ROOT / "private"
CONTEXT_DIR = PRIVATE / "context"
MEMORY_DIR = PRIVATE / "memory"
FORECAST_LOG = MEMORY_DIR / "forecast_log.jsonl"

MEMORY_SEEDS = {
    "lessons.md": "# Lessons\n\nFeedback reviews are appended here by `python -m forecaster.cli review`.\n",
    "preference_changes.md": "# Preference changes\n\nDated record of every change to the context files.\n",
    "portfolio_snapshot.json": "{}\n",
    "forecast_log.jsonl": "",
}


def init(root: Path = PRIVATE) -> list[Path]:
    created = []
    (root / "context").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    for name in CONTEXT_FILES:
        dest = root / "context" / f"{name}.md"
        if not dest.exists():
            shutil.copy(TEMPLATES / f"{name}.md", dest)
            created.append(dest)
    for name, seed in MEMORY_SEEDS.items():
        dest = root / "memory" / name
        if not dest.exists():
            dest.write_text(seed)
            created.append(dest)
    return created


def _forecast(args: list[str]) -> int:
    import json
    from .context.constraints import PortfolioState
    from .forecast import engine, options_test
    from .knowledge import backtest
    quotes, names, i = None, [], 0
    while i < len(args):
        if args[i] == "--quotes":
            quotes = json.loads(Path(args[i + 1]).read_text())
            i += 1
        elif not args[i].startswith("--"):
            names.append(args[i])
        i += 1
    params = backtest.load_params()
    if not params:
        print("Run  python -m forecaster.cli eval  first", file=sys.stderr)
        return 1
    snap = json.loads((MEMORY_DIR / "portfolio_snapshot.json").read_text() or "{}")
    held = PortfolioState(snap.get("position_pct", {}), snap.get("sector_pct", {}), snap.get("cash_pct", 0.0))
    log = ForecastLog(FORECAST_LOG)
    r = engine.run(load_profile(CONTEXT_DIR), params, options_test.load(), list(log.state().values()), held,
                   names or None, quotes=quotes, log=lambda m: print(m, file=sys.stderr))
    path = engine.save(r, PRIVATE / "reports")
    if "--log" in args and r["searches"]:
        print("Not logged: some calls still wait for a news search")
    elif "--log" in args:
        print(f"{len(engine.record(r, log))} calls logged")
    print(engine.markdown(r))
    for s, q in r["searches"].items():
        print(f"SEARCH {s}: " + " | ".join(q))
    print(f"Saved to {path.relative_to(ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "help"
    if cmd == "init":
        made = init()
        print("\n".join(f"created {p.relative_to(ROOT)}" for p in made) or "private/ already set up")
    elif cmd == "validate":
        try:
            p = load_profile(CONTEXT_DIR)
        except ContextError as e:
            print(e, file=sys.stderr)
            return 1
        print(f"Context OK: risk {p.risk_score}/10, priority {p.priority}, "
              f"horizons " + ", ".join(f"{h.name} {h.allocation_pct:g}%" for h in p.horizons.values()))
    elif cmd == "due":
        log, today = ForecastLog(FORECAST_LOG), date.today()
        for s in log.due_for_resolution(today):
            print(f"RESOLVE  {s.forecast.ticker} {s.forecast.horizon} ({s.forecast.id}) target {s.forecast.target_date}")
        for s in log.due_for_checkpoint(today):
            print(f"CHECK    {s.forecast.ticker} {s.forecast.horizon} ({s.forecast.id})")
    elif cmd == "eval":
        from .knowledge import backtest
        p = load_profile(CONTEXT_DIR)
        result = backtest.run_parallel(stop_pct=p.stop_loss_pct, target=p.min_confidence_to_trade)
        backtest.save(result)
        print(backtest.report_markdown(result))
    elif cmd == "candles":
        from .knowledge import candles, technicals
        if len(argv) < 2:
            print("usage: python -m forecaster.cli candles SYMBOL")
            return 1
        df = technicals.load_bars(argv[1], "10y")
        for r in candles.recent(df, 10):
            print(f"{r['date']}  {r['pattern']} ({r['textbook']})")
        print(f"\nWhat followed each pattern on {argv[1].upper()} over the next 10 days, 10 years "
              "(edge against similar days; |t| under 3 is noise):")
        for r in candles.study({argv[1]: df}):
            print(f"  {r['pattern']:22} seen {r['seen']:4}  edge {r['edge_pct']}%  t {r['t']}")
    elif cmd == "blind":
        import json
        from .knowledge import blind
        if len(argv) < 4 or argv[1] not in ("lock", "reveal"):
            print("usage: python -m forecaster.cli blind lock|reveal SYMBOL YYYY-MM-DD")
            return 1
        out = getattr(blind, argv[1])(argv[2].upper(), date.fromisoformat(argv[3]))
        print(json.dumps(out, indent=1, default=float))
    elif cmd == "dossier":
        import json
        from .knowledge import evidence
        from .memory.feedback import category_weights
        if len(argv) < 3:
            print("usage: python -m forecaster.cli dossier SYMBOL short|medium|long")
            return 1
        p = load_profile(CONTEXT_DIR)
        cw = category_weights(list(ForecastLog(FORECAST_LOG).state().values()))
        out = evidence.run(argv[1], argv[2], stop_pct=p.stop_loss_pct, category_weights=cw)
        print(json.dumps(out, indent=1, default=str))
    elif cmd == "forecast":
        return _forecast(argv[1:])
    elif cmd == "check":
        from .forecast import tracking
        rows = tracking.check(ForecastLog(FORECAST_LOG))
        for r in rows:
            print("  ".join(f"{v}" for k, v in r.items() if k != "id") + (" %" if "return_pct" in r else ""))
        print(f"{len(rows)} open calls checked")
    elif cmd == "options-test":
        from .forecast import options_test
        result = options_test.run()
        options_test.save(result)
        for kind, r in result["kinds"].items():
            for m, v in r["by_markup"].items():
                print(f"{kind} at {m}x volatility: {r['trades']} trades, {v['avg_return_pct']:+}% each, won "
                      f"{v['win_rate']:.0%}; buying it on every stock {v['every_stock_avg_pct']:+}%")
            print(f"{kind}: {'PASSED' if r['passed'] else 'not passed'}")
    elif cmd == "patterns":
        import json
        from .knowledge import pattern_study, patterns, technicals
        if len(argv) > 1:
            for r in patterns.recent(technicals.load_bars(argv[1].upper(), "2y")):
                print(f"{r['date']}  {r['pattern']} ({r['type']}, {r['textbook']})")
            return 0
        for group in ("map", "new"):
            f = pattern_study.DIR / f"result_{group}.json"
            if f.exists():
                r = json.loads(f.read_text())["map"]
                print(f"{'100 mapped' if group == 'map' else '50 new'} stocks: {r['trades']} trades, {r['net_pct']:+}% each after "
                      f"costs, similar stocks {r['peers_pct']:+}%, t {r['edge_t']}: {'PASSED' if r['passed'] else 'not passed'}")
    elif cmd == "review":
        text = summary_markdown(list(ForecastLog(FORECAST_LOG).state().values()))
        with (MEMORY_DIR / "lessons.md").open("a") as f:
            f.write("\n" + text)
        print(text)
    else:
        print(__doc__)
        return 0 if cmd == "help" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
