"""Command line for the context and memory layer.

  python -m forecaster.cli init       copy templates into private/ (never overwrites)
  python -m forecaster.cli validate   check the private context files
  python -m forecaster.cli due        list open forecasts that need a price or reason check
  python -m forecaster.cli review     run the feedback loop and append it to lessons.md
  python -m forecaster.cli candles SYMBOL     candlestick patterns now, and what followed them before
  python -m forecaster.cli blind lock|reveal SYMBOL DATE   blind monthly-candle forecast, then the score
  python -m forecaster.cli eval       tune and backtest the model until 70%+ calls hold up (minutes)
  python -m forecaster.cli dossier NVDA short   run the evidence loop for one ticker and horizon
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
