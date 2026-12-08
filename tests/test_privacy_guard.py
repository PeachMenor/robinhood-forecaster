import subprocess
from pathlib import Path

from forecaster.privacy.guard import scan_text

ROOT = Path(__file__).resolve().parent.parent

# Each sample is built at runtime so this file itself stays clean.
D = "$"


def test_blocks_private_paths():
    assert scan_text("private/context/risk_tolerance.md", "")
    assert scan_text("private/memory/forecast_log.jsonl", "")
    assert scan_text(".env", "")
    assert not scan_text("context/templates/risk_tolerance.md", "risk_score: 5")


def test_blocks_sensitive_content():
    samples = [
        f"balance is {D}12,500",
        f"bought {D}2500 of AAPL",
        "account number " + "1234" * 2,
        "gh" + "p_" + "a" * 30,
        "sk-" + "ant-" + "b" * 30,
        "someone" + "@" + "example.com",
        'api_key = "' + "c" * 20 + '"',
    ]
    for s in samples:
        assert scan_text("notes.md", s), s


def test_allows_normal_text():
    for s in ["max_position_pct: 10", f"stock moved {D}5 today", "RSI 28 oversold", "target 12% return"]:
        assert not scan_text("README.md", s), s


def test_repo_files_are_clean():
    """Every file git would publish passes the guard (also runs in CI)."""
    r = subprocess.run([str(ROOT / ".venv/bin/python") if (ROOT / ".venv").exists() else "python",
                        "-m", "forecaster.privacy.guard", "--all"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
