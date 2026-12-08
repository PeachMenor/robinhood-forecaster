"""Block personal or financial data from reaching the public repo.

Run as a git pre-commit hook (staged files) and in CI (all tracked files):
    python -m forecaster.privacy.guard --staged
    python -m forecaster.privacy.guard --all

A line can opt out with the marker  privacy-allow  (used only in this module's tests).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

BLOCKED_PATHS = [
    re.compile(r"(^|/)private/"),
    re.compile(r"(^|/)\.env(\..*)?$"),
    re.compile(r"\.(pem|key|p12)$"),
    re.compile(r"(^|/)forecast_log\.jsonl$"),
    re.compile(r"(^|/)portfolio_snapshot\.json$"),
]

CONTENT_RULES = {
    "dollar amount of 1,000 or more": re.compile(r"\$\s?(\d{1,3}(,\d{3})+|\d{4,})(\.\d+)?"),
    "account or routing number": re.compile(r"(?i)\b(account|acct|routing|aba)\b[^\n]{0,25}?\d{6,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "Anthropic or OpenAI key": re.compile(r"\bsk-(ant-)?[A-Za-z0-9_\-]{20,}"),
    "AWS key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "assigned secret": re.compile(r"(?i)\b(api[_-]?key|secret|password|token)\b\s*[:=]\s*['\"][^'\"\s]{12,}['\"]"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[A-Za-z]\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}
ALLOW_MARKER = "privacy-allow"


def scan_text(path: str, text: str) -> list[str]:
    findings = []
    for pat in BLOCKED_PATHS:
        if pat.search(path):
            findings.append(f"{path}: this path must never be committed")
            return findings
    for lineno, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARKER in line:
            continue
        for name, pat in CONTENT_RULES.items():
            if pat.search(line):
                findings.append(f"{path}:{lineno}: looks like a {name}")
    return findings


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def staged_files() -> list[tuple[str, str]]:
    names = [n for n in _git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines() if n]
    out = []
    for n in names:
        try:
            out.append((n, _git("show", f":{n}")))
        except (subprocess.CalledProcessError, UnicodeDecodeError):
            out.append((n, ""))
    return out


def tracked_files() -> list[tuple[str, str]]:
    out = []
    for n in _git("ls-files").splitlines():
        p = Path(n)
        try:
            out.append((n, p.read_text() if p.is_file() else ""))
        except UnicodeDecodeError:
            out.append((n, ""))
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    files = staged_files() if "--staged" in argv else tracked_files()
    findings = [f for name, text in files for f in scan_text(name, text)]
    if findings:
        print("Privacy guard blocked this:\n  " + "\n  ".join(findings), file=sys.stderr)
        print("Move personal data into private/ (git-ignored) or remove it.", file=sys.stderr)
        return 1
    print(f"Privacy guard: {len(files)} file(s) clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
