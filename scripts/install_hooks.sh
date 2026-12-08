#!/bin/sh
# Install git hooks that run the privacy guard before every commit and push.
set -e
cd "$(git rev-parse --show-toplevel)"
PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3
for hook in pre-commit pre-push; do
  flag=--staged; [ "$hook" = pre-push ] && flag=--all
  printf '#!/bin/sh\nexec "%s" -m forecaster.privacy.guard %s\n' "$PY" "$flag" > ".git/hooks/$hook"
  chmod +x ".git/hooks/$hook"
done
echo "Privacy hooks installed."
