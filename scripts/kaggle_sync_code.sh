#!/usr/bin/env bash
# Upload a snapshot of the code (bilgetr/, scripts/, tests/) as a PRIVATE Kaggle dataset.
# Everything sits inside one folder so the CLI uploads a single zip (loose files fail on Windows).
# Usage: bash scripts/kaggle_sync_code.sh "message"
set -euo pipefail
SLUG="bilge-9b-instruct-tr-code"
USER_NAME="$(kaggle config view 2>/dev/null | awk -F': ' '/username/{print $2}')"
TMP="outputs/kaggle_code"
rm -rf "$TMP" && mkdir -p "$TMP/bilge"
cp -r bilgetr scripts tests requirements.txt "$TMP/bilge/"
git log --oneline -1 > "$TMP/bilge/CODE_VERSION"
find "$TMP" -name __pycache__ -prune -exec rm -rf {} +
cat > "$TMP/dataset-metadata.json" <<JSON
{"title": "$SLUG", "id": "$USER_NAME/$SLUG", "licenses": [{"name": "apache-2.0"}]}
JSON
if kaggle datasets files "$USER_NAME/$SLUG" >/dev/null 2>&1; then
  kaggle datasets version -p "$TMP" -m "${1:-code update}" --dir-mode zip
else
  kaggle datasets create -p "$TMP" --dir-mode zip   # private by default
fi
