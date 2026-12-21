#!/bin/sh
# Open the SAGA desktop from this checkout on macOS.
set -eu
cd "$(dirname "$0")"

if [ ! -x .venv/bin/saga-desktop ]; then
    cat >&2 <<'HELP'
SAGA isn't set up in this checkout yet. Run these commands here first:
  brew install uv neo4j openjdk@21
  uv sync --locked --python 3.12 --extra desktop
HELP
    exit 1
fi

exec .venv/bin/saga-desktop
