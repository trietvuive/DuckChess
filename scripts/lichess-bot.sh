#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LICHESS_BOT_DIR="$REPO_ROOT/lichess-bot"

if [[ ! -d "$LICHESS_BOT_DIR" ]]; then
    echo "Error: lichess-bot not found at $LICHESS_BOT_DIR" >&2
    echo "Run: git clone https://github.com/lichess-bot-devs/lichess-bot.git lichess-bot" >&2
    exit 1
fi

if [[ ! -f "$LICHESS_BOT_DIR/config.yml" ]]; then
    echo "Error: $LICHESS_BOT_DIR/config.yml not found." >&2
    echo "Create it (see config.docker.yml for an example) and set your Lichess API token." >&2
    exit 1
fi

echo "Building engine (release)..."
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" cargo build --release --bin duck_chess --manifest-path "$REPO_ROOT/Cargo.toml"

if [[ ! -d "$LICHESS_BOT_DIR/venv" ]]; then
    echo "Setting up Python virtual environment..."
    python3 -m venv "$LICHESS_BOT_DIR/venv"
    if [[ -x "$LICHESS_BOT_DIR/venv/Scripts/pip" ]]; then
        "$LICHESS_BOT_DIR/venv/Scripts/pip" install -r "$LICHESS_BOT_DIR/requirements.txt"
    else
        "$LICHESS_BOT_DIR/venv/bin/pip" install -r "$LICHESS_BOT_DIR/requirements.txt"
    fi
fi

cd "$LICHESS_BOT_DIR"
if [[ -f "venv/Scripts/activate" ]]; then
    # shellcheck disable=SC1091
    source venv/Scripts/activate
else
    # shellcheck disable=SC1091
    source venv/bin/activate
fi

python3 "$REPO_ROOT/scripts/configure_bot.py" \
    --template "$LICHESS_BOT_DIR/config.yml" \
    --output "$LICHESS_BOT_DIR/config.yml"

exec python3 "$REPO_ROOT/scripts/run_bot.py" "$@"
