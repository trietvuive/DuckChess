#!/usr/bin/env bash
set -euo pipefail

python3 /app/configure_bot.py \
    --template /app/config.yml.template \
    --output /app/config.yml \
    --token-env LICHESS_BOT_TOKEN

# Remove token from the child process environment once materialized in /app/config.yml (0600).
unset LICHESS_BOT_TOKEN

exec python3 /app/run_bot.py "$@"
