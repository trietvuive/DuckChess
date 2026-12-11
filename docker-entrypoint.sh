#!/usr/bin/env bash
set -euo pipefail

python3 /app/configure_bot.py \
    --template /app/config.yml.template \
    --output /app/config.yml \
    --token-env LICHESS_BOT_TOKEN

exec python3 lichess-bot.py "$@"
