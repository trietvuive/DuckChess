#!/usr/bin/env bash
set -euo pipefail

# Autotrain: train NNUE -> install net.bin -> rebuild engine
#
# Usage:
#   ./scripts/train.sh                             # train with defaults
#   ./scripts/train.sh --superbatches 800          # override any train_nnue flag
#   ./scripts/train.sh --data path/to/file.binpack # train on custom data (skips download)
#   ./scripts/train.sh --plot checkpoints/.../log.txt
#
# Environment variables (optional):
#   CARGO   - path to cargo binary (default: cargo)
#   THREADS - CPU threads for training (default: all cores)

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

CARGO="${CARGO:-cargo}"
THREADS="${THREADS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"
DATA_DIR="$REPO_DIR/data"
NET_DST="$REPO_DIR/src/engine/eval/nnue/net.bin"

HF_BASE="https://huggingface.co/datasets/official-stockfish/master-smallnet-binpacks/resolve/main"

usage() {
    cat <<'EOF'
Usage: ./scripts/train.sh [train_nnue options...]

Trains the DuckChess NNUE using bullet_lib, installs the latest checkpoint's
quantised.bin into src/engine/eval/nnue/net.bin, and rebuilds duck_chess.

Examples:
  ./scripts/train.sh
  ./scripts/train.sh --superbatches 800 --threads 8
  ./scripts/train.sh --data /path/to/custom.binpack
  ./scripts/train.sh --plot checkpoints/duckchess_nnue-400/log.txt

Environment variables:
  CARGO    Cargo binary path (default: cargo)
  THREADS  Default training threads when --threads is not passed (default: CPU count)
EOF
}

download() {
    local name="$1"
    local url="$2"
    local dest="$DATA_DIR/$name"
    local part="$dest.part"
    if [[ -f "$dest" ]]; then
        return
    fi
    echo "Downloading $name ..."
    trap 'rm -f "$part"' ERR INT TERM
    curl -fSL --progress-bar "$url" -o "$part"
    mv "$part" "$dest"
    trap - ERR INT TERM
    echo "Downloaded $name ($(du -h "$dest" | cut -f1))"
}

ensure_data() {
    mkdir -p "$DATA_DIR"
    download "test77-jan2022.binpack" \
        "$HF_BASE/test77-jan2022-2tb7p.high-simple-eval-1k.min-v2.binpack"
    download "test79-may2022.binpack" \
        "$HF_BASE/test79-may2022-16tb7p-filter-v6-dd.min-mar2023.unmin.high-simple-eval-1k.min-v2.binpack"
}

HAS_DATA_ARG=0
HAS_THREADS_ARG=0
for arg in "$@"; do
    case "$arg" in
        --help|-h)
            usage
            exit 0
            ;;
        --plot)
            exec "$CARGO" run --bin train_nnue --features train --release -- "$@"
            ;;
        --data|--data=*)
            HAS_DATA_ARG=1
            ;;
        --threads|--threads=*)
            HAS_THREADS_ARG=1
            ;;
    esac
done

if [[ "$HAS_DATA_ARG" -eq 0 ]]; then
    ensure_data
fi

EXTRA_ARGS=()
if [[ "$HAS_THREADS_ARG" -eq 0 ]]; then
    EXTRA_ARGS+=(--threads "$THREADS")
fi

echo ""
echo "=============================================================="
echo "  NNUE Training"
if [[ "$HAS_THREADS_ARG" -eq 0 ]]; then
    echo "  threads: $THREADS"
fi
if [[ "$HAS_DATA_ARG" -eq 0 ]]; then
    echo "  data:    $DATA_DIR"
fi
echo "=============================================================="
echo ""

"$CARGO" run --bin train_nnue --features train --release -- \
    "${EXTRA_ARGS[@]}" \
    "$@"

LATEST_CKPT="$(ls -dt checkpoints/duckchess_nnue-*/ 2>/dev/null | head -n 1 || true)"
LATEST_CKPT="${LATEST_CKPT%/}"

if [[ -z "$LATEST_CKPT" ]]; then
    echo "Error: No checkpoint found in checkpoints/" >&2
    exit 1
fi

QUANTISED="$LATEST_CKPT/quantised.bin"
if [[ ! -f "$QUANTISED" ]]; then
    echo "Error: Missing $QUANTISED" >&2
    exit 1
fi

echo ""
echo "Installing $(basename "$LATEST_CKPT")/quantised.bin -> net.bin"
cp "$QUANTISED" "$NET_DST"

echo "Rebuilding duck_chess (release)..."
"$CARGO" build --release --bin duck_chess

echo ""
echo "=============================================================="
echo "  Done! net.bin updated, duck_chess rebuilt."
echo ""
echo "  Quick smoke test:"
echo "    echo 'uci' | ./target/release/duck_chess"
echo "=============================================================="
