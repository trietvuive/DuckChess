#!/usr/bin/env bash
set -euo pipefail

# Autotrain: download full-distribution Stockfish binpack -> train v2 NNUE -> install net.bin -> rebuild engine
#
# Architecture: (768x8 -> 512)x2 -> 8 SCReLU (ChessBucketsMirrored + factoriser, MaterialCount<8>, power=2.5)
#
# Usage:
#   ./scripts/train.sh --backend cuda                                         # train with CUDA + defaults
#   ./scripts/train.sh --backend rocm --superbatches 400 --buffer-mb 4096     # train with AMD ROCm
#   ./scripts/train.sh --backend metal                                        # train on Apple Silicon
#   ./scripts/train.sh --backend cuda --data data/ --val-data data/val.binpack
#   ./scripts/train.sh --backend cuda --resume checkpoints/duckchess_nnue-120
#   ./scripts/train.sh --plot checkpoints/duckchess_nnue-400/log.txt
#
# Environment variables (optional):
#   BACKEND - GPU backend: cuda, rocm, or metal (auto-detected if omitted)
#   CARGO   - path to cargo binary (default: cargo)
#   THREADS - dataloader threads when --threads is not passed (default: CPU count)

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

BACKEND="${BACKEND:-}"
CARGO="${CARGO:-cargo}"
THREADS="${THREADS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"
DATA_DIR="$REPO_DIR/data"
OUTPUT_DIR="checkpoints"
NET_DST="$REPO_DIR/src/engine/eval/nnue/net.bin"

# Full-distribution Stockfish test80-2024 binpack (includes balanced & quiet positions).
HF_BASE="https://huggingface.co/datasets/linrock/test80-2024/resolve/main"
DEFAULT_BINPACK="test80-2024-01-jan-2tb7p.min-v2.v6.binpack"

usage() {
    cat <<'EOF'
Usage: ./scripts/train.sh [--backend cuda|rocm|metal] [train_nnue options...]

Downloads a full-distribution Stockfish binpack (linrock/test80-2024) unless
--data is provided, trains the DuckChess v2 (768x8 -> 512)x2 -> 8 SCReLU NNUE
using bullet_lib on GPU, installs the latest checkpoint's quantised.bin into
src/engine/eval/nnue/net.bin, and rebuilds duck_chess.

Options:
  --backend <name>     GPU backend: cuda, rocm, or metal (auto-detected if omitted)
  --val-data <path>    Held-out validation .binpack file or directory
  --resume <dir>       Resume weights & optimiser state from a checkpoint directory
  --buffer-mb <n>      Shuffle buffer size in MiB (e.g. 4096-8192 on GPU servers)
  --plot <log.txt>     Plot loss curve from a training log (no GPU SDK required)
  -h, --help           Show this help (use `cargo run --bin train_nnue --features train -- --help`
                       for all train_nnue flags)

Examples:
  ./scripts/train.sh --backend cuda
  ./scripts/train.sh --backend cuda --data data/ --val-data val.binpack --buffer-mb 6144
  ./scripts/train.sh --backend cuda --resume checkpoints/duckchess_nnue-120
  ./scripts/train.sh --backend rocm --superbatches 400 --threads 8
  ./scripts/train.sh --backend metal --data /path/to/custom.binpack
  ./scripts/train.sh --plot checkpoints/duckchess_nnue-400/log.txt

Environment variables:
  BACKEND   GPU backend (cuda, rocm, metal)
  CARGO     Cargo binary path (default: cargo)
  THREADS   Default dataloader threads when --threads is not passed (default: CPU count)
  CUDA_PATH Required for --backend cuda (e.g. /usr/local/cuda)
  HIP_PATH  Required for --backend rocm (e.g. /opt/rocm)
EOF
}

detect_backend() {
    if [[ "$(uname -s)" == "Darwin" ]]; then
        echo "metal"
    elif [[ -n "${CUDA_PATH:-}" ]] || command -v nvidia-smi >/dev/null 2>&1; then
        echo "cuda"
    elif [[ -n "${HIP_PATH:-}" ]] || [[ -d /opt/rocm ]] || command -v rocminfo >/dev/null 2>&1; then
        echo "rocm"
    else
        echo ""
    fi
}

download_zst() {
    local binpack_name="$1"
    local url="$2"
    local dest="$DATA_DIR/$binpack_name"
    local zst_file="$dest.zst"
    local part="$zst_file.part"

    if [[ -f "$dest" ]]; then
        return
    fi

    if ! command -v zstd >/dev/null 2>&1; then
        echo "Error: 'zstd' is required to decompress $binpack_name.zst." >&2
        echo "Install zstd (e.g. 'sudo apt install zstd' or 'brew install zstd') and retry," >&2
        echo "or pass --data <path/to/uncompressed.binpack>." >&2
        exit 1
    fi

    echo "Downloading ${binpack_name}.zst ..."
    trap 'rm -f "$part" "$zst_file"' ERR INT TERM
    curl -fSL --progress-bar "$url" -o "$part"
    mv "$part" "$zst_file"
    echo "Decompressing ${binpack_name}.zst ..."
    zstd -d --rm "$zst_file" -o "$dest"
    trap - ERR INT TERM
    echo "Ready: $binpack_name ($(du -h "$dest" | cut -f1))"
}

ensure_data() {
    mkdir -p "$DATA_DIR"
    download_zst "$DEFAULT_BINPACK" "$HF_BASE/${DEFAULT_BINPACK}.zst"
}

HAS_DATA_ARG=0
HAS_THREADS_ARG=0
IS_PLOT=0
TRAIN_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            usage
            exit 0
            ;;
        --backend)
            if [[ $# -lt 2 ]]; then
                echo "Error: missing value for --backend (expected cuda, rocm, or metal)" >&2
                exit 1
            fi
            BACKEND="$2"
            shift 2
            ;;
        --backend=*)
            BACKEND="${1#*=}"
            shift
            ;;
        --plot)
            IS_PLOT=1
            TRAIN_ARGS+=("$1")
            shift
            ;;
        --plot=*)
            IS_PLOT=1
            TRAIN_ARGS+=("$1")
            shift
            ;;
        --data)
            HAS_DATA_ARG=1
            TRAIN_ARGS+=("$1")
            if [[ $# -ge 2 ]]; then
                TRAIN_ARGS+=("$2")
                shift 2
            else
                shift
            fi
            ;;
        --data=*)
            HAS_DATA_ARG=1
            TRAIN_ARGS+=("$1")
            shift
            ;;
        --threads)
            HAS_THREADS_ARG=1
            TRAIN_ARGS+=("$1")
            if [[ $# -ge 2 ]]; then
                TRAIN_ARGS+=("$2")
                shift 2
            else
                shift
            fi
            ;;
        --threads=*)
            HAS_THREADS_ARG=1
            TRAIN_ARGS+=("$1")
            shift
            ;;
        --output)
            TRAIN_ARGS+=("$1")
            if [[ $# -ge 2 ]]; then
                OUTPUT_DIR="$2"
                TRAIN_ARGS+=("$2")
                shift 2
            else
                shift
            fi
            ;;
        --output=*)
            OUTPUT_DIR="${1#*=}"
            TRAIN_ARGS+=("$1")
            shift
            ;;
        *)
            TRAIN_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ "$IS_PLOT" -eq 1 ]]; then
    exec "$CARGO" run --bin train_nnue --features train --release -- "${TRAIN_ARGS[@]}"
fi

if [[ -z "$BACKEND" ]]; then
    BACKEND="$(detect_backend)"
fi

case "$BACKEND" in
    cuda|rocm|metal)
        FEATURE="train-$BACKEND"
        ;;
    "")
        echo "Error: could not auto-detect a GPU backend (bullet_lib v1.0 requires a GPU)." >&2
        echo "Pass --backend cuda, --backend rocm, or --backend metal (or set BACKEND=...)." >&2
        exit 1
        ;;
    *)
        echo "Error: unsupported --backend '$BACKEND' (expected: cuda, rocm, or metal)." >&2
        exit 1
        ;;
esac

if [[ "$BACKEND" == "rocm" && -z "${HIP_PATH:-}" && -d /opt/rocm ]]; then
    export HIP_PATH=/opt/rocm
    export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ "$HAS_DATA_ARG" -eq 0 ]]; then
    ensure_data
fi

EXTRA_ARGS=()
if [[ "$HAS_THREADS_ARG" -eq 0 ]]; then
    EXTRA_ARGS+=(--threads "$THREADS")
fi

echo ""
echo "=============================================================="
echo "  NNUE v2 Training: (768x8 -> 512)x2 -> 8 SCReLU"
echo "  backend: $BACKEND (--features $FEATURE)"
if [[ "$HAS_THREADS_ARG" -eq 0 ]]; then
    echo "  threads: $THREADS"
fi
if [[ "$HAS_DATA_ARG" -eq 0 ]]; then
    echo "  data:    $DATA_DIR"
fi
echo "=============================================================="
echo ""

"$CARGO" run --bin train_nnue --features "$FEATURE" --release -- \
    "${EXTRA_ARGS[@]}" \
    "${TRAIN_ARGS[@]}"

LATEST_CKPT="$(ls -dt "$OUTPUT_DIR"/duckchess_nnue-*/ 2>/dev/null | head -n 1 || true)"
LATEST_CKPT="${LATEST_CKPT%/}"

if [[ -z "$LATEST_CKPT" ]]; then
    echo "Error: No checkpoint found in $OUTPUT_DIR/" >&2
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
