#!/usr/bin/env bash
# Ephemeral AWS GPU EC2 worker script for DuckChess NNUE training (bullet_lib CUDA).
# Invoked via AWS SSM on an instance launched from Launch Template `duckchess-train-worker`.

set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export HOME="${HOME:-/root}"

REPO_URL="${REPO_URL:-https://github.com/trietvuive/DuckChess.git}"
TRAIN_REF="${TRAIN_REF:-master}"
TRAIN_LABEL="${TRAIN_LABEL:-${TRAIN_REF}}"
SUPERBATCHES="${SUPERBATCHES:-400}"
DATASET_URL="${DATASET_URL:-https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst}"
S3_DATASET_KEY="${S3_DATASET_KEY:-datasets/test80-2024-01.binpack}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
S3_BUCKET="${S3_BUCKET:-}"
RUN_ID="${RUN_ID:-manual-$(date -u +%Y%m%dT%H%M%SZ)}"
AWS_REGION="${AWS_REGION:-us-east-1}"
WORK_DIR="${WORK_DIR:-/opt/duckchess-train}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo-url)       REPO_URL="$2"; shift 2 ;;
        --ref)            TRAIN_REF="$2"; shift 2 ;;
        --superbatches)   SUPERBATCHES="$2"; shift 2 ;;
        --dataset-url)    DATASET_URL="$2"; shift 2 ;;
        --s3-dataset-key) S3_DATASET_KEY="$2"; shift 2 ;;
        --extra-args)     EXTRA_ARGS="$2"; shift 2 ;;
        --s3-bucket)      S3_BUCKET="$2"; shift 2 ;;
        --run-id)         RUN_ID="$2"; shift 2 ;;
        --aws-region)     AWS_REGION="$2"; shift 2 ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$S3_BUCKET" ]]; then
    echo "Error: S3_BUCKET (--s3-bucket) is required." >&2
    exit 2
fi

S3_DATASET_KEY="${S3_DATASET_KEY#/}"
S3_MODEL_PREFIX="s3://${S3_BUCKET}/models/${RUN_ID}"
S3_CHECKPOINTS_PREFIX="s3://${S3_BUCKET}/checkpoints/${RUN_ID}"
OUTPUT_DIR="${WORK_DIR}/checkpoints"
DATA_DIR="${WORK_DIR}/data"
mkdir -p "$WORK_DIR" "$OUTPUT_DIR" "$DATA_DIR"
cd "$WORK_DIR"

UPLOADED=0
upload_artifacts() {
    if [[ "$UPLOADED" -eq 1 ]] || ! command -v aws >/dev/null 2>&1; then
        return 0
    fi
    echo "=== Uploading training outputs to ${S3_MODEL_PREFIX}/ and checkpoints to ${S3_CHECKPOINTS_PREFIX}/ ==="
    for f in net.bin train.log summary.md smoke_bench.txt; do
        if [[ -f "${WORK_DIR}/${f}" ]]; then
            aws s3 cp --region "$AWS_REGION" --only-show-errors \
                "${WORK_DIR}/${f}" "${S3_MODEL_PREFIX}/${f}" || true
        fi
    done
    if [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null || true)" ]]; then
        aws s3 sync --region "$AWS_REGION" --only-show-errors \
            "$OUTPUT_DIR" "${S3_CHECKPOINTS_PREFIX}/" || true
    fi
    UPLOADED=1
}
trap upload_artifacts EXIT

echo "=== DuckChess AWS GPU NNUE Training Worker ==="
echo "  Run ID:         ${RUN_ID}"
echo "  Ref:            ${TRAIN_LABEL} (${TRAIN_REF})"
echo "  Superbatches:   ${SUPERBATCHES}"
echo "  S3 Dataset Key: s3://${S3_BUCKET}/${S3_DATASET_KEY}"
echo "  S3 Models:      ${S3_MODEL_PREFIX}/"
echo "  S3 Checkpoints: ${S3_CHECKPOINTS_PREFIX}/ (60-day lifecycle TTL)"
echo "  Extra args:     ${EXTRA_ARGS:-<none>}"

echo "=== Verifying GPU and CUDA toolchain ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Error: nvidia-smi not found; GPU driver is not available." >&2
    exit 1
fi
nvidia-smi
GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1 || echo 'Unknown GPU')"
echo "Detected GPU: ${GPU_NAME}"

if [[ -z "${CUDA_PATH:-}" ]]; then
    if [[ -d /usr/local/cuda ]]; then
        export CUDA_PATH="/usr/local/cuda"
    else
        CUDA_CANDIDATE="$(ls -d /usr/local/cuda-* 2>/dev/null | sort -V | tail -n 1 || true)"
        if [[ -n "$CUDA_CANDIDATE" ]]; then
            export CUDA_PATH="$CUDA_CANDIDATE"
        elif command -v nvcc >/dev/null 2>&1; then
            export CUDA_PATH="$(dirname "$(dirname "$(command -v nvcc)")")"
        fi
    fi
fi

if [[ -n "${CUDA_PATH:-}" ]]; then
    export PATH="${CUDA_PATH}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "Error: nvcc not found (CUDA_PATH='${CUDA_PATH:-}'). Ensure the GPU AMI includes CUDA toolkit." >&2
    exit 1
fi
nvcc --version
echo "Using CUDA_PATH=${CUDA_PATH:-$(dirname "$(dirname "$(command -v nvcc)")")}"

echo "=== Installing OS prerequisites, AWS CLI, and Rust ==="
apt-get -o DPkg::Lock::Timeout=180 update -qq
apt-get -o DPkg::Lock::Timeout=180 install -y -qq --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    pkg-config \
    python3 \
    unzip \
    zstd

if ! command -v aws >/dev/null 2>&1; then
    echo "Installing AWS CLI v2..."
    curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
    unzip -q -o /tmp/awscliv2.zip -d /tmp
    /tmp/aws/install --update
    rm -rf /tmp/aws /tmp/awscliv2.zip
fi

if ! command -v cargo >/dev/null 2>&1; then
    echo "Installing Rust stable toolchain..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="${HOME}/.cargo/bin:${PATH}"
rustc --version
cargo --version

echo "=== Cloning repository ==="
REPO_DIR="${WORK_DIR}/repo"
rm -rf "$REPO_DIR"
git clone "$REPO_URL" "$REPO_DIR"
cd "$REPO_DIR"
git fetch --tags origin "$TRAIN_REF" >/dev/null 2>&1 || git fetch --all --tags >/dev/null 2>&1 || true
if git rev-parse --verify "${TRAIN_REF}^{commit}" >/dev/null 2>&1; then
    TRAIN_SHA="$(git rev-parse "${TRAIN_REF}^{commit}")"
elif git rev-parse --verify "origin/${TRAIN_REF}^{commit}" >/dev/null 2>&1; then
    TRAIN_SHA="$(git rev-parse "origin/${TRAIN_REF}^{commit}")"
else
    echo "Error: could not resolve git ref '${TRAIN_REF}'." >&2
    exit 1
fi
git checkout --force "$TRAIN_SHA"
echo "Checked out commit: ${TRAIN_SHA}"

echo "=== Preparing training dataset ==="
DATASET_BASENAME="$(basename "$S3_DATASET_KEY")"
if [[ "$DATASET_BASENAME" != *.binpack ]]; then
    DATASET_BASENAME="${DATASET_BASENAME}.binpack"
fi
DATASET_LOCAL="${DATA_DIR}/${DATASET_BASENAME}"

if aws s3 cp --region "$AWS_REGION" --only-show-errors "s3://${S3_BUCKET}/${S3_DATASET_KEY}" "$DATASET_LOCAL" 2>/dev/null; then
    echo "Loaded dataset from S3 cache: s3://${S3_BUCKET}/${S3_DATASET_KEY} ($(du -h "$DATASET_LOCAL" | cut -f1))"
    DATASET_SOURCE="S3 cache (s3://${S3_BUCKET}/${S3_DATASET_KEY})"
else
    if [[ -z "$DATASET_URL" ]]; then
        echo "Error: dataset not found at s3://${S3_BUCKET}/${S3_DATASET_KEY} and dataset_url is empty." >&2
        exit 1
    fi
    echo "Dataset not cached in S3; downloading ${DATASET_URL}..."
    if [[ "$DATASET_URL" == *.zst ]]; then
        TMP_ZST="${DATASET_LOCAL}.zst"
        curl -fSL "$DATASET_URL" -o "${TMP_ZST}.part"
        mv "${TMP_ZST}.part" "$TMP_ZST"
        echo "Decompressing $(basename "$TMP_ZST")..."
        zstd -d --rm "$TMP_ZST" -o "$DATASET_LOCAL"
    else
        curl -fSL "$DATASET_URL" -o "${DATASET_LOCAL}.part"
        mv "${DATASET_LOCAL}.part" "$DATASET_LOCAL"
    fi
    echo "Dataset ready: ${DATASET_LOCAL} ($(du -h "$DATASET_LOCAL" | cut -f1))"
    echo "Caching dataset to s3://${S3_BUCKET}/${S3_DATASET_KEY}..."
    aws s3 cp --region "$AWS_REGION" --only-show-errors "$DATASET_LOCAL" "s3://${S3_BUCKET}/${S3_DATASET_KEY}" || true
    DATASET_SOURCE="Downloaded & cached to s3://${S3_BUCKET}/${S3_DATASET_KEY}"
fi

EXTRA_ARR=()
HAS_THREADS=0
HAS_OUTPUT=0
if [[ -n "$EXTRA_ARGS" ]]; then
    read -r -a EXTRA_ARR <<< "$EXTRA_ARGS"
    i=0
    while (( i < ${#EXTRA_ARR[@]} )); do
        tok="${EXTRA_ARR[$i]}"
        case "$tok" in
            --threads|--threads=*)
                HAS_THREADS=1
                ;;
            --output)
                HAS_OUTPUT=1
                if (( i + 1 < ${#EXTRA_ARR[@]} )); then
                    CUSTOM_OUT="${EXTRA_ARR[$((i + 1))]}"
                    if [[ "$CUSTOM_OUT" == /* ]]; then
                        OUTPUT_DIR="$CUSTOM_OUT"
                    else
                        OUTPUT_DIR="${REPO_DIR}/${CUSTOM_OUT}"
                    fi
                    i=$((i + 1))
                fi
                ;;
            --output=*)
                HAS_OUTPUT=1
                CUSTOM_OUT="${tok#--output=}"
                if [[ "$CUSTOM_OUT" == /* ]]; then
                    OUTPUT_DIR="$CUSTOM_OUT"
                else
                    OUTPUT_DIR="${REPO_DIR}/${CUSTOM_OUT}"
                fi
                ;;
        esac
        i=$((i + 1))
    done
fi
mkdir -p "$OUTPUT_DIR"

NPROC="$(nproc 2>/dev/null || echo 4)"
TRAIN_CMD=(
    cargo run --release --features train-cuda --bin train_nnue --
    --data "$DATASET_LOCAL"
    --superbatches "$SUPERBATCHES"
)
if [[ "$HAS_THREADS" -eq 0 ]]; then
    TRAIN_CMD+=(--threads "$NPROC")
fi
if [[ "$HAS_OUTPUT" -eq 0 ]]; then
    TRAIN_CMD+=(--output "$OUTPUT_DIR")
fi
if [[ "${#EXTRA_ARR[@]}" -gt 0 ]]; then
    TRAIN_CMD+=("${EXTRA_ARR[@]}")
fi

echo "=== Starting NNUE training ==="
echo "Command: ${TRAIN_CMD[*]}"
START_TS="$(date +%s)"
"${TRAIN_CMD[@]}" 2>&1 | tee "${WORK_DIR}/train.log"
END_TS="$(date +%s)"
ELAPSED_SEC=$((END_TS - START_TS))

LATEST_CKPT="$(ls -dt "${OUTPUT_DIR}"/duckchess_nnue-*/ 2>/dev/null | head -n 1 || true)"
LATEST_CKPT="${LATEST_CKPT%/}"
if [[ -z "$LATEST_CKPT" || ! -f "${LATEST_CKPT}/quantised.bin" ]]; then
    echo "Error: training completed but no quantised.bin found under ${OUTPUT_DIR}/duckchess_nnue-*/" >&2
    exit 1
fi

cp "${LATEST_CKPT}/quantised.bin" "${WORK_DIR}/net.bin"
NET_SIZE_BYTES="$(stat -c%s "${WORK_DIR}/net.bin")"
NET_SHA256="$(sha256sum "${WORK_DIR}/net.bin" | awk '{print $1}')"
echo "Exported final network: ${WORK_DIR}/net.bin (${NET_SIZE_BYTES} bytes, sha256=${NET_SHA256})"

echo "=== Smoke-testing new net.bin with duck_chess bench 10 ==="
cp "${WORK_DIR}/net.bin" "${REPO_DIR}/src/engine/eval/nnue/net.bin"
cargo build --release --bin duck_chess
./target/release/duck_chess bench 10 | tee "${WORK_DIR}/smoke_bench.txt"
SMOKE_LINE="$(grep -E '[0-9]+ nodes [0-9]+ nps' "${WORK_DIR}/smoke_bench.txt" | tail -n 1 || echo 'N/A')"

echo "=== Generating training summary ==="
export WORK_DIR TRAIN_LABEL TRAIN_SHA SUPERBATCHES GPU_NAME DATASET_SOURCE S3_MODEL_PREFIX S3_CHECKPOINTS_PREFIX NET_SIZE_BYTES NET_SHA256 ELAPSED_SEC SMOKE_LINE EXTRA_ARGS LATEST_CKPT
python3 - <<'PY'
import os
from pathlib import Path

work_dir = Path(os.environ["WORK_DIR"])
log_lines = (work_dir / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()
loss_lines = [ln for ln in log_lines if "superbatch" in ln.lower() or "loss" in ln.lower()]
tail_block = loss_lines[-15:] if loss_lines else log_lines[-20:]

elapsed = int(os.environ["ELAPSED_SEC"])
mins, secs = divmod(elapsed, 60)
hours, mins = divmod(mins, 60)
duration_str = f"{hours}h {mins}m {secs}s" if hours else f"{mins}m {secs}s"

summary = [
    "## AWS GPU NNUE Training Complete",
    "",
    "| Field | Value |",
    "| --- | --- |",
    f"| Commit | `{os.environ['TRAIN_LABEL']}` (`{os.environ['TRAIN_SHA'][:12]}`) |",
    f"| GPU | `{os.environ['GPU_NAME']}` |",
    f"| Superbatches | `{os.environ['SUPERBATCHES']}` |",
    f"| Extra Args | `{os.environ['EXTRA_ARGS'] or 'none'}` |",
    f"| Dataset | `{os.environ['DATASET_SOURCE']}` |",
    f"| Training Duration | `{duration_str}` |",
    f"| Checkpoint | `{Path(os.environ['LATEST_CKPT']).name}` |",
    f"| `net.bin` Size | `{int(os.environ['NET_SIZE_BYTES']):,} bytes` |",
    f"| `net.bin` SHA-256 | `{os.environ['NET_SHA256']}` |",
    f"| Smoke `bench 10` | `{os.environ['SMOKE_LINE']}` |",
    f"| S3 Models | `{os.environ['S3_MODEL_PREFIX']}/` |",
    f"| S3 Checkpoints (60d TTL) | `{os.environ['S3_CHECKPOINTS_PREFIX']}/` |",
    "",
    "### Final Training Log Tail",
    "",
    "```text",
    *tail_block,
    "```",
    "",
]
(work_dir / "summary.md").write_text("\n".join(summary), encoding="utf-8")
print((work_dir / "summary.md").read_text(encoding="utf-8"))
PY

upload_artifacts
echo "DONE: net.bin/logs uploaded to ${S3_MODEL_PREFIX}/ and checkpoints to ${S3_CHECKPOINTS_PREFIX}/"
