#!/usr/bin/env bash
# Ephemeral AWS GPU EC2 worker script for DuckChess NNUE training (bullet_lib CUDA).
# Invoked via AWS SSM on an instance launched from Launch Template `duckchess-train-worker`
# (default g6.2xlarge NVIDIA L4 24 GiB / 8 vCPUs / 32 GiB RAM / 450 GB NVMe, with g5.2xlarge A10G fallback).

set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export HOME="${HOME:-/root}"

REPO_URL="${REPO_URL:-https://github.com/trietvuive/DuckChess.git}"
TRAIN_REF="${TRAIN_REF:-master}"
TRAIN_LABEL="${TRAIN_LABEL:-${TRAIN_REF}}"
SUPERBATCHES="${SUPERBATCHES:-400}"

# Multi-month S3 prefix (stores cheap .binpack.zst files, decompressed onto local NVMe).
S3_DATASET_PREFIX="${S3_DATASET_PREFIX:-datasets/test80-2024/}"
# Legacy single-file S3 key fallback (used only if explicitly set and S3_DATASET_PREFIX is empty).
S3_DATASET_KEY="${S3_DATASET_KEY:-}"
# Optional space/comma-separated override dataset URLs when S3 prefix is empty.
DATASET_URL="${DATASET_URL:-}"

# Dedicated held-out validation dataset (kept separate from training DATA_DIR).
VALIDATION_DATASET_KEY="${VALIDATION_DATASET_KEY-datasets/test80-2024-val.binpack}"
VALIDATION_DATASET_URL="${VALIDATION_DATASET_URL:-https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-05-may-2tb7p.min-v2.v6.binpack.zst}"

# Verified HuggingFace Stockfish test80-2024 multi-month training set (Jan-Apr 2024, ~35.7 GB .zst).
DEFAULT_DATASET_URLS=(
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst"
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst"
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-03-mar-2tb7p.min-v2.v6.binpack.zst"
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-04-apr-2tb7p.min-v2.v6.binpack.zst"
)

BUFFER_MB="${BUFFER_MB:-6144}"
RESUME_RUN_ID="${RESUME_RUN_ID:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
S3_BUCKET="${S3_BUCKET:-}"
RUN_ID="${RUN_ID:-manual-$(date -u +%Y%m%dT%H%M%SZ)}"
AWS_REGION="${AWS_REGION:-us-east-1}"
WORK_DIR_OVERRIDE="${WORK_DIR:-}"
INSTANCE_TYPE_USED="${INSTANCE_TYPE_USED:-unknown}"
MARKET_USED="${MARKET_USED:-unknown}"
CHECKPOINT_SYNC_INTERVAL_SEC="${CHECKPOINT_SYNC_INTERVAL_SEC:-600}"
SPOT_POLL_INTERVAL_SEC="${SPOT_POLL_INTERVAL_SEC:-5}"

EXPLICIT_PREFIX=0
EXPLICIT_KEY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo-url)               REPO_URL="$2"; shift 2 ;;
        --ref)                    TRAIN_REF="$2"; shift 2 ;;
        --superbatches)           SUPERBATCHES="$2"; shift 2 ;;
        --dataset-url)            DATASET_URL="$2"; shift 2 ;;
        --s3-dataset-prefix)      S3_DATASET_PREFIX="$2"; EXPLICIT_PREFIX=1; shift 2 ;;
        --s3-dataset-key)         S3_DATASET_KEY="$2"; EXPLICIT_KEY=1; shift 2 ;;
        --validation-dataset-key) VALIDATION_DATASET_KEY="$2"; shift 2 ;;
        --validation-dataset-url) VALIDATION_DATASET_URL="$2"; shift 2 ;;
        --buffer-mb)              BUFFER_MB="$2"; shift 2 ;;
        --resume-run-id)          RESUME_RUN_ID="$2"; shift 2 ;;
        --extra-args)             EXTRA_ARGS="$2"; shift 2 ;;
        --s3-bucket)              S3_BUCKET="$2"; shift 2 ;;
        --run-id)                 RUN_ID="$2"; shift 2 ;;
        --aws-region)             AWS_REGION="$2"; shift 2 ;;
        --work-dir)               WORK_DIR_OVERRIDE="$2"; shift 2 ;;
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

# Backward compatibility: if caller passed --s3-dataset-key without --s3-dataset-prefix, treat it as target.
if [[ "$EXPLICIT_KEY" -eq 1 && "$EXPLICIT_PREFIX" -eq 0 ]]; then
    S3_DATASET_PREFIX="$S3_DATASET_KEY"
elif [[ -z "$S3_DATASET_PREFIX" && -n "$S3_DATASET_KEY" ]]; then
    S3_DATASET_PREFIX="$S3_DATASET_KEY"
fi

S3_DATASET_PREFIX="${S3_DATASET_PREFIX#/}"
VALIDATION_DATASET_KEY="${VALIDATION_DATASET_KEY#/}"
S3_MODEL_PREFIX="s3://${S3_BUCKET}/models/${RUN_ID}"
S3_CHECKPOINTS_PREFIX="s3://${S3_BUCKET}/checkpoints/${RUN_ID}"

# ------------------------------------------------------------------------------
# 1. Auto-detect & mount free 450 GB Local NVMe Instance Store (fallback to EBS)
# ------------------------------------------------------------------------------
NVME_MOUNT=""
STORAGE_BACKEND="EBS (/opt/duckchess-train)"

detect_and_mount_nvme() {
    # Case A: AWS DLAMI pre-mounted NVMe instance store
    if [[ -d /opt/dlami/nvme ]] && mountpoint -q /opt/dlami/nvme 2>/dev/null; then
        NVME_MOUNT="/opt/dlami/nvme"
        STORAGE_BACKEND="NVMe (${NVME_MOUNT}, DLAMI pre-mounted)"
        return 0
    fi

    # Case B: Already mounted at /mnt/nvme
    if [[ -d /mnt/nvme ]] && mountpoint -q /mnt/nvme 2>/dev/null; then
        NVME_MOUNT="/mnt/nvme"
        STORAGE_BACKEND="NVMe (${NVME_MOUNT}, pre-mounted)"
        return 0
    fi

    # Case C: Unmounted EC2 NVMe instance store block device (e.g. /dev/nvme1n1 on g6.2xlarge / g5.2xlarge)
    local dev_path dev model existing_mounts fs_type
    local root_source=""
    root_source="$(findmnt -n -o SOURCE / 2>/dev/null || true)"

    shopt -s nullglob
    for dev_path in /sys/block/nvme*; do
        dev="$(basename "$dev_path")"
        [[ "$dev" =~ ^nvme[0-9]+n[0-9]+$ ]] || continue
        [[ -b "/dev/${dev}" ]] || continue

        # Never touch the root block device or Amazon EBS volumes.
        if [[ -n "$root_source" && "$root_source" == "/dev/${dev}"* ]]; then
            continue
        fi
        model=""
        if [[ -r "${dev_path}/device/model" ]]; then
            model="$(tr -d '\0\r\n' < "${dev_path}/device/model" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
        fi
        if [[ "$model" == *"Elastic Block Store"* ]]; then
            continue
        fi

        # Prefer devices explicitly identifying as EC2 NVMe Instance Storage; skip if already mounted anywhere.
        existing_mounts="$(lsblk -nr -o MOUNTPOINT "/dev/${dev}" 2>/dev/null | tr -d '[:space:]' || true)"
        if [[ -n "$existing_mounts" ]]; then
            continue
        fi

        if [[ -n "$model" && "$model" != *"Instance Storage"* ]]; then
            continue
        fi

        echo "Detected unmounted NVMe instance store: /dev/${dev} (model='${model:-unknown}')"
        fs_type="$(blkid -o value -s TYPE "/dev/${dev}" 2>/dev/null || true)"
        if [[ -z "$fs_type" ]]; then
            echo "Formatting /dev/${dev} as ext4 (reserved blocks = 0%)..."
            mkfs.ext4 -F -m 0 "/dev/${dev}" >/dev/null
        fi
        mkdir -p /mnt/nvme
        if mount -o noatime,nodiratime "/dev/${dev}" /mnt/nvme; then
            NVME_MOUNT="/mnt/nvme"
            STORAGE_BACKEND="NVMe (${NVME_MOUNT}, /dev/${dev})"
            shopt -u nullglob
            return 0
        fi
    done
    shopt -u nullglob
    return 1
}

if [[ -n "$WORK_DIR_OVERRIDE" ]]; then
    WORK_DIR="$WORK_DIR_OVERRIDE"
    STORAGE_BACKEND="Custom (${WORK_DIR})"
else
    if detect_and_mount_nvme; then
        WORK_DIR="${NVME_MOUNT}/duckchess-train"
    else
        WORK_DIR="/opt/duckchess-train"
        STORAGE_BACKEND="EBS (${WORK_DIR}, no local NVMe detected)"
    fi
fi

OUTPUT_DIR="${WORK_DIR}/checkpoints"
DATA_DIR="${WORK_DIR}/data"
VAL_DIR="${WORK_DIR}/val"
RESUME_DIR="${WORK_DIR}/resume-checkpoints"
export TMPDIR="${WORK_DIR}/tmp"
mkdir -p "$WORK_DIR" "$OUTPUT_DIR" "$DATA_DIR" "$VAL_DIR" "$RESUME_DIR" "$TMPDIR"
cd "$WORK_DIR"

# ------------------------------------------------------------------------------
# 2. RAM-aware shuffle buffer sizing & CPU thread count
# ------------------------------------------------------------------------------
NPROC="$(nproc 2>/dev/null || echo 4)"
MEM_TOTAL_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 0)"
HOST_RAM_MB=$(( MEM_TOTAL_KB / 1024 ))
if (( HOST_RAM_MB > 0 )); then
    MAX_SAFE_BUFFER_MB=$(( HOST_RAM_MB / 4 ))
    if (( MAX_SAFE_BUFFER_MB < 512 )); then
        MAX_SAFE_BUFFER_MB=512
    fi
else
    MAX_SAFE_BUFFER_MB=6144
fi

if [[ -z "$BUFFER_MB" || "$BUFFER_MB" == "auto" ]]; then
    EFFECTIVE_BUFFER_MB=$(( MAX_SAFE_BUFFER_MB < 6144 ? MAX_SAFE_BUFFER_MB : 6144 ))
elif [[ "$BUFFER_MB" =~ ^[1-9][0-9]*$ ]]; then
    if (( BUFFER_MB > MAX_SAFE_BUFFER_MB )); then
        echo "Note: Requested buffer_mb=${BUFFER_MB} MiB exceeds 25% of host RAM (${HOST_RAM_MB} MiB); capping to ${MAX_SAFE_BUFFER_MB} MiB."
        EFFECTIVE_BUFFER_MB="$MAX_SAFE_BUFFER_MB"
    else
        EFFECTIVE_BUFFER_MB="$BUFFER_MB"
    fi
else
    echo "Warning: invalid BUFFER_MB='${BUFFER_MB}'; using ${MAX_SAFE_BUFFER_MB} MiB." >&2
    EFFECTIVE_BUFFER_MB="$MAX_SAFE_BUFFER_MB"
fi

# ------------------------------------------------------------------------------
# 3. Background Checkpoint Sync (10 min) + IMDSv2 Spot Interruption Protection
# ------------------------------------------------------------------------------
SYNC_DAEMON_PID=""
UPLOADED=0

sync_checkpoints_once() {
    if ! command -v aws >/dev/null 2>&1; then
        return 0
    fi
    if [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null || true)" ]]; then
        aws s3 sync --region "$AWS_REGION" --only-show-errors \
            "$OUTPUT_DIR" "${S3_CHECKPOINTS_PREFIX}/" || true
    fi
    if [[ -f "${WORK_DIR}/train.log" ]]; then
        aws s3 cp --region "$AWS_REGION" --only-show-errors \
            "${WORK_DIR}/train.log" "${S3_MODEL_PREFIX}/train.log" || true
    fi
}

start_sync_daemon() {
    (
        set +e
        SLEEP_PID=""
        trap '[[ -n "${SLEEP_PID}" ]] && kill "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT

        local last_sync_ts now token_ts imds_token spot_file spot_code spot_notified
        last_sync_ts="$(date +%s)"
        token_ts=0
        imds_token=""
        spot_file="${TMPDIR}/spot_instance_action.json"
        spot_notified=0

        fetch_imds_token() {
            imds_token="$(curl -fsS --connect-timeout 1 --max-time 2 -X PUT \
                "http://169.254.169.254/latest/api/token" \
                -H "X-aws-ec2-metadata-token-ttl-seconds: 21600" 2>/dev/null || true)"
            if [[ -n "$imds_token" ]]; then
                token_ts="$(date +%s)"
            fi
        }

        fetch_imds_token

        while true; do
            sleep "$SPOT_POLL_INTERVAL_SEC" &
            SLEEP_PID=$!
            wait "$SLEEP_PID" 2>/dev/null || true
            SLEEP_PID=""

            now="$(date +%s)"

            # Refresh IMDSv2 token every hour (or retry if initially unavailable)
            if [[ -z "$imds_token" ]] || (( now - token_ts >= 3600 )); then
                fetch_imds_token
            fi

            # Poll EC2 IMDSv2 Spot interruption notice (2-minute reclamation warning)
            if [[ -n "$imds_token" ]]; then
                spot_code="$(curl -sS --connect-timeout 1 --max-time 2 \
                    -o "$spot_file" -w '%{http_code}' \
                    -H "X-aws-ec2-metadata-token: ${imds_token}" \
                    "http://169.254.169.254/latest/meta-data/spot/instance-action" 2>/dev/null || echo "000")"
                if [[ "$spot_code" == "401" ]]; then
                    fetch_imds_token
                elif [[ "$spot_code" == "200" ]]; then
                    if [[ "$spot_notified" -eq 0 ]]; then
                        spot_notified=1
                        echo "[$(date -u +%H:%M:%SZ)] [SPOT-INTERRUPTION] AWS Spot 2-minute interruption notice detected: $(cat "$spot_file" 2>/dev/null || true)" >&2
                        echo "[$(date -u +%H:%M:%SZ)] [SPOT-INTERRUPTION] Triggering immediate emergency checkpoint & log sync to S3..." >&2
                        cp "$spot_file" "${WORK_DIR}/spot_interrupted.json" 2>/dev/null || true
                        aws s3 cp --region "$AWS_REGION" --only-show-errors \
                            "${WORK_DIR}/spot_interrupted.json" "${S3_MODEL_PREFIX}/spot_interrupted.json" 2>/dev/null || true
                    fi
                    sync_checkpoints_once
                    last_sync_ts="$(date +%s)"
                    # Continue rapid syncs until instance terminates in case a checkpoint finishes writing
                    sleep 20 &
                    SLEEP_PID=$!
                    wait "$SLEEP_PID" 2>/dev/null || true
                    SLEEP_PID=""
                    continue
                fi
            fi

            # Periodic background checkpoint sync (default every 10 minutes)
            if (( now - last_sync_ts >= CHECKPOINT_SYNC_INTERVAL_SEC )); then
                echo "[$(date -u +%H:%M:%SZ)] [checkpoint-sync] Syncing checkpoints & log to S3..."
                sync_checkpoints_once
                last_sync_ts="$(date +%s)"
            fi
        done
    ) &
    SYNC_DAEMON_PID=$!
    echo "Started background checkpoint sync & IMDSv2 Spot monitor (pid=${SYNC_DAEMON_PID}, sync=${CHECKPOINT_SYNC_INTERVAL_SEC}s, spot_poll=${SPOT_POLL_INTERVAL_SEC}s)."
}

stop_sync_daemon() {
    if [[ -n "${SYNC_DAEMON_PID:-}" ]]; then
        kill "$SYNC_DAEMON_PID" 2>/dev/null || true
        wait "$SYNC_DAEMON_PID" 2>/dev/null || true
        SYNC_DAEMON_PID=""
    fi
}

upload_artifacts() {
    stop_sync_daemon
    if [[ "$UPLOADED" -eq 1 ]] || ! command -v aws >/dev/null 2>&1; then
        return 0
    fi
    echo "=== Uploading training outputs to ${S3_MODEL_PREFIX}/ and checkpoints to ${S3_CHECKPOINTS_PREFIX}/ ==="
    for f in net.bin train.log summary.md smoke_bench.txt spot_interrupted.json; do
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
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== DuckChess AWS GPU NNUE Training Worker ==="
echo "  Run ID:             ${RUN_ID}"
echo "  Instance:           ${INSTANCE_TYPE_USED} (${MARKET_USED})"
echo "  Storage:            ${STORAGE_BACKEND}"
echo "  Work Dir:           ${WORK_DIR}"
echo "  CPU / RAM / Buffer: ${NPROC} vCPUs / ${HOST_RAM_MB} MiB RAM / --buffer-mb ${EFFECTIVE_BUFFER_MB}"
echo "  Ref:                ${TRAIN_LABEL} (${TRAIN_REF})"
echo "  Superbatches:       ${SUPERBATCHES}"
echo "  S3 Dataset Prefix:  s3://${S3_BUCKET}/${S3_DATASET_PREFIX}"
echo "  Validation Key:     ${VALIDATION_DATASET_KEY:+s3://${S3_BUCKET}/${VALIDATION_DATASET_KEY}}${VALIDATION_DATASET_KEY:-<disabled>}"
echo "  Resume Run ID:      ${RESUME_RUN_ID:-<fresh>}"
echo "  S3 Models:          ${S3_MODEL_PREFIX}/"
echo "  S3 Checkpoints:     ${S3_CHECKPOINTS_PREFIX}/ (60-day lifecycle TTL)"
echo "  Extra args:         ${EXTRA_ARGS:-<none>}"
df -h "$WORK_DIR" || true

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

# ------------------------------------------------------------------------------
# 4. Multi-Month S3 Dataset Sync + Parallel .zst Decompression onto Local NVMe
# ------------------------------------------------------------------------------
decompress_zst_dir() {
    local target_dir="$1"
    local zst_files=()
    shopt -s nullglob
    zst_files=("${target_dir}"/*.zst)
    shopt -u nullglob

    if [[ "${#zst_files[@]}" -eq 0 ]]; then
        return 0
    fi

    echo "Decompressing ${#zst_files[@]} .zst file(s) in parallel onto local storage..."
    local pids=()
    local running=0
    local zst_file out_file pid failed=0

    for zst_file in "${zst_files[@]}"; do
        out_file="${zst_file%.zst}"
        (
            echo "  [zstd] $(basename "$zst_file") -> $(basename "$out_file")"
            zstd -d -f --rm "$zst_file" -o "$out_file"
        ) &
        pids+=("$!")
        running=$((running + 1))
        if (( running >= NPROC )); then
            wait "${pids[0]}" || failed=1
            pids=("${pids[@]:1}")
            running=$((running - 1))
        fi
    done

    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done

    if [[ "$failed" -ne 0 ]]; then
        echo "Error: parallel zstd decompression failed." >&2
        exit 1
    fi
}

download_urls_parallel() {
    local dest_dir="$1"
    shift
    local urls=("$@")
    local max_jobs=4
    local pids=()
    local running=0
    local url fname dst pid failed=0

    echo "Downloading ${#urls[@]} dataset file(s) in parallel (max ${max_jobs} concurrent)..."
    for url in "${urls[@]}"; do
        fname="$(basename "${url%%\?*}")"
        dst="${dest_dir}/${fname}"
        (
            echo "  [curl] ${url}"
            curl -fSL --retry 3 --retry-delay 5 "$url" -o "${dst}.part"
            mv "${dst}.part" "$dst"
            echo "  [done] ${fname} ($(du -h "$dst" | cut -f1))"
        ) &
        pids+=("$!")
        running=$((running + 1))
        if (( running >= max_jobs )); then
            wait "${pids[0]}" || failed=1
            pids=("${pids[@]:1}")
            running=$((running - 1))
        fi
    done

    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done

    if [[ "$failed" -ne 0 ]]; then
        echo "Error: failed downloading one or more dataset files." >&2
        exit 1
    fi
}

echo "=== Preparing training dataset ==="
DATASET_SOURCE=""
if [[ "$S3_DATASET_PREFIX" == *.binpack || "$S3_DATASET_PREFIX" == *.binpack.zst ]]; then
    # Single-object S3 key mode (backward compatible)
    SINGLE_BASENAME="$(basename "$S3_DATASET_PREFIX")"
    SINGLE_LOCAL="${DATA_DIR}/${SINGLE_BASENAME}"
    if aws s3 cp --region "$AWS_REGION" --only-show-errors "s3://${S3_BUCKET}/${S3_DATASET_PREFIX}" "$SINGLE_LOCAL" 2>/dev/null; then
        echo "Loaded dataset object from S3: s3://${S3_BUCKET}/${S3_DATASET_PREFIX} ($(du -h "$SINGLE_LOCAL" | cut -f1))"
        DATASET_SOURCE="S3 cache (s3://${S3_BUCKET}/${S3_DATASET_PREFIX})"
    else
        if [[ -z "$DATASET_URL" ]]; then
            SINGLE_URL="${DEFAULT_DATASET_URLS[0]}"
        else
            SINGLE_URL="$DATASET_URL"
        fi
        download_urls_parallel "$DATA_DIR" "$SINGLE_URL"
        DL_NAME="$(basename "${SINGLE_URL%%\?*}")"
        echo "Caching compressed dataset to s3://${S3_BUCKET}/${S3_DATASET_PREFIX}..."
        aws s3 cp --region "$AWS_REGION" --only-show-errors "${DATA_DIR}/${DL_NAME}" "s3://${S3_BUCKET}/${S3_DATASET_PREFIX}" || true
        DATASET_SOURCE="Downloaded & cached to s3://${S3_BUCKET}/${S3_DATASET_PREFIX}"
    fi
    decompress_zst_dir "$DATA_DIR"
else
    # Directory prefix mode (multi-month .binpack / .binpack.zst)
    S3_DATASET_PREFIX="${S3_DATASET_PREFIX%/}/"
    echo "Syncing s3://${S3_BUCKET}/${S3_DATASET_PREFIX} -> ${DATA_DIR}..."
    aws s3 sync --region "$AWS_REGION" --only-show-errors \
        --exclude "*" --include "*.binpack" --include "*.binpack.zst" \
        "s3://${S3_BUCKET}/${S3_DATASET_PREFIX}" "$DATA_DIR" || true

    shopt -s nullglob
    SYNCED_FILES=("${DATA_DIR}"/*.binpack "${DATA_DIR}"/*.binpack.zst)
    shopt -u nullglob

    if [[ "${#SYNCED_FILES[@]}" -gt 0 ]]; then
        echo "Synced ${#SYNCED_FILES[@]} dataset file(s) from S3 cache (s3://${S3_BUCKET}/${S3_DATASET_PREFIX})."
        DATASET_SOURCE="S3 prefix cache (s3://${S3_BUCKET}/${S3_DATASET_PREFIX}, ${#SYNCED_FILES[@]} files)"
    else
        URLS_TO_DOWNLOAD=()
        if [[ -n "$DATASET_URL" ]]; then
            # Support whitespace- or comma-separated override URLs
            CLEAN_URLS="${DATASET_URL//,/ }"
            read -r -a URLS_TO_DOWNLOAD <<< "$CLEAN_URLS"
        else
            URLS_TO_DOWNLOAD=("${DEFAULT_DATASET_URLS[@]}")
        fi

        echo "S3 prefix s3://${S3_BUCKET}/${S3_DATASET_PREFIX} is empty; downloading ${#URLS_TO_DOWNLOAD[@]} month(s) from HuggingFace..."
        download_urls_parallel "$DATA_DIR" "${URLS_TO_DOWNLOAD[@]}"

        echo "Uploading compressed dataset files to s3://${S3_BUCKET}/${S3_DATASET_PREFIX} for permanent caching..."
        aws s3 sync --region "$AWS_REGION" --only-show-errors \
            --exclude "*" --include "*.binpack" --include "*.binpack.zst" \
            "$DATA_DIR" "s3://${S3_BUCKET}/${S3_DATASET_PREFIX}" || true
        DATASET_SOURCE="Downloaded ${#URLS_TO_DOWNLOAD[@]} files & cached to s3://${S3_BUCKET}/${S3_DATASET_PREFIX}"
    fi

    decompress_zst_dir "$DATA_DIR"
fi

shopt -s nullglob
TRAIN_BINPACKS=("${DATA_DIR}"/*.binpack)
shopt -u nullglob
if [[ "${#TRAIN_BINPACKS[@]}" -eq 0 ]]; then
    echo "Error: no .binpack files available in ${DATA_DIR} after sync/decompression." >&2
    exit 1
fi
TRAIN_DATA_TOTAL_SIZE="$(du -sh "$DATA_DIR" | cut -f1)"
echo "Training dataset ready (${#TRAIN_BINPACKS[@]} .binpack files, total ${TRAIN_DATA_TOTAL_SIZE}):"
ls -lh "${DATA_DIR}"/*.binpack

# ------------------------------------------------------------------------------
# 5. Held-out Validation Dataset (separate directory; compressed .zst in S3)
# ------------------------------------------------------------------------------
VAL_LOCAL=""
VAL_SOURCE="disabled"

if [[ -n "$VALIDATION_DATASET_KEY" ]]; then
    echo "=== Preparing held-out validation dataset ==="
    VAL_S3_EXACT="s3://${S3_BUCKET}/${VALIDATION_DATASET_KEY}"
    VAL_S3_ZST="s3://${S3_BUCKET}/${VALIDATION_DATASET_KEY}.zst"

    if aws s3api head-object --region "$AWS_REGION" --bucket "$S3_BUCKET" --key "$VALIDATION_DATASET_KEY" >/dev/null 2>&1; then
        VAL_DL_NAME="$(basename "$VALIDATION_DATASET_KEY")"
        aws s3 cp --region "$AWS_REGION" --only-show-errors "$VAL_S3_EXACT" "${VAL_DIR}/${VAL_DL_NAME}"
        if [[ "$VAL_DL_NAME" == *.zst ]]; then
            decompress_zst_dir "$VAL_DIR"
        fi
        VAL_SOURCE="S3 cache (${VAL_S3_EXACT})"
    elif [[ "$VALIDATION_DATASET_KEY" != *.zst ]] && aws s3api head-object --region "$AWS_REGION" --bucket "$S3_BUCKET" --key "${VALIDATION_DATASET_KEY}.zst" >/dev/null 2>&1; then
        VAL_DL_NAME="$(basename "${VALIDATION_DATASET_KEY}.zst")"
        aws s3 cp --region "$AWS_REGION" --only-show-errors "$VAL_S3_ZST" "${VAL_DIR}/${VAL_DL_NAME}"
        decompress_zst_dir "$VAL_DIR"
        VAL_SOURCE="S3 cache (${VAL_S3_ZST})"
    elif [[ -n "$VALIDATION_DATASET_URL" ]]; then
        echo "Validation dataset not cached in S3; downloading ${VALIDATION_DATASET_URL}..."
        download_urls_parallel "$VAL_DIR" "$VALIDATION_DATASET_URL"
        VAL_DL_NAME="$(basename "${VALIDATION_DATASET_URL%%\?*}")"
        if [[ "$VALIDATION_DATASET_KEY" == *.zst || "$VAL_DL_NAME" != *.zst ]]; then
            VAL_CACHE_KEY="$VALIDATION_DATASET_KEY"
        else
            VAL_CACHE_KEY="${VALIDATION_DATASET_KEY}.zst"
        fi
        echo "Caching validation dataset to s3://${S3_BUCKET}/${VAL_CACHE_KEY}..."
        aws s3 cp --region "$AWS_REGION" --only-show-errors "${VAL_DIR}/${VAL_DL_NAME}" "s3://${S3_BUCKET}/${VAL_CACHE_KEY}" || true
        decompress_zst_dir "$VAL_DIR"
        VAL_SOURCE="Downloaded & cached to s3://${S3_BUCKET}/${VAL_CACHE_KEY}"
    else
        echo "Warning: validation dataset not found in S3 (${VAL_S3_EXACT}) and VALIDATION_DATASET_URL is empty; continuing without validation set." >&2
    fi

    shopt -s nullglob
    VAL_BINPACKS=("${VAL_DIR}"/*.binpack)
    shopt -u nullglob
    if [[ "${#VAL_BINPACKS[@]}" -gt 0 ]]; then
        VAL_LOCAL="${VAL_BINPACKS[0]}"
        echo "Validation dataset ready: ${VAL_LOCAL} ($(du -h "$VAL_LOCAL" | cut -f1))"
    elif [[ -n "${VAL_DL_NAME:-}" && -f "${VAL_DIR}/${VAL_DL_NAME%.zst}" ]]; then
        VAL_LOCAL="${VAL_DIR}/${VAL_DL_NAME%.zst}"
        echo "Validation dataset ready: ${VAL_LOCAL} ($(du -h "$VAL_LOCAL" | cut -f1))"
    fi
fi

# ------------------------------------------------------------------------------
# 6. Optional Checkpoint Resume from Previous Run (RESUME_RUN_ID)
# ------------------------------------------------------------------------------
RESUME_CKPT_DIR=""
RESUME_LABEL="fresh"

if [[ -n "$RESUME_RUN_ID" ]]; then
    echo "=== Restoring latest checkpoint from s3://${S3_BUCKET}/checkpoints/${RESUME_RUN_ID}/ ==="
    aws s3 sync --region "$AWS_REGION" --only-show-errors \
        "s3://${S3_BUCKET}/checkpoints/${RESUME_RUN_ID}/" "$RESUME_DIR"

    RESUME_CANDIDATE="$(find "$RESUME_DIR" -mindepth 1 -maxdepth 1 -type d -name 'duckchess_nnue-*' 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -z "$RESUME_CANDIDATE" ]]; then
        RESUME_CANDIDATE="$(find "$RESUME_DIR" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -V | tail -n 1 || true)"
    fi

    if [[ -z "$RESUME_CANDIDATE" || -z "$(ls -A "$RESUME_CANDIDATE" 2>/dev/null || true)" ]]; then
        echo "Error: RESUME_RUN_ID='${RESUME_RUN_ID}' specified, but no non-empty checkpoint directory was found under s3://${S3_BUCKET}/checkpoints/${RESUME_RUN_ID}/." >&2
        exit 1
    fi

    RESUME_CKPT_DIR="$RESUME_CANDIDATE"
    RESUME_LABEL="${RESUME_RUN_ID}/$(basename "$RESUME_CKPT_DIR")"
    echo "Will resume from checkpoint: ${RESUME_CKPT_DIR} (${RESUME_LABEL})"
    ls -lh "$RESUME_CKPT_DIR" || true
fi

# ------------------------------------------------------------------------------
# 7. Parse EXTRA_ARGS, build train_nnue, and probe --help for flag compatibility
# ------------------------------------------------------------------------------
EXTRA_ARR=()
HAS_THREADS=0
HAS_OUTPUT=0
HAS_BUFFER_MB=0
HAS_VAL_DATA=0
HAS_RESUME=0

if [[ -n "$EXTRA_ARGS" ]]; then
    read -r -a EXTRA_ARR <<< "$EXTRA_ARGS"
    i=0
    while (( i < ${#EXTRA_ARR[@]} )); do
        tok="${EXTRA_ARR[$i]}"
        case "$tok" in
            --threads|--threads=*)
                HAS_THREADS=1
                ;;
            --buffer-mb|--buffer-mb=*)
                HAS_BUFFER_MB=1
                ;;
            --val-data|--val-data=*)
                HAS_VAL_DATA=1
                ;;
            --resume|--resume=*)
                HAS_RESUME=1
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

echo "=== Building train_nnue (CUDA release) ==="
cargo build --release --features train-cuda --bin train_nnue
TRAIN_BIN="${REPO_DIR}/target/release/train_nnue"
TRAIN_HELP="$("$TRAIN_BIN" --help 2>&1 || true)"

TRAIN_CMD=(
    "$TRAIN_BIN"
    --data "$DATA_DIR"
    --superbatches "$SUPERBATCHES"
)
if [[ "$HAS_THREADS" -eq 0 ]]; then
    TRAIN_CMD+=(--threads "$NPROC")
fi
if [[ "$HAS_OUTPUT" -eq 0 ]]; then
    TRAIN_CMD+=(--output "$OUTPUT_DIR")
fi
if [[ "$HAS_BUFFER_MB" -eq 0 ]]; then
    if grep -q -- '--buffer-mb' <<< "$TRAIN_HELP"; then
        TRAIN_CMD+=(--buffer-mb "$EFFECTIVE_BUFFER_MB")
    fi
fi
if [[ "$HAS_VAL_DATA" -eq 0 && -n "$VAL_LOCAL" ]]; then
    if grep -q -- '--val-data' <<< "$TRAIN_HELP"; then
        TRAIN_CMD+=(--val-data "$VAL_LOCAL")
    else
        echo "Warning: train_nnue --help does not advertise --val-data; skipping validation set (${VAL_LOCAL})." >&2
        VAL_SOURCE="${VAL_SOURCE} (skipped: unsupported by binary)"
    fi
fi
if [[ "$HAS_RESUME" -eq 0 && -n "$RESUME_CKPT_DIR" ]]; then
    if grep -q -- '--resume' <<< "$TRAIN_HELP"; then
        TRAIN_CMD+=(--resume "$RESUME_CKPT_DIR")
    else
        echo "Warning: train_nnue --help does not advertise --resume; starting fresh instead of ${RESUME_LABEL}." >&2
        RESUME_LABEL="${RESUME_LABEL} (skipped: unsupported by binary)"
    fi
fi
if [[ "${#EXTRA_ARR[@]}" -gt 0 ]]; then
    TRAIN_CMD+=("${EXTRA_ARR[@]}")
fi

# ------------------------------------------------------------------------------
# 8. Launch background Spot-protection & checkpoint sync daemon, then train
# ------------------------------------------------------------------------------
start_sync_daemon

echo "=== Starting NNUE training ==="
echo "Command: ${TRAIN_CMD[*]}"
START_TS="$(date +%s)"
"${TRAIN_CMD[@]}" 2>&1 | tee "${WORK_DIR}/train.log"
END_TS="$(date +%s)"
ELAPSED_SEC=$((END_TS - START_TS))

stop_sync_daemon

# Pick highest superbatch checkpoint containing quantised.bin (numeric version sort, not mtime)
LATEST_CKPT=""
while IFS= read -r cand; do
    if [[ -f "${cand}/quantised.bin" ]]; then
        LATEST_CKPT="$cand"
    fi
done < <(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -type d -name 'duckchess_nnue-*' 2>/dev/null | sort -V)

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
TRAIN_FILE_COUNT="${#TRAIN_BINPACKS[@]}"
export WORK_DIR TRAIN_LABEL TRAIN_SHA SUPERBATCHES GPU_NAME INSTANCE_TYPE_USED MARKET_USED \
    STORAGE_BACKEND NPROC EFFECTIVE_BUFFER_MB DATASET_SOURCE TRAIN_FILE_COUNT TRAIN_DATA_TOTAL_SIZE \
    VAL_SOURCE RESUME_LABEL S3_MODEL_PREFIX S3_CHECKPOINTS_PREFIX NET_SIZE_BYTES NET_SHA256 \
    ELAPSED_SEC SMOKE_LINE EXTRA_ARGS LATEST_CKPT

python3 - <<'PY'
import os
from pathlib import Path

work_dir = Path(os.environ["WORK_DIR"])
log_lines = (work_dir / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()
loss_lines = [ln for ln in log_lines if "superbatch" in ln.lower() or "loss" in ln.lower() or "val" in ln.lower()]
tail_block = loss_lines[-20:] if loss_lines else log_lines[-20:]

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
    f"| Instance | `{os.environ['INSTANCE_TYPE_USED']}` (`{os.environ['MARKET_USED']}`) |",
    f"| GPU | `{os.environ['GPU_NAME']}` |",
    f"| Storage | `{os.environ['STORAGE_BACKEND']}` |",
    f"| Threads / Buffer | `{os.environ['NPROC']} threads` / `{os.environ['EFFECTIVE_BUFFER_MB']} MiB` |",
    f"| Superbatches | `{os.environ['SUPERBATCHES']}` |",
    f"| Resumed From | `{os.environ['RESUME_LABEL']}` |",
    f"| Extra Args | `{os.environ['EXTRA_ARGS'] or 'none'}` |",
    f"| Training Dataset | `{os.environ['DATASET_SOURCE']}` ({os.environ['TRAIN_FILE_COUNT']} files, {os.environ['TRAIN_DATA_TOTAL_SIZE']}) |",
    f"| Validation Dataset | `{os.environ['VAL_SOURCE']}` |",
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
