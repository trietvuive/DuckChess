#!/usr/bin/env bash
# Ephemeral AWS EC2 worker script for DuckChess 64-vCPU SPRT testing.
# Invoked via AWS SSM on an instance launched from Launch Template `duckchess-sprt-worker`.

set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export HOME="${HOME:-/root}"

REPO_URL="${REPO_URL:-https://github.com/trietvuive/DuckChess.git}"
BASE_REF="${BASE_REF:-master}"
HEAD_REF="${HEAD_REF:-}"
TC="${TC:-10+0.1}"
ELO0="${ELO0:-0}"
ELO1="${ELO1:-10}"
ROUNDS="${ROUNDS:-5000}"
THREADS="${THREADS:-1}"
HASH="${HASH:-16}"
CONCURRENCY="${CONCURRENCY:-60}"
MOVE_OVERHEAD="${MOVE_OVERHEAD:-10}"
S3_BUCKET="${S3_BUCKET:-}"
RUN_ID="${RUN_ID:-manual-$(date -u +%Y%m%dT%H%M%SZ)}"
AWS_REGION="${AWS_REGION:-us-east-1}"
FASTCHESS_VERSION="${FASTCHESS_VERSION:-v1.8.0-alpha}"
WORK_DIR="${WORK_DIR:-/opt/duckchess-sprt}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo-url)          REPO_URL="$2"; shift 2 ;;
        --base-ref)          BASE_REF="$2"; shift 2 ;;
        --head-ref)          HEAD_REF="$2"; shift 2 ;;
        --tc)                TC="$2"; shift 2 ;;
        --elo0)              ELO0="$2"; shift 2 ;;
        --elo1)              ELO1="$2"; shift 2 ;;
        --rounds)            ROUNDS="$2"; shift 2 ;;
        --threads)           THREADS="$2"; shift 2 ;;
        --hash)              HASH="$2"; shift 2 ;;
        --concurrency)       CONCURRENCY="$2"; shift 2 ;;
        --move-overhead)     MOVE_OVERHEAD="$2"; shift 2 ;;
        --s3-bucket)         S3_BUCKET="$2"; shift 2 ;;
        --run-id)            RUN_ID="$2"; shift 2 ;;
        --aws-region)        AWS_REGION="$2"; shift 2 ;;
        --fastchess-version) FASTCHESS_VERSION="$2"; shift 2 ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$HEAD_REF" ]]; then
    echo "Error: HEAD_REF (--head-ref) is required." >&2
    exit 2
fi
if [[ -z "$S3_BUCKET" ]]; then
    echo "Error: S3_BUCKET (--s3-bucket) is required." >&2
    exit 2
fi

S3_PREFIX="s3://${S3_BUCKET}/sprt-logs/${RUN_ID}"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

UPLOADED=0
upload_artifacts() {
    if [[ "$UPLOADED" -eq 1 ]] || ! command -v aws >/dev/null 2>&1; then
        return 0
    fi
    for f in fastchess.log bench_base.txt bench_head.txt summary.md result.json; do
        if [[ -f "${WORK_DIR}/${f}" ]]; then
            aws s3 cp --region "$AWS_REGION" --only-show-errors \
                "${WORK_DIR}/${f}" "${S3_PREFIX}/${f}" || true
        fi
    done
    UPLOADED=1
}
trap upload_artifacts EXIT

echo "=== DuckChess AWS SPRT Worker ==="
echo "  Run ID:      ${RUN_ID}"
echo "  Base / Head: ${BASE_REF} -> ${HEAD_REF}"
echo "  TC / SPRT:   tc=${TC} elo0=${ELO0} elo1=${ELO1} rounds=${ROUNDS}"
echo "  Engine opts: concurrency=${CONCURRENCY} threads=${THREADS} hash=${HASH}MB overhead=${MOVE_OVERHEAD}ms"
echo "  S3 output:   ${S3_PREFIX}/"
lscpu | grep -E 'Model name|CPU\(s\):|Flags' | head -n 4 || true

echo "=== Installing prerequisites ==="
apt-get -o DPkg::Lock::Timeout=180 update -qq
apt-get -o DPkg::Lock::Timeout=180 install -y -qq --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    pkg-config \
    python3 \
    unzip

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

if ! command -v fastchess >/dev/null 2>&1; then
    echo "Installing fastchess ${FASTCHESS_VERSION}..."
    mkdir -p /tmp/fastchess-install
    curl -fsSL "https://github.com/Disservin/fastchess/releases/download/${FASTCHESS_VERSION}/fastchess-linux-x86-64.tar" \
        | tar -x -C /tmp/fastchess-install
    install -m 755 /tmp/fastchess-install/fastchess-linux-x86-64/fastchess /usr/local/bin/fastchess
    rm -rf /tmp/fastchess-install
fi
fastchess --version || true

echo "=== Fetching opening book (8moves_v3.pgn) ==="
BOOK_PATH="${WORK_DIR}/8moves_v3.pgn"
if aws s3 cp --region "$AWS_REGION" --only-show-errors "s3://${S3_BUCKET}/books/8moves_v3.pgn" "$BOOK_PATH" 2>/dev/null; then
    echo "Loaded opening book from S3 cache: s3://${S3_BUCKET}/books/8moves_v3.pgn"
else
    echo "Opening book not cached in S3; downloading from official-stockfish/books..."
    curl -fsSL -o /tmp/8moves_v3.pgn.zip \
        "https://raw.githubusercontent.com/official-stockfish/books/master/8moves_v3.pgn.zip"
    unzip -o -d "$WORK_DIR" /tmp/8moves_v3.pgn.zip
    rm -f /tmp/8moves_v3.pgn.zip
    aws s3 cp --region "$AWS_REGION" --only-show-errors "$BOOK_PATH" "s3://${S3_BUCKET}/books/8moves_v3.pgn" || true
    echo "Cached opening book to s3://${S3_BUCKET}/books/8moves_v3.pgn"
fi

echo "=== Cloning repository and resolving commits ==="
REPO_DIR="${WORK_DIR}/repo"
rm -rf "$REPO_DIR"
git clone "$REPO_URL" "$REPO_DIR"
cd "$REPO_DIR"

resolve_ref() {
    local ref="$1"
    git fetch --tags origin "$ref" >/dev/null 2>&1 || git fetch --all --tags >/dev/null 2>&1 || true
    if git rev-parse --verify "${ref}^{commit}" >/dev/null 2>&1; then
        git rev-parse "${ref}^{commit}"
    elif git rev-parse --verify "origin/${ref}^{commit}" >/dev/null 2>&1; then
        git rev-parse "origin/${ref}^{commit}"
    else
        echo "Error: could not resolve git ref '${ref}'" >&2
        return 1
    fi
}

BASE_SHA="$(resolve_ref "$BASE_REF")"
HEAD_SHA="$(resolve_ref "$HEAD_REF")"
echo "  Resolved BASE_SHA: ${BASE_SHA}"
echo "  Resolved HEAD_SHA: ${HEAD_SHA}"

echo "=== Building baseline engine (${BASE_SHA}) with RUSTFLAGS='-C target-cpu=native' ==="
git checkout --force "$BASE_SHA"
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin duck_chess
cp target/release/duck_chess "${WORK_DIR}/duck_chess_base"

echo "=== Building head engine (${HEAD_SHA}) with RUSTFLAGS='-C target-cpu=native' ==="
git checkout --force "$HEAD_SHA"
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin duck_chess
cp target/release/duck_chess "${WORK_DIR}/duck_chess_head"

echo "=== Running deterministic bench on Base and Head ==="
"${WORK_DIR}/duck_chess_base" bench | tee "${WORK_DIR}/bench_base.txt"
"${WORK_DIR}/duck_chess_head" bench | tee "${WORK_DIR}/bench_head.txt"

echo "=== Running fastchess SPRT ==="
set +e
fastchess \
    -engine "cmd=${WORK_DIR}/duck_chess_head" name=Head \
    -engine "cmd=${WORK_DIR}/duck_chess_base" name=Base \
    -each "tc=${TC}" proto=uci "option.Hash=${HASH}" "option.Threads=${THREADS}" option.OwnBook=false "option.Move Overhead=${MOVE_OVERHEAD}" \
    -sprt "elo0=${ELO0}" "elo1=${ELO1}" alpha=0.05 beta=0.05 \
    -rounds "$ROUNDS" \
    -repeat \
    -autosaveinterval 0 \
    -concurrency "$CONCURRENCY" \
    -draw movenumber=40 movecount=8 score=10 \
    -resign movecount=3 score=400 twosided=true \
    -openings "file=${BOOK_PATH}" format=pgn order=random \
    2>&1 | tee "${WORK_DIR}/fastchess.log"
FASTCHESS_EXIT=${PIPESTATUS[0]}
set -e

echo "=== Parsing SPRT & bench results ==="
BASE_LABEL="${BASE_LABEL:-${BASE_REF}}"
HEAD_LABEL="${HEAD_LABEL:-${HEAD_REF}}"
export WORK_DIR BASE_REF HEAD_REF BASE_LABEL HEAD_LABEL BASE_SHA HEAD_SHA TC ELO0 ELO1 ROUNDS THREADS HASH CONCURRENCY MOVE_OVERHEAD S3_PREFIX FASTCHESS_EXIT
python3 - <<'PY'
from __future__ import annotations

import json
import os
import re
from pathlib import Path

work_dir = Path(os.environ["WORK_DIR"])
log_text = (work_dir / "fastchess.log").read_text(encoding="utf-8", errors="replace")
bench_base_text = (work_dir / "bench_base.txt").read_text(encoding="utf-8", errors="replace")
bench_head_text = (work_dir / "bench_head.txt").read_text(encoding="utf-8", errors="replace")
fastchess_exit = int(os.environ["FASTCHESS_EXIT"])

def parse_bench(text: str) -> tuple[int | None, int | None, str]:
    matches = re.findall(r"(\d+)\s+nodes\s+(\d+)\s+nps", text)
    if not matches:
        return None, None, "N/A"
    nodes, nps = int(matches[-1][0]), int(matches[-1][1])
    return nodes, nps, f"{nodes:,} nodes ({nps:,} nps)"

def last_match(pattern: str, text: str) -> str:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    return matches[-1].strip() if matches else "N/A"

base_nodes, base_nps, base_bench_str = parse_bench(bench_base_text)
head_nodes, head_nps, head_bench_str = parse_bench(bench_head_text)

nps_delta_str = "N/A"
if base_nps and head_nps and base_nps > 0:
    pct = ((head_nps - base_nps) / base_nps) * 100.0
    nps_delta_str = f"{pct:+.2f}%"

score_line = last_match(r"^Score of Head vs Base:.*$", log_text)
elo_line = last_match(r"^Elo(?:\s+difference)?:.*$", log_text)
nelo_line = last_match(r"^nElo:.*$", log_text)
ptnml_line = last_match(r"^Ptnml\(0-2\):.*$", log_text)
llr_line = last_match(r"^LLR:.*$", log_text)

outcome = "ERROR"
llr_val = None
lower_bound = None
upper_bound = None

if fastchess_exit == 0 and llr_line != "N/A":
    m = re.match(
        r"^LLR:\s*(-?\d+(?:\.\d+)?)\s*\((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)",
        llr_line,
    )
    if m:
        llr_val = float(m.group(1))
        lower_bound = float(m.group(2))
        upper_bound = float(m.group(3))
        if llr_val >= upper_bound:
            outcome = "ACCEPT"
        elif llr_val <= lower_bound:
            outcome = "REJECT"
        else:
            outcome = "INCONCLUSIVE"

# Extract final stats block (from the last "Score of Head vs Base:" onward)
tail_lines = []
lines = log_text.splitlines()
last_score_idx = None
for idx, line in enumerate(lines):
    if line.startswith("Score of Head vs Base:"):
        last_score_idx = idx
if last_score_idx is not None:
    tail_lines = lines[last_score_idx : last_score_idx + 20]
else:
    tail_lines = lines[-25:]

status_badge = {
    "ACCEPT": "PASS (H1 Accepted)",
    "REJECT": "FAIL (H0 Accepted / Patch Rejected)",
    "INCONCLUSIVE": "INCONCLUSIVE (Max Rounds Reached)",
    "ERROR": f"ERROR (fastchess exit={fastchess_exit})",
}[outcome]

summary_lines = [
    f"## AWS SPRT Result: {status_badge}",
    "",
    "### Configuration",
    "",
    "| Setting | Value |",
    "| --- | --- |",
    f"| Base | `{os.environ['BASE_LABEL']}` (`{os.environ['BASE_SHA'][:12]}`) |",
    f"| Head | `{os.environ['HEAD_LABEL']}` (`{os.environ['HEAD_SHA'][:12]}`) |",
    f"| Time Control | `{os.environ['TC']}` |",
    f"| SPRT Bounds | `[{os.environ['ELO0']}, {os.environ['ELO1']}]` (alpha=0.05, beta=0.05) |",
    f"| Engine Options | `Threads={os.environ['THREADS']}`, `Hash={os.environ['HASH']}MB`, `Move Overhead={os.environ['MOVE_OVERHEAD']}ms` |",
    f"| Concurrency / Max Rounds | `{os.environ['CONCURRENCY']}` / `{os.environ['ROUNDS']}` |",
    f"| S3 Logs | `{os.environ['S3_PREFIX']}/` |",
    "",
    "### SPRT Metrics",
    "",
    "| Metric | Value |",
    "| --- | --- |",
    f"| Outcome | **{status_badge}** |",
    f"| Score | `{score_line}` |",
    f"| Elo | `{elo_line}` |",
    f"| nElo | `{nelo_line}` |",
    f"| LLR | `{llr_line}` |",
    f"| Ptnml(0-2) | `{ptnml_line}` |",
    "",
    "### Bench Comparison (Depth 14, Single-Thread, Native CPU)",
    "",
    "| Engine | Commit | Nodes | NPS | NPS Delta |",
    "| --- | --- | --- | --- | --- |",
    f"| Base | `{os.environ['BASE_SHA'][:12]}` | `{f'{base_nodes:,}' if base_nodes is not None else 'N/A'}` | `{f'{base_nps:,}' if base_nps is not None else 'N/A'}` | baseline |",
    f"| Head | `{os.environ['HEAD_SHA'][:12]}` | `{f'{head_nodes:,}' if head_nodes is not None else 'N/A'}` | `{f'{head_nps:,}' if head_nps is not None else 'N/A'}` | `{nps_delta_str}` |",
    "",
    "### Final fastchess Output",
    "",
    "```text",
    *tail_lines,
    "```",
    "",
]

(work_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

result = {
    "outcome": outcome,
    "fastchess_exit": fastchess_exit,
    "base_sha": os.environ["BASE_SHA"],
    "head_sha": os.environ["HEAD_SHA"],
    "score": score_line,
    "elo": elo_line,
    "nelo": nelo_line,
    "llr": llr_line,
    "llr_value": llr_val,
    "lower_bound": lower_bound,
    "upper_bound": upper_bound,
    "ptnml": ptnml_line,
    "bench_base": {"nodes": base_nodes, "nps": base_nps, "summary": base_bench_str},
    "bench_head": {"nodes": head_nodes, "nps": head_nps, "summary": head_bench_str},
    "nps_delta": nps_delta_str,
}
(work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print((work_dir / "summary.md").read_text(encoding="utf-8"))
PY

upload_artifacts

OUTCOME="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["outcome"])' "${WORK_DIR}/result.json")"
case "$OUTCOME" in
    ACCEPT)
        echo "PASS: SPRT accepted H1."
        exit 0
        ;;
    REJECT)
        echo "FAIL: SPRT rejected patch (accepted H0)." >&2
        exit 1
        ;;
    INCONCLUSIVE)
        echo "FAIL: SPRT finished inconclusive within ${ROUNDS} rounds." >&2
        exit 1
        ;;
    *)
        echo "FAIL: SPRT encountered an error (fastchess_exit=${FASTCHESS_EXIT})." >&2
        exit 1
        ;;
esac
