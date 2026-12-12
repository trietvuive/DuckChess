#!/usr/bin/env bash
# Run SPRT (Sequential Probability Ratio Test) with fastchess for DuckChess.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

BASELINE=""
TEST=""
TC="10+0.1"
ELO0="0"
ELO1="10"
ALPHA="0.05"
BETA="0.05"
CONCURRENCY="4"
HASH="16"
THREADS="1"
MOVE_OVERHEAD=""
BOOK=""
ROUNDS="100000"
ALLOW_INCONCLUSIVE=0
DRAW_ENABLED=1
DRAW_MOVENUMBER="40"
DRAW_MOVECOUNT="8"
DRAW_SCORE="10"
RESIGN_ENABLED=1
RESIGN_MOVECOUNT="3"
RESIGN_SCORE="400"
DEBUG_ARGS=()
DEFAULT_BOOK="$REPO_ROOT/opening_books/8moves_v3.pgn"

if [[ "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* || "${OSTYPE:-}" == win32* ]]; then
    EXE=".exe"
else
    EXE=""
fi

usage() {
    cat <<'EOF'
Run SPRT (Sequential Probability Ratio Test) with fastchess for DuckChess.
Compares a baseline engine vs a test engine and stops early when the result is statistically clear.

Prerequisites:
  - fastchess in PATH (https://github.com/Disservin/fastchess)
  - Two engine binaries: baseline (e.g. current master) and test (e.g. your patch)

Usage:
  ./scripts/sprt.sh [OPTIONS]

Options:
  --base PATH           Path to baseline engine (default: target/release/duck_chess_base)
  --test PATH           Path to test engine (default: target/release/duck_chess)
  --tc TC               Time control, Cutechess format (default: 10+0.1)
  --elo0 ELO            SPRT H0: null hypothesis Elo (default: 0)
  --elo1 ELO            SPRT H1: alternative hypothesis Elo (default: 10)
  --alpha A             Type I error (default: 0.05)
  --beta B              Type II error (default: 0.05)
  --concurrency N       Games in parallel (default: 4)
  --hash MB             UCI Hash size in MB per engine (default: 16)
  --threads N           UCI Threads per engine (default: 1)
  --move-overhead MS    UCI Move Overhead in ms per engine (default: engine default)
  --book PATH           Opening book (PGN or EPD). Default: opening_books/8moves_v3.pgn if present
  --rounds N            Max rounds (default: 100000; SPRT usually stops earlier)
  --draw-movenumber N   Draw adjudication min move number (default: 40)
  --draw-movecount N    Draw adjudication consecutive moves (default: 8)
  --draw-score CP       Draw adjudication max abs score in cp (default: 10)
  --no-draw             Disable draw adjudication
  --resign-movecount N  Resign adjudication consecutive moves (default: 3)
  --resign-score CP     Resign adjudication min abs score in cp (default: 400)
  --no-resign           Disable resign adjudication
  --no-adjudicate       Disable both draw and resign adjudication
  --allow-inconclusive  Exit 0 if rounds finish without reaching either SPRT bound
  --debug               Enable fastchess logging to fastchess.log
  --help                Show this help
EOF
}

require_arg() {
    if [[ $# -lt 2 || -z "$2" ]]; then
        echo "Error: option '$1' requires a value." >&2
        usage >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --base)               require_arg "$@"; BASELINE="$2"; shift 2 ;;
        --test)               require_arg "$@"; TEST="$2"; shift 2 ;;
        --tc)                 require_arg "$@"; TC="$2"; shift 2 ;;
        --elo0)               require_arg "$@"; ELO0="$2"; shift 2 ;;
        --elo1)               require_arg "$@"; ELO1="$2"; shift 2 ;;
        --alpha)              require_arg "$@"; ALPHA="$2"; shift 2 ;;
        --beta)               require_arg "$@"; BETA="$2"; shift 2 ;;
        --concurrency)        require_arg "$@"; CONCURRENCY="$2"; shift 2 ;;
        --hash)               require_arg "$@"; HASH="$2"; shift 2 ;;
        --threads)            require_arg "$@"; THREADS="$2"; shift 2 ;;
        --move-overhead)      require_arg "$@"; MOVE_OVERHEAD="$2"; shift 2 ;;
        --book)               require_arg "$@"; BOOK="$2"; shift 2 ;;
        --rounds)             require_arg "$@"; ROUNDS="$2"; shift 2 ;;
        --draw-movenumber)    require_arg "$@"; DRAW_MOVENUMBER="$2"; shift 2 ;;
        --draw-movecount)     require_arg "$@"; DRAW_MOVECOUNT="$2"; shift 2 ;;
        --draw-score)         require_arg "$@"; DRAW_SCORE="$2"; shift 2 ;;
        --no-draw)            DRAW_ENABLED=0; shift ;;
        --resign-movecount)   require_arg "$@"; RESIGN_MOVECOUNT="$2"; shift 2 ;;
        --resign-score)       require_arg "$@"; RESIGN_SCORE="$2"; shift 2 ;;
        --no-resign)          RESIGN_ENABLED=0; shift ;;
        --no-adjudicate)      DRAW_ENABLED=0; RESIGN_ENABLED=0; shift ;;
        --allow-inconclusive) ALLOW_INCONCLUSIVE=1; shift ;;
        --debug)              DEBUG_ARGS=(-log "file=fastchess.log" "level=info"); shift ;;
        --help|-h)            usage; exit 0 ;;
        *)                    echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$BASELINE" ]]; then
    BASELINE="$REPO_ROOT/target/release/duck_chess_base${EXE}"
fi
if [[ -z "$TEST" ]]; then
    TEST="$REPO_ROOT/target/release/duck_chess${EXE}"
fi

if [[ -z "$BOOK" && -f "$DEFAULT_BOOK" ]]; then
    BOOK="$DEFAULT_BOOK"
fi

if ! command -v fastchess &>/dev/null; then
    echo "Error: fastchess not found in PATH." >&2
    echo "Install from: https://github.com/Disservin/fastchess" >&2
    exit 1
fi

for path in "$BASELINE" "$TEST"; do
    if [[ ! -f "$path" ]]; then
        echo "Error: Engine not found: $path" >&2
        echo "Build with: cargo build --release --bin duck_chess" >&2
        echo "For baseline vs test: build baseline, copy to duck_chess_base${EXE}, then build test." >&2
        exit 1
    fi
done

BASELINE="$(cd "$(dirname "$BASELINE")" && pwd)/$(basename "$BASELINE")"
TEST="$(cd "$(dirname "$TEST")" && pwd)/$(basename "$TEST")"

OPENINGS_ARGS=()
if [[ -n "$BOOK" ]]; then
    if [[ ! -f "$BOOK" ]]; then
        echo "Error: Book not found: $BOOK" >&2
        exit 1
    fi
    BOOK="$(cd "$(dirname "$BOOK")" && pwd)/$(basename "$BOOK")"
    if [[ "$BOOK" == *.pgn ]]; then
        OPENINGS_ARGS=(-openings "file=$BOOK" "format=pgn" "order=random")
    else
        OPENINGS_ARGS=(-openings "file=$BOOK" "format=epd" "order=random")
    fi
else
    echo "========================================================================" >&2
    echo "WARNING: No opening book provided or found at $DEFAULT_BOOK" >&2
    echo "Running SPRT without an opening book repeats identical openings and" >&2
    echo "produces unreliable Elo results. Pass --book PATH or download a book" >&2
    echo "(see opening_books/README.md)." >&2
    echo "========================================================================" >&2
    echo "" >&2
fi

EACH_ARGS=("tc=$TC" "proto=uci" "option.Hash=$HASH" "option.Threads=$THREADS" "option.OwnBook=false")
if [[ -n "$MOVE_OVERHEAD" ]]; then
    EACH_ARGS+=("option.Move Overhead=$MOVE_OVERHEAD")
fi

ADJUDICATION_ARGS=()
if [[ "$DRAW_ENABLED" -eq 1 ]]; then
    ADJUDICATION_ARGS+=(-draw "movenumber=$DRAW_MOVENUMBER" "movecount=$DRAW_MOVECOUNT" "score=$DRAW_SCORE")
fi
if [[ "$RESIGN_ENABLED" -eq 1 ]]; then
    ADJUDICATION_ARGS+=(-resign "movecount=$RESIGN_MOVECOUNT" "score=$RESIGN_SCORE" "twosided=true")
fi

echo "SPRT test: Test vs Base"
echo "  Test:     $TEST"
echo "  Baseline: $BASELINE"
echo "  TC:       $TC  Concurrency: $CONCURRENCY  Hash: ${HASH}MB  Threads: $THREADS"
if [[ -n "$MOVE_OVERHEAD" ]]; then
    echo "  Overhead: ${MOVE_OVERHEAD}ms"
fi
echo "  SPRT:     elo0=$ELO0 elo1=$ELO1 alpha=$ALPHA beta=$BETA"
echo "  Adjudic.: draw=$( [[ "$DRAW_ENABLED" -eq 1 ]] && echo "movenumber=$DRAW_MOVENUMBER,movecount=$DRAW_MOVECOUNT,score=$DRAW_SCORE" || echo "off" ) resign=$( [[ "$RESIGN_ENABLED" -eq 1 ]] && echo "movecount=$RESIGN_MOVECOUNT,score=$RESIGN_SCORE,twosided=true" || echo "off" )"
echo "  Book:     ${BOOK:-none}"
echo ""
echo "Running SPRT... (use --debug to enable logging if issues occur)"
echo ""

OUTPUT_FILE="$(mktemp)"
trap 'rm -f "$OUTPUT_FILE"' EXIT

set +e
fastchess \
    -engine "cmd=$TEST" name=Test \
    -engine "cmd=$BASELINE" name=Base \
    -each "${EACH_ARGS[@]}" \
    -sprt "elo0=$ELO0" "elo1=$ELO1" "alpha=$ALPHA" "beta=$BETA" \
    -rounds "$ROUNDS" \
    -repeat \
    -autosaveinterval 0 \
    -concurrency "$CONCURRENCY" \
    ${ADJUDICATION_ARGS[@]+"${ADJUDICATION_ARGS[@]}"} \
    ${OPENINGS_ARGS[@]+"${OPENINGS_ARGS[@]}"} \
    ${DEBUG_ARGS[@]+"${DEBUG_ARGS[@]}"} 2>&1 | tee "$OUTPUT_FILE"
FASTCHESS_EXIT=${PIPESTATUS[0]}
set -e

if [[ "$FASTCHESS_EXIT" -ne 0 ]]; then
    echo ""
    echo "FAIL: fastchess exited with code $FASTCHESS_EXIT" >&2
    exit 1
fi

LLR_LINE="$(grep -E '^LLR:' "$OUTPUT_FILE" | tail -n 1 || true)"
if [[ -z "$LLR_LINE" ]]; then
    echo ""
    echo "FAIL: no SPRT LLR result found in fastchess output" >&2
    exit 1
fi

echo ""
echo "Final: $LLR_LINE"

LLR_VAL="$(sed -nE 's/^LLR:[[:space:]]*(-?[0-9]+(\.[0-9]+)?).*/\1/p' <<< "$LLR_LINE")"
BOUNDS="$(sed -nE 's/.*\((-?[0-9]+(\.[0-9]+)?),[[:space:]]*(-?[0-9]+(\.[0-9]+)?)\).*/\1 \3/p' <<< "$LLR_LINE")"
LOWER_BOUND="${BOUNDS%% *}"
UPPER_BOUND="${BOUNDS#* }"

if [[ -z "$LLR_VAL" || -z "$BOUNDS" || -z "$LOWER_BOUND" || -z "$UPPER_BOUND" ]]; then
    echo "FAIL: could not parse LLR and bounds from: $LLR_LINE" >&2
    exit 1
fi

OUTCOME="$(awk -v llr="$LLR_VAL" -v lo="$LOWER_BOUND" -v hi="$UPPER_BOUND" '
    BEGIN {
        if (llr + 0 >= hi + 0) print "ACCEPT"
        else if (llr + 0 <= lo + 0) print "REJECT"
        else print "INCONCLUSIVE"
    }
')"

case "$OUTCOME" in
    ACCEPT)
        echo "PASS: SPRT accepted H1 (LLR $LLR_VAL >= $UPPER_BOUND, elo1=$ELO1)"
        exit 0
        ;;
    REJECT)
        echo "FAIL: SPRT accepted H0 / rejected patch (LLR $LLR_VAL <= $LOWER_BOUND, elo0=$ELO0)" >&2
        exit 1
        ;;
    INCONCLUSIVE)
        echo "INCONCLUSIVE: SPRT did not reach bounds ($LOWER_BOUND, $UPPER_BOUND) within $ROUNDS rounds (LLR=$LLR_VAL)"
        if [[ "$ALLOW_INCONCLUSIVE" -eq 1 ]]; then
            echo "PASS: --allow-inconclusive set (no regression confirmed)"
            exit 0
        fi
        echo "FAIL: treating inconclusive as failure (pass --allow-inconclusive to permit)" >&2
        exit 1
        ;;
esac
