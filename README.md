# DuckChess

[![CI](https://github.com/trietvuive/DuckChess/actions/workflows/ci.yml/badge.svg)](https://github.com/trietvuive/DuckChess/actions/workflows/ci.yml)

![DuckChess logo](logo.png)

A standard-chess UCI engine written in Rust featuring quantized NNUE evaluation (with SIMD acceleration), alpha-beta/PVS negamax search with a lockless transposition table, Lazy SMP multithreading, and PGN/EPD opening book support.

Play it on Lichess at https://lichess.org/@/DuckChessEngine.

## Build & Development

Requires Rust `stable` (edition 2024; see `rust-toolchain.toml`).

```bash
# Build release binary (target/release/duck_chess)
cargo build --release

# Run the engine interactively
cargo run --release

# Run tests, formatting check, and clippy lints
cargo test
cargo fmt --all -- --check
cargo lint

# Optional: enable the repository pre-commit hook (fmt check + clippy)
git config core.hooksPath .githooks
```

## UCI Usage

DuckChess works with any UCI-compatible chess GUI (such as En Croissant or [Pawn Appetit](https://github.com/Pawn-Appetit/pawn-appetit)).

### UCI Options

| Option | Type | Default | Range / Values | Description |
| --- | --- | --- | --- | --- |
| `Hash` | spin | `64` | `1` – `4096` | Transposition table size in MiB |
| `Threads` | spin | `1` | `1` – `256` | Number of Lazy SMP search threads |
| `MultiPV` | spin | `1` | `1` – `256` | Number of principal variations to search |
| `Eval` | combo | `NNUE` | `NNUE`, `Material` | Evaluation backend |
| `OwnBook` | check | `true` | `true` / `false` | Play moves from the loaded opening book |
| `BookPath` | string | `<empty>` | file path | Path to a `.pgn` or `.epd` opening book |
| `Randomness` | spin | `0` | `0` – `1000` | Centipawn window for randomized root move selection |
| `Move Overhead` | spin | `100` | `0` – `5000` | Time safety buffer in milliseconds for GUI/network lag |
| `Ponder` | check | `false` | `true` / `false` | Enable pondering during the opponent's turn |

### Debug Commands

In addition to standard UCI commands (`uci`, `isready`, `setoption`, `ucinewgame`, `position`, `go`, `stop`, `ponderhit`, `debug`, `quit`), the interactive prompt supports:

- `d` / `display` — print the current ASCII board, FEN, and Zobrist hash
- `eval` — print the static evaluation of the current position
- `perft <depth>` — run move-generation perft to `<depth>`

## Opening Book

Set **BookPath** to a `.pgn` or `.epd` file and keep **OwnBook** enabled (`true`). When the current position is in the book, the engine samples a legal book move weighted by frequency. See [opening_books/README.md](opening_books/README.md) for fetching books such as `opening_books/8moves_v3.pgn`.

## Running as a Lichess Bot

### Docker (Recommended)

```bash
cp .env.example .env
# Edit .env with your Lichess bot API token
docker compose up -d
```

The container builds `duck_chess` from source, bundles it with [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) using `config.docker.yml`, and runs as a non-root user. Use `docker compose logs -f` to monitor and `docker compose down` to stop.

### Local Script

Clone `lichess-bot` into `./lichess-bot`, create `./lichess-bot/config.yml` (see `config.docker.yml` as a template), and run:

```bash
./scripts/lichess-bot.sh
```

## NNUE Training

Training uses [bullet](https://github.com/jw1912/bullet) behind the optional `train` feature (`src/bin/train_nnue.rs`).

```bash
# Download Stockfish smallnet binpacks, train, install src/engine/eval/nnue/net.bin, and rebuild
./scripts/train.sh

# Override training hyperparameters or pass a custom dataset
./scripts/train.sh --superbatches 800 --threads 8 --data path/to/data.binpack

# Plot loss curve from a training log
./scripts/train.sh --plot checkpoints/duckchess_nnue-400/log.txt
```

## SPRT Testing

Compare a baseline binary (`target/release/duck_chess_base`) against the current build (`target/release/duck_chess`) using [fastchess](https://github.com/Disservin/fastchess):

```bash
./scripts/sprt.sh --tc 10+0.1 --elo0 0 --elo1 10 --concurrency 4
```
