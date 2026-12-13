# DuckChess

[![CI](https://github.com/trietvuive/DuckChess/actions/workflows/ci.yml/badge.svg)](https://github.com/trietvuive/DuckChess/actions/workflows/ci.yml)

![DuckChess logo](logo.png)

A standard-chess UCI engine written in Rust. Use alpha-beta search, NNUE, SPRT for testing.

Play it on Lichess at https://lichess.org/@/DuckChessEngine. Note that it's superhuman so it'll beat you, you'll need an engine to to put up a fight against it.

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
```
