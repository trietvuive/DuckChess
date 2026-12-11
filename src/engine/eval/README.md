# Evaluation

Static position scores for search (centipawns, side to move), clamped to `[-MAX_EVAL, MAX_EVAL]` (`±20_000`) with insufficient-material draws returning `0`.

- **NNUE (default)**: `(768 → 256) × 2 → 1` dual-perspective `SCReLU` network with SIMD acceleration (`AVX2` on `x86_64`, `NEON` on `aarch64`, scalar fallback). Trained with [bullet](https://github.com/jw1912/bullet) via `src/bin/train_nnue.rs` (`--features train`). Quantized weights are embedded from `src/engine/eval/nnue/net.bin`.
- **Material**: Classical piece values, piece mobility, and side-to-move tempo (`18 cp`), available as a fallback via UCI option `Eval`.

UCI option `Eval` selects the backend (`NNUE` default, `Material` fallback). The crate `evaluate()` helper uses `Evaluator::new()` (`NNUE`).
