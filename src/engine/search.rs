//! Search: iterative deepening, negamax (alpha-beta), PVS, LMR, NMP, quiescence, and Lazy SMP.

mod negamax;
mod ordering;
mod pv;
mod searcher;
mod types;

pub use crate::engine::tt::{DEFAULT_HASH_MB, MAX_HASH_MB, MIN_HASH_MB};
pub use searcher::Searcher;
pub use types::{
    MATE_SCORE, MAX_DEPTH, MAX_MULTI_PV, MAX_PLY, MAX_RANDOMNESS, MAX_THREADS, Score, SearchInfo,
    SearchLimits, SearchResult,
};
