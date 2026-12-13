//! Search: iterative deepening, negamax (alpha-beta), PVS, LMR, NMP, SEE, quiescence, and Lazy SMP.

pub(crate) mod corrhist;
mod movegen;
mod movepicker;
mod negamax;
mod ordering;
mod pv;
mod searcher;
mod see;
mod types;
#[cfg(test)]
mod zobrist;

pub use crate::engine::tt::{DEFAULT_HASH_MB, MAX_HASH_MB, MIN_HASH_MB};
pub use movegen::generate_captures;
pub use searcher::{Searcher, ThreadVoteCandidate, TimeBudget, select_best_thread};
pub use see::see_ge;
pub use types::{
    DEFAULT_MOVE_OVERHEAD_MS, MATE_SCORE, MAX_DEPTH, MAX_MOVE_OVERHEAD_MS, MAX_MULTI_PV, MAX_PLY,
    MAX_RANDOMNESS, MAX_THREADS, MIN_MOVE_OVERHEAD_MS, PonderControl, Score, SearchInfo,
    SearchLimits, SearchResult,
};
