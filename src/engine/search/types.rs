//! Search limits, score formatting, search info/results, and shared constants.

use std::fmt;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use shakmaty::{CastlingMode, Move};

pub const MAX_DEPTH: u32 = 64;
pub const MAX_PLY: usize = 128;
pub const MATE_SCORE: i32 = 29_000;
pub const MAX_THREADS: usize = 256;
pub const MAX_MULTI_PV: usize = 256;
pub const MAX_RANDOMNESS: u32 = 1000;
pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 25;
pub const MIN_MOVE_OVERHEAD_MS: u64 = 0;
pub const MAX_MOVE_OVERHEAD_MS: u64 = 5_000;

pub(super) const INFINITY: i32 = 30_000;
pub(super) const MATE_THRESHOLD: i32 = MATE_SCORE - 2 * MAX_PLY as i32;
pub(super) const DRAW_SCORE: i32 = 0;

/// Lock-free state for UCI pondering (`go ponder` -> `ponderhit`).
///
/// While pondering (before [`Self::hit`] is called), time limits remain suspended
/// so the engine keeps searching on the opponent's clock. Once [`Self::hit`]
/// records the hit timestamp, time budgets activate seamlessly measured from that
/// moment without restarting the search.
#[derive(Debug, Default)]
pub struct PonderControl {
    hit_at: OnceLock<Instant>,
}

impl PonderControl {
    /// Creates an active ponder control (not yet hit).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hit_at: OnceLock::new(),
        }
    }

    /// Transitions from pondering into active timed search, recording `Instant::now()`.
    /// Subsequent calls are idempotent no-ops.
    pub fn hit(&self) {
        let _ = self.hit_at.set(Instant::now());
    }

    /// Returns the timestamp when `ponderhit` was received, or `None` if still pondering.
    #[must_use]
    pub fn hit_time(&self) -> Option<Instant> {
        self.hit_at.get().copied()
    }

    /// Returns `true` if `ponderhit` has been received.
    #[must_use]
    pub fn is_hit(&self) -> bool {
        self.hit_at.get().is_some()
    }
}

/// Search constraints parsed from a UCI `go` command or constructed programmatically.
#[derive(Debug, Clone, Default)]
pub struct SearchLimits {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub movetime: Option<Duration>,
    pub wtime: Option<Duration>,
    pub btime: Option<Duration>,
    pub winc: Option<Duration>,
    pub binc: Option<Duration>,
    pub movestogo: Option<u32>,
    pub mate: Option<u32>,
    pub infinite: bool,
    pub searchmoves: Vec<Move>,
}

/// Evaluation score reported to callers / UCI (`cp` or `mate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Score {
    Cp(i32),
    Mate(i32),
}

impl Score {
    /// Convert an internal search score into centipawns or mate-in-N moves.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        if raw >= MATE_THRESHOLD {
            let plies = MATE_SCORE - raw;
            if plies <= 0 {
                Self::Mate(1)
            } else {
                Self::Mate((plies + 1) / 2)
            }
        } else if raw <= -MATE_THRESHOLD {
            let plies = MATE_SCORE + raw;
            if plies <= 0 {
                Self::Mate(0)
            } else {
                Self::Mate(-((plies + 1) / 2))
            }
        } else {
            Self::Cp(raw)
        }
    }
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Cp(cp) => write!(f, "cp {cp}"),
            Self::Mate(moves) => write!(f, "mate {moves}"),
        }
    }
}

/// Structured search progress update emitted after each completed iteration / PV line.
#[derive(Debug, Clone)]
pub struct SearchInfo {
    pub depth: u32,
    pub seldepth: u32,
    pub multipv: usize,
    pub score: Score,
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: u32,
    pub time: Duration,
    pub pv: Vec<Move>,
}

impl SearchInfo {
    /// Format this progress snapshot as a UCI `info` line.
    #[must_use]
    pub fn to_uci_string(&self) -> String {
        let mut out = format!(
            "info depth {} seldepth {} multipv {} score {} nodes {} nps {} hashfull {} time {}",
            self.depth,
            self.seldepth,
            self.multipv.max(1),
            self.score,
            self.nodes,
            self.nps,
            self.hashfull,
            self.time.as_millis(),
        );
        if !self.pv.is_empty() {
            out.push_str(" pv");
            for mv in &self.pv {
                out.push(' ');
                out.push_str(&mv.to_uci(CastlingMode::Standard).to_string());
            }
        }
        out
    }
}

/// Final outcome returned by [`super::Searcher::search`].
#[derive(Debug, Clone, Default)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub ponder_move: Option<Move>,
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub pv: Vec<Move>,
}

/// Convert a root-relative search score to a node-relative TT score.
#[inline]
pub(super) fn score_to_tt(score: i32, ply: usize) -> i16 {
    let adjusted = if score >= MATE_THRESHOLD {
        score + ply as i32
    } else if score <= -MATE_THRESHOLD {
        score - ply as i32
    } else {
        score
    };
    adjusted.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// Convert a node-relative TT score back to a root-relative search score.
#[inline]
pub(super) const fn score_from_tt(score: i16, ply: usize) -> i32 {
    let s = score as i32;
    if s >= MATE_THRESHOLD {
        s - ply as i32
    } else if s <= -MATE_THRESHOLD {
        s + ply as i32
    } else {
        s
    }
}
