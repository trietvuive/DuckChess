//! Negamax search with alpha-beta pruning, PVS, logarithmic LMR, RFP, razoring,
//! null-move pruning, ProbCut, IIR, LMP, futility pruning, SEE pruning, staged
//! TT move, singular extensions, multi-cut, negative extensions, incremental NNUE
//! evaluation, and quiescence search.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use shakmaty::{Color, Move, Role};

use crate::engine::board::{FastMove, FastMoveList, FastPos};
use crate::engine::eval::nnue::AccumulatorStack;
use crate::engine::eval::{
    EvalKind, Evaluator, adjust_endgame_fast, apply_rule50_dampening, piece_value,
};
use crate::engine::tt::{PackedMove, TTEntry, TTFlag, TranspositionTable};

use super::corrhist::{CorrKeys, CorrectionHistory};
use super::movepicker::{MAX_BAD_CAPTURES, MovePicker, PlyMoveBuf};
use super::ordering::{
    CaptureHistory, ContHistory, CounterMoveTable, HistoryTable, KillerMoves, MAX_MOVES, PrevMove,
    history_bonus, pick_next_move_fast, score_moves_fast, score_tactical_move_fast,
};
use super::pv::PvTable;
use super::see::see_ge_fast;
use super::types::{
    DRAW_SCORE, INFINITY, MATE_SCORE, MATE_THRESHOLD, MAX_PLY, PonderControl, score_from_tt,
    score_to_tt,
};

const EVAL_NONE: i32 = -INFINITY - 1;

/// Precomputed logarithmic Late Move Reduction table: `0.75 + ln(d) * ln(m) / 2.25`.
static LMR_TABLE: LazyLock<[[i32; 64]; 64]> = LazyLock::new(|| {
    let mut table = [[0i32; 64]; 64];
    for (d, row) in table.iter_mut().enumerate().skip(1) {
        let ln_d = (d as f64).ln();
        for (m, cell) in row.iter_mut().enumerate().skip(1) {
            let r = 0.75 + ln_d * (m as f64).ln() / 2.25;
            *cell = r as i32;
        }
    }
    table
});

/// Alpha-beta search window `[alpha, beta]`.
#[derive(Clone, Copy)]
pub(super) struct Window {
    pub alpha: i32,
    pub beta: i32,
}

/// Result of searching one root iteration / aspiration window.
pub(super) struct RootOutcome {
    pub best_move: Option<FastMove>,
    pub score: i32,
    pub pv: Vec<Move>,
}

/// Scored root move with its principal variation.
pub(super) struct RootCandidate {
    pub mv: FastMove,
    pub score: i32,
    pub pv: Vec<Move>,
}

/// Per-search invocation context passed to [`SearchWorker::prepare_search`].
pub(super) struct SearchContext<'a> {
    pub(super) tt: Arc<TranspositionTable>,
    pub(super) evaluator: Evaluator,
    pub(super) root_pos: &'a FastPos,
    pub(super) history: &'a [u64],
    pub(super) root_hash: u64,
    pub(super) external_stop: Arc<AtomicBool>,
    pub(super) internal_stop: Arc<AtomicBool>,
    pub(super) helper_stop: Arc<AtomicBool>,
    pub(super) start_time: Instant,
    pub(super) time_limit: Option<Duration>,
    pub(super) emergency: bool,
    pub(super) ponder: Option<Arc<PonderControl>>,
    pub(super) node_limit: Option<u64>,
    pub(super) global_nodes: Arc<AtomicU64>,
}

/// Number of `(from, to)` slots for per-root-move node tracking (`64 * 64`).
const ROOT_MOVE_NODE_SLOTS: usize = 64 * 64;

#[inline]
const fn root_move_index(mv: FastMove) -> usize {
    ((mv.from() as usize) << 6) | (mv.to() as usize)
}

/// Per-thread mutable search state persisted across moves and reused on each search.
pub(super) struct SearchWorker {
    pub(super) tt: Arc<TranspositionTable>,
    pub(super) evaluator: Evaluator,
    pub(super) nnue_stack: Option<AccumulatorStack>,
    pub(super) margin_scale: i32,
    pub(super) killers: KillerMoves,
    pub(super) countermoves: CounterMoveTable,
    pub(super) history: HistoryTable,
    pub(super) cont_history: ContHistory,
    pub(super) capture_history: CaptureHistory,
    pub(super) corr_hist: Box<CorrectionHistory>,
    pub(super) move_bufs: Box<[PlyMoveBuf]>,
    pub(super) pv: PvTable,
    pub(super) root_move_nodes: Box<[u64; ROOT_MOVE_NODE_SLOTS]>,
    pub(super) eval_stack: [i32; MAX_PLY + 2],
    pub(super) move_stack: [Option<PrevMove>; MAX_PLY + 2],
    pub(super) excluded_moves: [PackedMove; MAX_PLY + 2],
    pub(super) double_exts: [u8; MAX_PLY + 2],
    pub(super) root_depth: i32,
    pub(super) plies_from_null: [usize; MAX_PLY + 2],
    pub(super) hash_stack: Vec<u64>,
    pub(super) root_history_len: usize,
    pub(super) external_stop: Arc<AtomicBool>,
    pub(super) internal_stop: Arc<AtomicBool>,
    pub(super) helper_stop: Arc<AtomicBool>,
    pub(super) is_main: bool,
    pub(super) start_time: Instant,
    pub(super) time_limit: Option<Duration>,
    pub(super) emergency: bool,
    pub(super) ponder: Option<Arc<PonderControl>>,
    pub(super) node_limit: Option<u64>,
    pub(super) global_nodes: Arc<AtomicU64>,
    pub(super) local_nodes: u64,
    pub(super) flushed_nodes: u64,
    pub(super) check_interval: u64,
    pub(super) seldepth: u32,
    pub(super) aborted: bool,
    pub(super) allow_time_abort: bool,
    pub(super) tables_warm: bool,
}

#[inline]
fn compute_check_interval(time_limit: Option<Duration>, node_limit: Option<u64>) -> u64 {
    let time_interval = match time_limit {
        Some(limit) if limit <= Duration::from_millis(25) => 64,
        Some(limit) if limit <= Duration::from_millis(100) => 256,
        Some(limit) if limit <= Duration::from_millis(500) => 512,
        _ => 1024,
    };
    node_limit.map_or(time_interval, |limit| (limit / 8).clamp(1, time_interval))
}

impl SearchWorker {
    /// Allocate a persistent, reusable worker with zeroed history/ordering tables.
    ///
    /// The NNUE accumulator stack is allocated lazily on the first NNUE search and
    /// subsequently reused via [`AccumulatorStack::reset`].
    pub(super) fn new_persistent(
        tt: Arc<TranspositionTable>,
        evaluator: Evaluator,
        is_main: bool,
    ) -> Box<Self> {
        let margin_scale = match evaluator.backend() {
            EvalKind::Nnue => 2,
            EvalKind::Material => 1,
        };
        let dummy_stop = Arc::new(AtomicBool::new(false));
        Box::new(Self {
            tt,
            evaluator,
            nnue_stack: None,
            margin_scale,
            killers: KillerMoves::new(),
            countermoves: CounterMoveTable::new(),
            history: HistoryTable::new(),
            cont_history: ContHistory::new(),
            capture_history: CaptureHistory::new(),
            corr_hist: Box::new(CorrectionHistory::new()),
            move_bufs: (0..MAX_PLY + 2)
                .map(|_| PlyMoveBuf::new())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            pv: PvTable::new(),
            root_move_nodes: Box::new([0; ROOT_MOVE_NODE_SLOTS]),
            eval_stack: [EVAL_NONE; MAX_PLY + 2],
            move_stack: [None; MAX_PLY + 2],
            excluded_moves: [PackedMove::NONE; MAX_PLY + 2],
            double_exts: [0; MAX_PLY + 2],
            root_depth: 0,
            plies_from_null: [0; MAX_PLY + 2],
            hash_stack: Vec::with_capacity(MAX_PLY + 64),
            root_history_len: 0,
            external_stop: Arc::clone(&dummy_stop),
            internal_stop: Arc::clone(&dummy_stop),
            helper_stop: dummy_stop,
            is_main,
            start_time: Instant::now(),
            time_limit: None,
            emergency: false,
            ponder: None,
            node_limit: None,
            global_nodes: Arc::new(AtomicU64::new(0)),
            local_nodes: 0,
            flushed_nodes: 0,
            check_interval: 1024,
            seldepth: 0,
            aborted: false,
            allow_time_abort: false,
            tables_warm: false,
        })
    }

    /// Zero all persistent heuristic, ordering, and correction tables in place.
    pub(super) fn clear_tables(&mut self) {
        if !self.tables_warm {
            return;
        }
        self.corr_hist.clear();
        self.history.clear();
        self.capture_history.clear();
        self.cont_history.clear();
        self.countermoves.clear();
        self.killers.clear();
        self.pv.clear();
        self.root_move_nodes.fill(0);
        self.tables_warm = false;
    }

    /// Prepare this persistent worker for a new search, aging warm history tables and
    /// resetting per-search stacks without heap reallocations.
    pub(super) fn prepare_search(&mut self, ctx: SearchContext<'_>) {
        if self.tables_warm {
            self.history.age();
            self.capture_history.age();
            self.cont_history.age();
        }
        self.tables_warm = true;

        self.tt = ctx.tt;
        self.evaluator = ctx.evaluator;
        match ctx.evaluator.backend() {
            EvalKind::Nnue => {
                if let Some(ref mut stack) = self.nnue_stack {
                    stack.reset_fast(ctx.root_pos);
                } else {
                    self.nnue_stack = Some(AccumulatorStack::new_fast(ctx.root_pos));
                }
                self.margin_scale = 2;
            }
            EvalKind::Material => {
                self.nnue_stack = None;
                self.margin_scale = 1;
            }
        }

        self.killers.clear();
        self.pv.clear();
        if self.is_main {
            self.root_move_nodes.fill(0);
        }
        self.eval_stack.fill(EVAL_NONE);
        self.move_stack.fill(None);
        self.excluded_moves.fill(PackedMove::NONE);
        self.double_exts.fill(0);
        self.root_depth = 0;

        self.hash_stack.clear();
        let needed = ctx.history.len() + MAX_PLY + 2;
        if self.hash_stack.capacity() < needed {
            self.hash_stack.reserve(needed - self.hash_stack.capacity());
        }
        self.hash_stack.extend_from_slice(ctx.history);
        if self.hash_stack.last().copied() != Some(ctx.root_hash) {
            self.hash_stack.push(ctx.root_hash);
        }
        self.root_history_len = self.hash_stack.len() - 1;

        self.plies_from_null.fill(0);
        self.plies_from_null[0] = self.root_history_len;

        self.external_stop = ctx.external_stop;
        self.internal_stop = ctx.internal_stop;
        self.helper_stop = ctx.helper_stop;
        self.start_time = ctx.start_time;
        self.time_limit = ctx.time_limit;
        self.emergency = ctx.emergency;
        self.ponder = ctx.ponder;
        self.node_limit = ctx.node_limit;
        self.global_nodes = ctx.global_nodes;
        self.local_nodes = 0;
        self.flushed_nodes = 0;
        self.check_interval = compute_check_interval(ctx.time_limit, ctx.node_limit);
        self.seldepth = 0;
        self.aborted = false;
        self.allow_time_abort = false;
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        tt: Arc<TranspositionTable>,
        evaluator: Evaluator,
        root_pos: &shakmaty::Chess,
        history: &[u64],
        root_hash: u64,
        corr_hist: Box<CorrectionHistory>,
        external_stop: Arc<AtomicBool>,
        internal_stop: Arc<AtomicBool>,
        helper_stop: Arc<AtomicBool>,
        is_main: bool,
        start_time: Instant,
        time_limit: Option<Duration>,
        emergency: bool,
        ponder: Option<Arc<PonderControl>>,
        node_limit: Option<u64>,
        global_nodes: Arc<AtomicU64>,
    ) -> Self {
        let mut hash_stack = Vec::with_capacity(history.len() + MAX_PLY + 2);
        hash_stack.extend_from_slice(history);
        if hash_stack.last().copied() != Some(root_hash) {
            hash_stack.push(root_hash);
        }
        // Index of the root position in `hash_stack`.
        let root_history_len = hash_stack.len() - 1;

        let check_interval = compute_check_interval(time_limit, node_limit);
        let root_fast = FastPos::from_chess(root_pos);
        let (nnue_stack, margin_scale) = match evaluator.backend() {
            EvalKind::Nnue => (Some(AccumulatorStack::new_fast(&root_fast)), 2),
            EvalKind::Material => (None, 1),
        };

        let mut plies_from_null = [0usize; MAX_PLY + 2];
        plies_from_null[0] = root_history_len;

        Self {
            tt,
            evaluator,
            nnue_stack,
            margin_scale,
            killers: KillerMoves::new(),
            countermoves: CounterMoveTable::new(),
            history: HistoryTable::new(),
            cont_history: ContHistory::new(),
            capture_history: CaptureHistory::new(),
            corr_hist,
            move_bufs: (0..MAX_PLY + 2)
                .map(|_| PlyMoveBuf::new())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            pv: PvTable::new(),
            root_move_nodes: Box::new([0; ROOT_MOVE_NODE_SLOTS]),
            eval_stack: [EVAL_NONE; MAX_PLY + 2],
            move_stack: [None; MAX_PLY + 2],
            excluded_moves: [PackedMove::NONE; MAX_PLY + 2],
            double_exts: [0; MAX_PLY + 2],
            root_depth: 0,
            plies_from_null,
            hash_stack,
            root_history_len,
            external_stop,
            internal_stop,
            helper_stop,
            is_main,
            start_time,
            time_limit,
            emergency,
            ponder,
            node_limit,
            global_nodes,
            local_nodes: 0,
            flushed_nodes: 0,
            check_interval,
            seldepth: 0,
            aborted: false,
            allow_time_abort: false,
            tables_warm: true,
        }
    }

    #[inline]
    fn evaluate_raw(&mut self, pos: &FastPos) -> i32 {
        if let Some(ref mut stack) = self.nnue_stack {
            stack.evaluate_raw_fast(pos)
        } else {
            self.evaluator.evaluate_raw_fast(pos)
        }
    }

    #[inline]
    fn apply_correction(&self, raw_eval: i32, pos: &FastPos, keys: CorrKeys) -> i32 {
        let corr = adjust_endgame_fast(
            pos,
            self.corr_hist
                .correction_with_keys(pos.turn(), keys, self.margin_scale),
        );
        let corrected = (raw_eval + corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1);
        apply_rule50_dampening(corrected, pos.halfmoves())
    }

    #[inline]
    fn evaluate_current(&mut self, pos: &FastPos) -> i32 {
        let raw = self.evaluate_raw(pos);
        let keys = pos.corr_keys();
        self.apply_correction(raw, pos, keys)
    }

    #[inline]
    fn push_nnue_move(&mut self, prev_pos: &FastPos, mv: FastMove) {
        if let Some(ref mut stack) = self.nnue_stack {
            stack.push_move_fast(prev_pos, mv);
        }
    }

    #[inline]
    fn push_nnue_null(&mut self) {
        if let Some(ref mut stack) = self.nnue_stack {
            stack.push_null();
        }
    }

    #[inline]
    fn pop_nnue(&mut self) {
        if let Some(ref mut stack) = self.nnue_stack {
            stack.pop();
        }
    }

    #[inline]
    fn prev_move(&self, ply: usize, back: usize) -> Option<PrevMove> {
        if ply >= back {
            self.move_stack[ply - back]
        } else {
            None
        }
    }

    #[inline]
    fn quiet_history_score(
        &self,
        side: Color,
        mv: FastMove,
        moved_role: Role,
        prev1: Option<PrevMove>,
        prev2: Option<PrevMove>,
        prev4: Option<PrevMove>,
    ) -> i32 {
        self.history.get_fast(side, mv)
            + self.cont_history.get_fast(side, prev1, moved_role, mv.to())
            + self.cont_history.get_fast(side, prev2, moved_role, mv.to())
            + self.cont_history.get_fast(side, prev4, moved_role, mv.to())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn update_quiet_history(
        &mut self,
        side: Color,
        mv: FastMove,
        moved_role: Role,
        prev1: Option<PrevMove>,
        prev2: Option<PrevMove>,
        prev4: Option<PrevMove>,
        delta: i32,
    ) {
        self.history.update_fast(side, mv, delta);
        self.cont_history
            .update_fast(side, prev1, moved_role, mv.to(), delta);
        self.cont_history
            .update_fast(side, prev2, moved_role, mv.to(), delta);
        self.cont_history
            .update_fast(side, prev4, moved_role, mv.to(), delta);
    }

    /// Flush any uncounted local nodes into the shared atomic counter.
    pub(super) fn flush_nodes(&mut self) {
        let delta = self.local_nodes - self.flushed_nodes;
        if delta > 0 {
            self.global_nodes.fetch_add(delta, Ordering::Relaxed);
            self.flushed_nodes = self.local_nodes;
        }
    }

    /// Current total nodes across all threads including this worker's unflushed count.
    #[must_use]
    pub(super) fn total_nodes(&self) -> u64 {
        self.global_nodes.load(Ordering::Relaxed) + (self.local_nodes - self.flushed_nodes)
    }

    /// Cumulative nodes searched by this worker under root move `mv` during the current search.
    #[inline]
    #[must_use]
    pub(super) fn root_move_nodes(&self, mv: FastMove) -> u64 {
        self.root_move_nodes[root_move_index(mv)]
    }

    /// Elapsed time against the active search clock.
    ///
    /// While pondering (`ponder` is `Some` and not yet hit), returns `None` so
    /// time limits remain suspended. Once `ponderhit` arrives, returns time
    /// elapsed since the hit instant. For normal searches, returns time elapsed
    /// since `start_time`.
    #[inline]
    pub(super) fn clock_elapsed(&self) -> Option<Duration> {
        match &self.ponder {
            Some(ctrl) => ctrl.hit_time().map(|t| t.elapsed()),
            None => Some(self.start_time.elapsed()),
        }
    }

    /// Poll external/internal stop flags, node cap, and hard time budget.
    pub(super) fn poll_limits(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.external_stop.load(Ordering::Relaxed)
            || self.internal_stop.load(Ordering::Relaxed)
            || (!self.is_main && self.helper_stop.load(Ordering::Relaxed))
        {
            self.aborted = true;
            return true;
        }
        if let Some(limit) = self.node_limit
            && self.total_nodes() >= limit
        {
            self.aborted = true;
            self.internal_stop.store(true, Ordering::Relaxed);
            self.helper_stop.store(true, Ordering::Relaxed);
            return true;
        }
        if self.allow_time_abort
            && let Some(elapsed) = self.clock_elapsed()
            && (self.emergency || self.time_limit.is_some_and(|limit| elapsed >= limit))
        {
            self.aborted = true;
            if self.is_main {
                self.internal_stop.store(true, Ordering::Relaxed);
                self.helper_stop.store(true, Ordering::Relaxed);
            }
            return true;
        }
        false
    }

    #[inline]
    fn tick_node(&mut self) -> bool {
        self.local_nodes += 1;
        if self.local_nodes - self.flushed_nodes >= self.check_interval {
            self.flush_nodes();
            return self.poll_limits();
        }
        self.aborted
    }

    /// Check repetition draw at `ply > 0`:
    /// - 2-fold repetition within the current search tree -> draw.
    /// - 3-fold repetition counting prior game history -> draw.
    ///
    /// Never scans across a null move (`plies_from_null` cap) so null moves
    /// cannot shift side-to-move parity or create false repetitions.
    fn is_repetition(&self, hash: u64, halfmoves: u32, plies_from_null: usize) -> bool {
        let len = self.hash_stack.len();
        let max_back = (halfmoves as usize).min(plies_from_null);
        if len < 3 || max_back < 2 {
            return false;
        }
        let earliest = (len - 1).saturating_sub(max_back);
        let mut idx = len - 3;
        let mut prior_hits = 0u32;

        while idx >= earliest {
            if self.hash_stack[idx] == hash {
                if idx >= self.root_history_len {
                    return true;
                }
                prior_hits += 1;
                if prior_hits >= 2 {
                    return true;
                }
            }
            if idx < 2 {
                break;
            }
            idx -= 2;
        }
        false
    }

    /// Search root moves with alpha-beta `window`, skipping `excluded`.
    pub(super) fn search_root(
        &mut self,
        pos: &mut FastPos,
        root_moves: &[FastMove],
        excluded: &[FastMove],
        depth: i32,
        window: Window,
        preferred_move: Option<FastMove>,
    ) -> RootOutcome {
        let mut alpha = window.alpha;
        let beta = window.beta;
        self.pv.clear_ply(0);
        self.killers.clear_ply(1);
        self.move_stack[0] = None;
        self.plies_from_null[0] = self.root_history_len;
        self.double_exts[0] = 0;
        self.root_depth = depth;
        if self.poll_limits() {
            return RootOutcome {
                best_move: None,
                score: 0,
                pv: Vec::new(),
            };
        }

        let root_hash = self.hash_stack[self.root_history_len];
        debug_assert_eq!(root_hash, pos.hash());
        let tt_entry = self.tt.probe(root_hash);
        let tt_move = preferred_move
            .map(FastMove::to_packed)
            .or_else(|| tt_entry.map(|e| e.best_move))
            .unwrap_or(PackedMove::NONE);

        let mut legals = FastMoveList::new();
        for &mv in root_moves {
            if !excluded.contains(&mv) {
                legals.push(mv);
            }
        }
        if legals.is_empty() {
            return RootOutcome {
                best_move: None,
                score: DRAW_SCORE,
                pv: Vec::new(),
            };
        }

        let in_check = pos.is_check();
        let (root_unscaled_eval, root_static_eval, root_corr_keys) = if in_check {
            (EVAL_NONE, EVAL_NONE, None)
        } else {
            let unscaled = if let Some(cached) = tt_entry.and_then(|e| e.static_eval) {
                i32::from(cached)
            } else {
                self.evaluate_raw(pos)
            };
            let keys = pos.corr_keys();
            let static_eval = self.apply_correction(unscaled, pos, keys);
            (unscaled, static_eval, Some(keys))
        };
        self.eval_stack[0] = root_static_eval;

        let mut scores = [0i32; MAX_MOVES];
        score_moves_fast(
            pos,
            &legals,
            &mut scores,
            tt_move,
            0,
            &self.killers,
            PackedMove::NONE,
            &self.history,
            &self.cont_history,
            None,
            None,
            None,
            &self.capture_history,
        );

        let alpha0 = alpha;
        let side = pos.turn();
        let mut best_score = -INFINITY;
        let mut best_move: Option<FastMove> = None;

        let count = legals.len().min(MAX_MOVES);
        for i in 0..count {
            if i > 0 && self.poll_limits() {
                return RootOutcome {
                    best_move: None,
                    score: 0,
                    pv: Vec::new(),
                };
            }
            pick_next_move_fast(&mut legals, &mut scores, i);
            let mv = legals[i];
            let packed = mv.to_packed();
            let is_quiet = mv.is_quiet();
            let moved_role = pos.moved_role(mv);

            let gives_check = pos.gives_check(mv);
            self.move_stack[0] = Some(prev_move_of(side, mv, moved_role));
            self.plies_from_null[1] = self.plies_from_null[0] + 1;
            self.double_exts[1] = 0;
            self.push_nnue_move(pos, mv);
            pos.make_move_with_check(mv, gives_check);
            let child_hash = pos.hash();
            self.tt.prefetch(child_hash);
            self.hash_stack.push(child_hash);

            let nodes_before = self.local_nodes;
            let score = if i == 0 {
                -self.negamax(pos, depth - 1, -beta, -alpha, 1, true, true, gives_check)
            } else {
                let reduction = if depth >= 3 && i >= 3 && is_quiet && !in_check && !gives_check {
                    let mut r = LMR_TABLE[(depth as usize).min(63)][i.min(63)];
                    let hist = self.history.get_fast(side, mv);
                    r -= (hist / 4096).clamp(-2, 2);
                    r.clamp(0, depth - 2)
                } else {
                    0
                };
                let reduced_depth = if reduction > 0 {
                    (depth - 1 - reduction).max(1)
                } else {
                    depth - 1
                };
                let mut s = -self.negamax(
                    pos,
                    reduced_depth,
                    -alpha - 1,
                    -alpha,
                    1,
                    false,
                    true,
                    gives_check,
                );
                if !self.aborted && reduction > 0 && s > alpha {
                    s = -self.negamax(
                        pos,
                        depth - 1,
                        -alpha - 1,
                        -alpha,
                        1,
                        false,
                        true,
                        gives_check,
                    );
                }
                if !self.aborted && s > alpha {
                    s = -self.negamax(pos, depth - 1, -beta, -alpha, 1, true, true, gives_check);
                }
                s
            };
            if self.is_main && excluded.is_empty() {
                self.root_move_nodes[root_move_index(mv)] +=
                    self.local_nodes.saturating_sub(nodes_before);
            }

            pos.unmake_move(mv);
            self.pop_nnue();
            self.hash_stack.pop();

            if self.aborted {
                return RootOutcome {
                    best_move: None,
                    score: 0,
                    pv: Vec::new(),
                };
            }

            if score > best_score {
                best_score = score;
                best_move = Some(mv);
            }

            if score > alpha {
                alpha = score;
                self.pv.update(0, packed);
            }

            if alpha >= beta {
                break;
            }
        }

        // Only write root TT when searching the full root set (not an excluded MultiPV pass)
        // and safely below the 50-move cliff.
        if excluded.is_empty()
            && pos.halfmoves() < 80
            && let Some(bm) = best_move
        {
            let flag = if best_score >= beta {
                TTFlag::LowerBound
            } else if best_score <= alpha0 {
                TTFlag::UpperBound
            } else {
                TTFlag::Exact
            };
            if let Some(keys) = root_corr_keys
                && best_score.abs() < MATE_THRESHOLD
                && (flag == TTFlag::UpperBound || bm.is_quiet())
                && should_update_corr(flag, best_score, root_static_eval)
            {
                self.corr_hist.update_with_keys(
                    side,
                    keys,
                    depth,
                    best_score - root_static_eval,
                    self.margin_scale,
                );
            }
            let store_move = if flag == TTFlag::UpperBound {
                PackedMove::NONE
            } else {
                bm.to_packed()
            };
            self.tt.store(
                root_hash,
                store_move,
                depth.clamp(0, i32::from(i8::MAX)) as i8,
                score_to_tt(best_score, 0),
                eval_to_tt(root_unscaled_eval),
                flag,
            );
        }

        RootOutcome {
            best_move,
            score: best_score,
            pv: self.pv.root_pv(pos),
        }
    }

    /// Fast final-depth candidate collector for `Randomness > 0`.
    ///
    /// Reuses the warm transposition table from the completed iterative deepening
    /// search: tests each alternative root move with a fast null-window scout at
    /// `best_score - randomness` and only performs a full-window PV re-search for
    /// moves that actually clear the threshold.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_random_candidates(
        &mut self,
        pos: &mut FastPos,
        root_moves: &[FastMove],
        depth: i32,
        best_move: FastMove,
        best_score: i32,
        best_pv: Vec<Move>,
        randomness: u32,
    ) -> Vec<RootCandidate> {
        let mut candidates = Vec::with_capacity(root_moves.len().min(8));
        candidates.push(RootCandidate {
            mv: best_move,
            score: best_score,
            pv: best_pv,
        });

        let window = randomness as i32;
        let side = pos.turn();
        self.move_stack[0] = None;
        self.plies_from_null[0] = self.root_history_len;
        self.double_exts[0] = 0;
        self.root_depth = depth;
        self.eval_stack[0] = if pos.is_check() {
            EVAL_NONE
        } else {
            self.evaluate_current(pos)
        };

        let mut max_score = best_score;

        for &mv in root_moves {
            if mv == best_move {
                continue;
            }
            if self.poll_limits() {
                break;
            }

            let threshold = max_score.saturating_sub(window).max(-INFINITY + 1);

            let gives_check = pos.gives_check(mv);
            let moved_role = pos.moved_role(mv);
            self.move_stack[0] = Some(prev_move_of(side, mv, moved_role));
            self.plies_from_null[1] = self.plies_from_null[0] + 1;
            self.double_exts[1] = 0;
            self.push_nnue_move(pos, mv);
            pos.make_move_with_check(mv, gives_check);
            let child_hash = pos.hash();
            self.tt.prefetch(child_hash);
            self.hash_stack.push(child_hash);

            // Fast null-window scout: checks whether `score(mv) >= threshold`.
            let scout = -self.negamax(
                pos,
                depth - 1,
                -threshold,
                -threshold + 1,
                1,
                false,
                true,
                gives_check,
            );

            let exact = if !self.aborted && scout >= threshold {
                self.pv.clear_ply(1);
                let s = -self.negamax(
                    pos,
                    depth - 1,
                    -INFINITY,
                    -threshold + 1,
                    1,
                    true,
                    true,
                    gives_check,
                );
                Some(s)
            } else {
                None
            };

            pos.unmake_move(mv);
            self.pop_nnue();
            self.hash_stack.pop();

            if self.aborted {
                break;
            }

            if let Some(score) = exact
                && score >= threshold
            {
                if score > max_score {
                    max_score = score;
                }
                self.pv.update(0, mv.to_packed());
                candidates.push(RootCandidate {
                    mv,
                    score,
                    pv: self.pv.root_pv(pos),
                });
            }
        }

        let final_threshold = max_score.saturating_sub(window);
        candidates.retain(|c| c.score >= final_threshold);
        candidates.sort_by_key(|a| std::cmp::Reverse(a.score));
        candidates
    }

    /// Core alpha-beta negamax with TT, check extension, RFP, razoring, NMP,
    /// ProbCut, IIR, staged TT move, LMP, futility pruning, SEE pruning, PVS,
    /// and logarithmic LMR.
    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &mut FastPos,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        is_pv: bool,
        allow_null: bool,
        in_check: bool,
    ) -> i32 {
        if self.tick_node() {
            return 0;
        }
        if ply as u32 > self.seldepth {
            self.seldepth = ply as u32;
        }
        self.pv.clear_ply(ply);
        self.killers.clear_ply(ply + 1);

        let hash = pos.hash();
        debug_assert_eq!(hash, self.hash_stack[self.hash_stack.len() - 1]);
        debug_assert_eq!(in_check, pos.is_check());

        // Draw detection and mate-distance pruning at interior nodes.
        if ply > 0 {
            if pos.is_insufficient_material()
                || self.is_repetition(hash, pos.halfmoves(), self.plies_from_null[ply])
            {
                return DRAW_SCORE;
            }
            if pos.halfmoves() >= 100 && (!in_check || pos.has_legal_moves()) {
                return DRAW_SCORE;
            }

            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        if ply >= MAX_PLY {
            return self.evaluate_current(pos);
        }

        let excluded_move = self.excluded_moves[ply];
        let in_excluded = !excluded_move.is_none();

        if in_check && !in_excluded && ply + 1 < MAX_PLY {
            depth += 1;
        }

        // Single TT probe per node (skipped during singular verification searches).
        let tt_entry = if in_excluded {
            None
        } else {
            self.tt.probe(hash)
        };
        let tt_move = tt_entry.map_or(PackedMove::NONE, |e| e.best_move);

        if depth <= 0 {
            return self
                .quiescence_inner(pos, alpha, beta, ply, is_pv, hash, in_check, tt_entry, None);
        }

        let allow_tt_score = !in_excluded && pos.halfmoves() < 80;
        if !is_pv
            && ply > 0
            && allow_tt_score
            && let Some(entry) = tt_entry
            && i32::from(entry.depth) >= depth
        {
            let tt_score = score_from_tt(entry.score, ply);
            match entry.flag {
                TTFlag::Exact => return tt_score,
                TTFlag::LowerBound if tt_score >= beta => return tt_score,
                TTFlag::UpperBound if tt_score <= alpha => return tt_score,
                _ => {}
            }
        }

        // Static evaluation (from TT cache when available; TT stores raw, un-corrected,
        // rule-50-unscaled eval so correction history and rule-50 dampening are always
        // applied post-TT), eval stack, and `improving`.
        let (unscaled_static_eval, raw_static_eval, eval, improving, corr_keys) = if in_check {
            self.eval_stack[ply] = EVAL_NONE;
            (EVAL_NONE, EVAL_NONE, EVAL_NONE, false, None)
        } else {
            let unscaled = if let Some(cached) = tt_entry.and_then(|e| e.static_eval) {
                i32::from(cached)
            } else {
                self.evaluate_raw(pos)
            };
            let keys = pos.corr_keys();
            let raw = self.apply_correction(unscaled, pos, keys);
            self.eval_stack[ply] = raw;

            let mut adjusted = raw;
            if allow_tt_score && let Some(entry) = tt_entry {
                let tt_score = score_from_tt(entry.score, ply);
                if tt_score.abs() < MATE_THRESHOLD {
                    let refine = match entry.flag {
                        TTFlag::Exact => true,
                        TTFlag::LowerBound => tt_score > adjusted,
                        TTFlag::UpperBound => tt_score < adjusted,
                    };
                    if refine {
                        adjusted = tt_score;
                    }
                }
            }

            let imp = if ply >= 2 && self.eval_stack[ply - 2] != EVAL_NONE {
                raw > self.eval_stack[ply - 2]
            } else if ply >= 4 && self.eval_stack[ply - 4] != EVAL_NONE {
                raw > self.eval_stack[ply - 4]
            } else {
                false
            };

            (unscaled, raw, adjusted, imp, Some(keys))
        };

        // Guard shallow static pruning in low-piece endgames so stalemate nodes are never
        // pruned before legal move generation detects `legals.is_empty()`.
        let stalemate_risk = !in_check && (pos.us().count() <= 3 || pos.piece_count() <= 6);

        // Reverse Futility Pruning (RFP): static eval far above beta at shallow non-PV nodes.
        if !is_pv
            && !in_check
            && !in_excluded
            && !stalemate_risk
            && depth <= 7
            && beta.abs() < MATE_THRESHOLD
            && eval.abs() < MATE_THRESHOLD
        {
            let rfp_margin = (95 * depth - if improving { 45 } else { 0 }) * self.margin_scale;
            if eval - rfp_margin >= beta {
                return eval;
            }
        }

        // Razoring: static eval far below alpha at depth <= 2 -> verify with qsearch.
        if !is_pv
            && !in_check
            && !in_excluded
            && !stalemate_risk
            && depth <= 2
            && alpha.abs() < MATE_THRESHOLD
        {
            let razor_margin = (150 + 175 * depth) * self.margin_scale;
            if eval + razor_margin <= alpha {
                let qscore = self.quiescence_inner(
                    pos,
                    alpha,
                    beta,
                    ply,
                    false,
                    hash,
                    false,
                    tt_entry,
                    Some((unscaled_static_eval, raw_static_eval)),
                );
                if self.aborted {
                    return 0;
                }
                if qscore <= alpha {
                    return qscore;
                }
            }
        }

        // Null-move pruning (O(1) make/unmake null move — zero Setup::validate()!).
        if !is_pv
            && !in_check
            && !in_excluded
            && allow_null
            && depth >= 3
            && ply > 0
            && beta.abs() < MATE_THRESHOLD
            && eval >= beta
            && pos.has_non_pawn_material()
        {
            let reduction = 3 + depth / 4 + ((eval - beta) / (200 * self.margin_scale)).clamp(0, 3);
            let null_depth = (depth - 1 - reduction).max(0);
            pos.make_null_move();
            let null_hash = pos.hash();
            self.tt.prefetch(null_hash);
            self.hash_stack.push(null_hash);
            self.move_stack[ply] = None;
            self.plies_from_null[ply + 1] = 0;
            self.double_exts[ply + 1] = self.double_exts[ply];
            self.push_nnue_null();

            let null_score = -self.negamax(
                pos,
                null_depth,
                -beta,
                -beta + 1,
                ply + 1,
                false,
                false,
                false,
            );

            pos.unmake_null_move();
            self.pop_nnue();
            self.hash_stack.pop();

            if self.aborted {
                return 0;
            }
            if null_score >= beta {
                return if null_score >= MATE_THRESHOLD {
                    beta
                } else {
                    null_score
                };
            }
        }

        // ProbCut: if a capture or queen promotion scores well above beta at reduced depth,
        // prune early. Runs before Stage-2 MovePicker initializes, so `self.move_bufs[ply]`
        // has zero aliasing with Stage 2 or child plies (`ply + 1`).
        if !is_pv && !in_check && !in_excluded && depth >= 5 && beta.abs() < MATE_THRESHOLD - 256 {
            let pc_margin = (100 - if improving { 20 } else { 0 }) * self.margin_scale;
            let pc_beta = (beta + pc_margin).min(MATE_THRESHOLD - 256);
            let pc_depth = depth - 4;
            let tt_blocks_probcut = allow_tt_score
                && tt_entry.is_some_and(|e| {
                    i32::from(e.depth) >= depth - 3 && score_from_tt(e.score, ply) < pc_beta
                });

            if !tt_blocks_probcut {
                let pc_side = pos.turn();
                let see_threshold = ((pc_beta - raw_static_eval) / self.margin_scale).max(1);
                let n_pc_moves = {
                    let buf = &mut self.move_bufs[ply];
                    pos.generate_legal_captures_and_qpromos(&mut buf.moves);
                    let raw_len = buf.moves.len().min(MAX_MOVES);
                    let mv_slice = buf.moves.as_mut_slice();
                    let mut n = 0usize;
                    for read in 0..raw_len {
                        let mv = mv_slice[read];
                        if !see_ge_fast(pos, mv, see_threshold) {
                            continue;
                        }
                        mv_slice[n] = mv;
                        buf.scores[n] = score_tactical_move_fast(
                            pos,
                            mv,
                            pc_side,
                            tt_move,
                            &self.capture_history,
                        );
                        n += 1;
                    }
                    buf.moves.truncate(n);
                    n
                };

                for i in 0..n_pc_moves {
                    let mv = {
                        let buf = &mut self.move_bufs[ply];
                        pick_next_move_fast(&mut buf.moves, &mut buf.scores, i);
                        buf.moves[i]
                    };

                    let gives_check = pos.gives_check(mv);
                    let moved_role = pos.moved_role(mv);
                    self.move_stack[ply] = Some(prev_move_of(pc_side, mv, moved_role));
                    self.plies_from_null[ply + 1] = self.plies_from_null[ply] + 1;
                    self.double_exts[ply + 1] = self.double_exts[ply];
                    self.push_nnue_move(pos, mv);
                    pos.make_move_with_check(mv, gives_check);
                    let child_hash = pos.hash();
                    self.tt.prefetch(child_hash);
                    self.hash_stack.push(child_hash);

                    // Stage A: verify with quiescence search before spending a reduced search.
                    let mut score = -self.quiescence(
                        pos,
                        -pc_beta,
                        -pc_beta + 1,
                        ply + 1,
                        false,
                        child_hash,
                        gives_check,
                    );

                    // Stage B: confirm with reduced-depth negamax if quiescence beat pc_beta.
                    if !self.aborted && score >= pc_beta {
                        score = -self.negamax(
                            pos,
                            pc_depth,
                            -pc_beta,
                            -pc_beta + 1,
                            ply + 1,
                            false,
                            true,
                            gives_check,
                        );
                    }

                    pos.unmake_move(mv);
                    self.pop_nnue();
                    self.hash_stack.pop();

                    if self.aborted {
                        return 0;
                    }

                    if score >= pc_beta {
                        if allow_tt_score {
                            self.tt.store(
                                hash,
                                mv.to_packed(),
                                (depth - 3).clamp(0, i32::from(i8::MAX)) as i8,
                                score_to_tt(score, ply),
                                eval_to_tt(unscaled_static_eval),
                                TTFlag::LowerBound,
                            );
                        }
                        return score;
                    }
                }
            }
        }

        // Internal Iterative Reductions (IIR): reduce depth when no TT move is available.
        if !in_excluded && depth >= 4 && tt_move.is_none() {
            depth -= 1;
        }

        let alpha0 = alpha;
        let side = pos.turn();
        let prev1 = self.prev_move(ply, 1);
        let prev2 = self.prev_move(ply, 2);
        let prev4 = self.prev_move(ply, 4);
        debug_assert!(prev4.is_none_or(|(c, _, _)| c == side));
        let countermove = prev1.map_or(PackedMove::NONE, |(c, r, sq)| {
            self.countermoves.get(c, r, sq)
        });

        let mut best_score = -INFINITY;
        let mut best_move = PackedMove::NONE;
        let mut best_move_is_quiet = true;
        let mut moves_searched = 0usize;
        let mut quiet_searched = 0usize;

        // Stage 1: Try the TT move first (avoiding legal move gen + scoring on TT cutoffs).
        let searched_tt_mv = if in_excluded {
            None
        } else {
            pos.decode_packed_move(tt_move)
        };
        if let Some(mv) = searched_tt_mv {
            let is_quiet = mv.is_quiet();
            let packed = mv.to_packed();

            // Singular Extensions (+ Double Extensions, Multi-Cut & Negative Extensions)
            // on the Stage-1 TT move.
            let mut extension = 0i32;
            let mut added_double_ext = 0u8;
            if !in_check
                && !in_excluded
                && ply > 0
                && ply + 1 < MAX_PLY
                && depth >= 8
                && allow_tt_score
                && let Some(entry) = tt_entry
                && i32::from(entry.depth) >= depth - 3
                && entry.flag != TTFlag::UpperBound
            {
                let tt_score = score_from_tt(entry.score, ply);
                if tt_score.abs() < MATE_THRESHOLD - 512 {
                    let s_beta = (tt_score - 2 * depth).max(-MATE_THRESHOLD + 256);
                    let s_depth = (depth - 1) / 2;

                    let saved_eval = self.eval_stack[ply];
                    self.excluded_moves[ply] = packed;
                    let s_score =
                        self.negamax(pos, s_depth, s_beta - 1, s_beta, ply, false, true, in_check);
                    self.excluded_moves[ply] = PackedMove::NONE;
                    self.eval_stack[ply] = saved_eval;
                    self.pv.clear_ply(ply);
                    self.killers.clear_ply(ply + 1);

                    if self.aborted {
                        return 0;
                    }

                    let max_ext_ply = (self.root_depth.max(1) as usize).saturating_mul(2);
                    if s_score < s_beta {
                        if ply < max_ext_ply {
                            if !is_pv && s_score < s_beta - 25 && self.double_exts[ply] < 6 {
                                extension = 2;
                                added_double_ext = 1;
                            } else {
                                extension = 1;
                            }
                        }
                    } else if s_beta >= beta {
                        // Multi-Cut: an alternative move also beats beta.
                        return s_beta;
                    } else if tt_score >= beta || tt_score <= alpha {
                        // Negative extension: TT move is not singular at a clear fail-high or fail-low.
                        extension = -1;
                    }
                }
            }

            let new_depth = (depth - 1 + extension).max(0);
            let gives_check = pos.gives_check(mv);
            let moved_role = pos.moved_role(mv);
            self.move_stack[ply] = Some(prev_move_of(side, mv, moved_role));
            self.plies_from_null[ply + 1] = self.plies_from_null[ply] + 1;
            self.double_exts[ply + 1] = self.double_exts[ply] + added_double_ext;
            self.push_nnue_move(pos, mv);
            pos.make_move_with_check(mv, gives_check);
            let child_hash = pos.hash();
            self.tt.prefetch(child_hash);
            self.hash_stack.push(child_hash);

            let score = -self.negamax(
                pos,
                new_depth,
                -beta,
                -alpha,
                ply + 1,
                is_pv,
                true,
                gives_check,
            );

            pos.unmake_move(mv);
            self.pop_nnue();
            self.hash_stack.pop();

            if self.aborted {
                return 0;
            }

            moves_searched = 1;
            if is_quiet {
                quiet_searched = 1;
            }
            best_score = score;
            best_move = packed;
            best_move_is_quiet = is_quiet;

            if score > alpha {
                alpha = score;
                if is_pv {
                    self.pv.update(ply, packed);
                }
            }

            if alpha >= beta {
                if !in_check {
                    let bonus = history_bonus(depth);
                    if is_quiet {
                        self.killers.add(packed, ply);
                        self.update_quiet_history(side, mv, moved_role, prev1, prev2, prev4, bonus);
                        if let Some((pc, pr, psq)) = prev1 {
                            self.countermoves.set(pc, pr, psq, packed);
                        }
                    } else if let Some(victim) = pos.captured_role(mv) {
                        self.capture_history
                            .update_fast(side, moved_role, mv.to(), victim, bonus);
                    }
                }
                if allow_tt_score {
                    if let Some(keys) = corr_keys
                        && is_quiet
                        && best_score.abs() < MATE_THRESHOLD
                        && best_score > raw_static_eval
                    {
                        self.corr_hist.update_with_keys(
                            side,
                            keys,
                            depth,
                            best_score - raw_static_eval,
                            self.margin_scale,
                        );
                    }
                    self.tt.store(
                        hash,
                        best_move,
                        depth.clamp(0, i32::from(i8::MAX)) as i8,
                        score_to_tt(best_score, ply),
                        eval_to_tt(unscaled_static_eval),
                        TTFlag::LowerBound,
                    );
                }
                return best_score;
            }
        }

        // Stage 2: Staged MovePicker (good captures -> killers/countermove -> quiets -> bad captures).
        let mut picker = MovePicker::new(
            searched_tt_mv,
            excluded_move,
            self.killers.pair(ply),
            countermove,
            in_check,
        );

        let mut quiet_count = 0usize;
        let mut capture_count = 0usize;
        let mut pruned_any = false;

        while let Some(picked) = picker.next(
            pos,
            &mut self.move_bufs[ply],
            &self.history,
            &self.cont_history,
            prev1,
            prev2,
            prev4,
            &self.capture_history,
        ) {
            let mv = picked.mv;
            let is_quiet = mv.is_quiet();
            let packed = mv.to_packed();
            let gives_check = pos.gives_check(mv);

            // Pre-play move-loop pruning (LMP, futility pruning, SEE pruning) for non-PV,
            // non-checking moves so pruned moves skip make/unmake and NNUE push/pop.
            if !is_pv
                && !in_check
                && moves_searched > 0
                && best_score > -MATE_THRESHOLD
                && !gives_check
            {
                if is_quiet {
                    // Late Move Pruning (LMP).
                    if depth <= 5 {
                        let lmp_limit = if improving {
                            ((3 + depth * depth) * 3 / 2) as usize
                        } else {
                            (3 + depth * depth) as usize
                        };
                        if quiet_searched >= lmp_limit {
                            pruned_any = true;
                            continue;
                        }
                    }

                    // Futility Pruning (uses TT-refined eval, consistent with RFP/Razoring/NMP).
                    // Calibrated directly in NNUE v2 internal units (EVAL_SCALE = 400, ~180-208/pawn)
                    // without `margin_scale = 2` inflation; also fits `EvalKind::Material` centipawns.
                    if depth <= 6 && alpha.abs() < MATE_THRESHOLD {
                        let fp_margin = 120 + 110 * depth;
                        if eval + fp_margin <= alpha {
                            pruned_any = true;
                            continue;
                        }
                    }

                    // Quiet SEE Pruning at low depth.
                    if depth <= 5 && !see_ge_fast(pos, mv, -20 * depth * depth) {
                        pruned_any = true;
                        continue;
                    }
                } else if mv.is_capture() && !mv.is_promotion() && depth <= 6 {
                    // Capture SEE Pruning at low depth: good captures already proved SEE >= 0.
                    if picked.is_bad_capture {
                        if !see_ge_fast(pos, mv, -90 * depth) {
                            pruned_any = true;
                            continue;
                        }
                    } else {
                        debug_assert!(see_ge_fast(pos, mv, -90 * depth));
                    }
                }
            }

            let moved_role = pos.moved_role(mv);
            let captured_role = pos.captured_role(mv);
            self.move_stack[ply] = Some(prev_move_of(side, mv, moved_role));
            self.plies_from_null[ply + 1] = self.plies_from_null[ply] + 1;
            self.double_exts[ply + 1] = self.double_exts[ply];
            self.push_nnue_move(pos, mv);
            pos.make_move_with_check(mv, gives_check);
            let child_hash = pos.hash();
            self.tt.prefetch(child_hash);
            self.hash_stack.push(child_hash);

            let score = if moves_searched == 0 {
                -self.negamax(
                    pos,
                    depth - 1,
                    -beta,
                    -alpha,
                    ply + 1,
                    is_pv,
                    true,
                    gives_check,
                )
            } else {
                // Logarithmic LMR for quiet moves and non-promotion captures (excluding checks).
                let reduction = if depth >= 3 && moves_searched >= 2 && !in_check && !gives_check {
                    if is_quiet {
                        let mut r = LMR_TABLE[(depth as usize).min(63)][moves_searched.min(63)];
                        if !is_pv {
                            r += 1;
                        }
                        if !improving {
                            r += 1;
                        }
                        let is_killer_or_counter = self.killers.is_killer(packed, ply)
                            || (!countermove.is_none() && packed == countermove);
                        if is_killer_or_counter {
                            r -= 1;
                        }
                        let total_hist =
                            self.quiet_history_score(side, mv, moved_role, prev1, prev2, prev4);
                        r -= (total_hist / 6144).clamp(-2, 2);
                        r.clamp(0, depth - 2)
                    } else if !is_pv && mv.is_capture() && !mv.is_promotion() {
                        let cap_hist = captured_role.map_or(0, |victim| {
                            self.capture_history
                                .get_fast(side, moved_role, mv.to(), victim)
                        });
                        capture_lmr_reduction(
                            depth,
                            moves_searched,
                            mv,
                            is_pv,
                            in_check,
                            gives_check,
                            improving,
                            picked.is_bad_capture,
                            cap_hist,
                        )
                    } else {
                        0
                    }
                } else {
                    0
                };

                let reduced_depth = if reduction > 0 {
                    (depth - 1 - reduction).max(1)
                } else {
                    depth - 1
                };

                let mut s = -self.negamax(
                    pos,
                    reduced_depth,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    false,
                    true,
                    gives_check,
                );

                // Re-search at full depth with null window if LMR failed high.
                if !self.aborted && reduction > 0 && s > alpha {
                    s = -self.negamax(
                        pos,
                        depth - 1,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        false,
                        true,
                        gives_check,
                    );
                }

                // Re-search with full window at PV nodes if null-window failed high.
                if !self.aborted && is_pv && s > alpha {
                    s = -self.negamax(
                        pos,
                        depth - 1,
                        -beta,
                        -alpha,
                        ply + 1,
                        true,
                        true,
                        gives_check,
                    );
                }
                s
            };

            pos.unmake_move(mv);
            self.pop_nnue();
            self.hash_stack.pop();

            if self.aborted {
                return 0;
            }

            moves_searched += 1;
            if is_quiet {
                quiet_searched += 1;
            }

            if score > best_score {
                best_score = score;
                best_move = packed;
                best_move_is_quiet = is_quiet;
            }

            if score > alpha {
                alpha = score;
                if is_pv {
                    self.pv.update(ply, packed);
                }
            }

            if alpha >= beta {
                if !in_check {
                    let bonus = history_bonus(depth);
                    if is_quiet {
                        self.killers.add(packed, ply);
                        self.update_quiet_history(side, mv, moved_role, prev1, prev2, prev4, bonus);
                        if let Some((pc, pr, psq)) = prev1 {
                            self.countermoves.set(pc, pr, psq, packed);
                        }
                        if let Some(tt_mv) = searched_tt_mv
                            && tt_mv.is_quiet()
                        {
                            self.update_quiet_history(
                                side,
                                tt_mv,
                                pos.moved_role(tt_mv),
                                prev1,
                                prev2,
                                prev4,
                                -bonus,
                            );
                        }
                        for qi in 0..quiet_count {
                            let prev_mv = self.move_bufs[ply].tried_quiets[qi];
                            self.update_quiet_history(
                                side,
                                prev_mv,
                                pos.moved_role(prev_mv),
                                prev1,
                                prev2,
                                prev4,
                                -bonus,
                            );
                        }
                    } else if let Some(victim) = pos.captured_role(mv) {
                        self.capture_history
                            .update_fast(side, moved_role, mv.to(), victim, bonus);
                    }
                    if let Some(tt_mv) = searched_tt_mv
                        && let Some(victim) = pos.captured_role(tt_mv)
                    {
                        self.capture_history.update_fast(
                            side,
                            pos.moved_role(tt_mv),
                            tt_mv.to(),
                            victim,
                            -bonus,
                        );
                    }
                    for ci in 0..capture_count {
                        let prev_mv = self.move_bufs[ply].tried_captures[ci];
                        if let Some(victim) = pos.captured_role(prev_mv) {
                            self.capture_history.update_fast(
                                side,
                                pos.moved_role(prev_mv),
                                prev_mv.to(),
                                victim,
                                -bonus,
                            );
                        }
                    }
                }
                break;
            }

            if is_quiet && quiet_count < MAX_MOVES {
                self.move_bufs[ply].tried_quiets[quiet_count] = mv;
                quiet_count += 1;
            } else if mv.is_capture() && capture_count < MAX_BAD_CAPTURES {
                self.move_bufs[ply].tried_captures[capture_count] = mv;
                capture_count += 1;
            }
        }

        if moves_searched == 0 {
            return if in_excluded {
                alpha0
            } else if in_check {
                -MATE_SCORE + ply as i32
            } else {
                DRAW_SCORE
            };
        }

        let flag = if best_score >= beta {
            TTFlag::LowerBound
        } else if best_score <= alpha0 {
            TTFlag::UpperBound
        } else {
            TTFlag::Exact
        };

        // Heuristic move pruning (LMP/FP/SEE) only justifies failing low at `alpha0`,
        // not an arbitrarily lower fail-soft `best_score`.
        if flag == TTFlag::UpperBound && pruned_any && best_score < alpha0 {
            best_score = alpha0;
        }

        if allow_tt_score {
            if let Some(keys) = corr_keys
                && best_score.abs() < MATE_THRESHOLD
                && (flag == TTFlag::UpperBound || best_move.is_none() || best_move_is_quiet)
                && should_update_corr(flag, best_score, raw_static_eval)
            {
                self.corr_hist.update_with_keys(
                    side,
                    keys,
                    depth,
                    best_score - raw_static_eval,
                    self.margin_scale,
                );
            }
            let store_move = if flag == TTFlag::UpperBound {
                PackedMove::NONE
            } else {
                best_move
            };
            self.tt.store(
                hash,
                store_move,
                depth.clamp(0, i32::from(i8::MAX)) as i8,
                score_to_tt(best_score, ply),
                eval_to_tt(unscaled_static_eval),
                flag,
            );
        }

        best_score
    }

    /// Recursive quiescence entry point (called from inside quiescence after a tactical move).
    #[allow(clippy::too_many_arguments)]
    fn quiescence(
        &mut self,
        pos: &mut FastPos,
        alpha: i32,
        beta: i32,
        ply: usize,
        is_pv: bool,
        hash: u64,
        in_check: bool,
    ) -> i32 {
        if self.tick_node() {
            return 0;
        }
        if ply as u32 > self.seldepth {
            self.seldepth = ply as u32;
        }

        if pos.is_insufficient_material() {
            return DRAW_SCORE;
        }
        debug_assert_eq!(in_check, pos.is_check());
        if pos.halfmoves() >= 100 && (!in_check || pos.has_legal_moves()) {
            return DRAW_SCORE;
        }
        if ply >= MAX_PLY {
            return self.evaluate_current(pos);
        }

        let tt_entry = self.tt.probe(hash);
        self.quiescence_inner(pos, alpha, beta, ply, is_pv, hash, in_check, tt_entry, None)
    }

    /// Core quiescence search sharing already-computed node work with `negamax`
    /// (avoiding duplicate node counts, TT probes, hashes, and check/draw tests).
    #[allow(clippy::too_many_arguments)]
    fn quiescence_inner(
        &mut self,
        pos: &mut FastPos,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        is_pv: bool,
        hash: u64,
        in_check: bool,
        tt_entry: Option<TTEntry>,
        known_eval: Option<(i32, i32)>,
    ) -> i32 {
        let tt_move = tt_entry.map_or(PackedMove::NONE, |e| e.best_move);
        let allow_tt_score = pos.halfmoves() < 80;
        if !is_pv
            && allow_tt_score
            && let Some(entry) = tt_entry
            && entry.depth >= 0
        {
            let tt_score = score_from_tt(entry.score, ply);
            match entry.flag {
                TTFlag::Exact => return tt_score,
                TTFlag::LowerBound if tt_score >= beta => return tt_score,
                TTFlag::UpperBound if tt_score <= alpha => return tt_score,
                _ => {}
            }
        }

        let alpha0 = alpha;
        let mut unscaled_stand_pat = EVAL_NONE;
        let mut stand_pat = EVAL_NONE;
        let mut best_score = -INFINITY;
        let mut low_piece_stalemate_risk = false;

        if !in_check {
            // Fast lone-king stalemate check (~5 ns, zero move list) before stand_pat.
            let own = pos.us().count();
            if own == 1 && pos.is_lone_king_stalemate() {
                return DRAW_SCORE;
            }

            if let Some((unscaled, corrected)) = known_eval {
                unscaled_stand_pat = unscaled;
                stand_pat = corrected;
            } else {
                unscaled_stand_pat = tt_entry
                    .and_then(|e| e.static_eval)
                    .map(i32::from)
                    .unwrap_or_else(|| self.evaluate_raw(pos));
                let keys = pos.corr_keys();
                stand_pat = self.apply_correction(unscaled_stand_pat, pos, keys);
            }

            low_piece_stalemate_risk = (2..=3).contains(&own) && pos.piece_count() <= 6;
            if stand_pat >= beta {
                if low_piece_stalemate_risk && !pos.has_legal_moves() {
                    return DRAW_SCORE;
                }
                return stand_pat;
            }

            best_score = stand_pat;
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        // Fast tactical generation: when not in check and no pawns are on the pre-promotion
        // rank, `generate_captures_not_in_check()` yields the exact set of legal captures
        // directly from bitboards without generating quiet or castling moves.
        let side = pos.turn();
        let n_candidates = {
            let buf = &mut self.move_bufs[ply];
            if low_piece_stalemate_risk {
                pos.generate_legal_moves(&mut buf.moves);
                if buf.moves.is_empty() {
                    return DRAW_SCORE;
                }
            } else if in_check || pos.has_promoting_pawn() {
                pos.generate_legal_moves(&mut buf.moves);
            } else {
                pos.generate_captures_not_in_check(&mut buf.moves);
            }
            if in_check && buf.moves.is_empty() {
                return -MATE_SCORE + ply as i32;
            }

            let raw_len = buf.moves.len().min(MAX_MOVES);
            let mv_slice = buf.moves.as_mut_slice();
            let mut n = 0usize;
            for read in 0..raw_len {
                let mv = mv_slice[read];
                if !in_check && mv.is_quiet() {
                    continue;
                }
                mv_slice[n] = mv;
                buf.scores[n] =
                    score_tactical_move_fast(pos, mv, side, tt_move, &self.capture_history);
                n += 1;
            }
            buf.moves.truncate(n);
            n
        };

        let mut best_move = PackedMove::NONE;
        let (delta_scale, delta_margin) = if self.margin_scale >= 2 {
            (3, 500)
        } else {
            (1, 200)
        };

        for i in 0..n_candidates {
            // Incremental selection sort over tactical candidates.
            let mv = {
                let buf = &mut self.move_bufs[ply];
                let scores = &mut buf.scores[..n_candidates];
                let mut best_idx = i;
                let mut best_score = scores[i];
                for (offset, &s) in scores[i + 1..].iter().enumerate() {
                    if s > best_score {
                        best_score = s;
                        best_idx = i + 1 + offset;
                    }
                }
                if best_idx != i {
                    buf.moves.swap(i, best_idx);
                    scores.swap(i, best_idx);
                }
                buf.moves[i]
            };

            // Pre-play pruning in quiescence: SEE < 0 and delta pruning before make_move.
            if !in_check && !mv.is_promotion() {
                if !see_ge_fast(pos, mv, 0) {
                    continue;
                }
                if alpha.abs() < MATE_THRESHOLD && !pos.gives_direct_check(mv) {
                    let gain = pos.captured_role(mv).map_or(0, piece_value) * delta_scale;
                    if stand_pat + gain + delta_margin < alpha {
                        continue;
                    }
                }
            }

            let gives_check = pos.gives_check(mv);
            self.push_nnue_move(pos, mv);
            pos.make_move_with_check(mv, gives_check);
            let child_hash = pos.hash();
            self.tt.prefetch(child_hash);

            let score =
                -self.quiescence(pos, -beta, -alpha, ply + 1, is_pv, child_hash, gives_check);

            pos.unmake_move(mv);
            self.pop_nnue();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv.to_packed();
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                break;
            }
        }

        let flag = if best_score >= beta {
            TTFlag::LowerBound
        } else if best_score <= alpha0 {
            TTFlag::UpperBound
        } else {
            TTFlag::Exact
        };
        if allow_tt_score {
            let store_move = if flag == TTFlag::UpperBound {
                PackedMove::NONE
            } else {
                best_move
            };
            self.tt.store(
                hash,
                store_move,
                0,
                score_to_tt(best_score, ply),
                eval_to_tt(unscaled_stand_pat),
                flag,
            );
        }

        best_score
    }
}

/// Capture LMR reduction for non-PV, non-checking, non-promotion captures,
/// scaled by `capture_history` (`[-16_384, 16_384]`) and clamped to
/// `0..=(depth - 2)` so the reduced search depth `(depth - 1 - r)` is >= 1.
#[inline]
#[allow(clippy::too_many_arguments)]
fn capture_lmr_reduction(
    depth: i32,
    moves_searched: usize,
    mv: FastMove,
    is_pv: bool,
    in_check: bool,
    gives_check: bool,
    improving: bool,
    is_bad_capture: bool,
    cap_hist: i32,
) -> i32 {
    if depth < 3
        || moves_searched < 2
        || is_pv
        || in_check
        || gives_check
        || !mv.is_capture()
        || mv.is_promotion()
    {
        return 0;
    }
    let base = LMR_TABLE[(depth as usize).min(63)][moves_searched.min(63)];
    let mut r = base / 2 + i32::from(is_bad_capture);
    if !improving {
        r += 1;
    }
    r -= (cap_hist / 4096).clamp(-2, 2);
    r.clamp(0, depth - 2)
}

#[inline]
const fn prev_move_of(side: Color, mv: FastMove, moved_role: Role) -> PrevMove {
    let landed = match mv.promotion_role() {
        Some(promo) => promo,
        None => moved_role,
    };
    (side, landed, mv.to())
}

#[inline]
const fn should_update_corr(flag: TTFlag, best_score: i32, static_eval: i32) -> bool {
    match flag {
        TTFlag::Exact => true,
        TTFlag::LowerBound => best_score > static_eval,
        TTFlag::UpperBound => best_score < static_eval,
    }
}

#[inline]
fn eval_to_tt(eval: i32) -> Option<i16> {
    if eval == EVAL_NONE {
        None
    } else {
        Some(eval.clamp(i32::from(i16::MIN) + 1, i32::from(i16::MAX)) as i16)
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::{Chess, Position, Square};

    use crate::engine::position_hash;

    use super::*;

    #[test]
    fn excluded_search_preserves_tt_stacks_and_handles_single_legal_move() {
        use shakmaty::{CastlingMode, fen::Fen, uci::UciMove};

        // Position where White has a clearly winning capture (Rxd5) plus quiet moves.
        let pos: Chess = "4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut fast_pos = FastPos::from_chess(&pos);
        let pos_hash = fast_pos.hash();
        let rxd5 = "d2d5".parse::<UciMove>().unwrap().to_move(&pos).unwrap();
        let rxd5_packed = PackedMove::from_move(&rxd5);

        let tt = Arc::new(TranspositionTable::new(1));
        // Seed a sentinel TT entry that excluded search MUST NOT probe for cutoffs or overwrite.
        tt.store(pos_hash, rxd5_packed, 9, 1234, Some(50), TTFlag::Exact);

        let stop = Arc::new(AtomicBool::new(false));
        let nodes = Arc::new(AtomicU64::new(0));
        let mut w = SearchWorker::new(
            Arc::clone(&tt),
            Evaluator::new(),
            &pos,
            &[],
            pos_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            nodes,
        );

        w.hash_stack.push(pos_hash);
        w.plies_from_null[1] = 0;
        let eval_before = w.evaluate_raw(&fast_pos);
        let keys_before = fast_pos.corr_keys();
        let stack_len_before = w.hash_stack.len();

        w.excluded_moves[1] = rxd5_packed;
        let in_check = fast_pos.is_check();
        let s_score = w.negamax(&mut fast_pos, 3, -500, -499, 1, false, true, in_check);
        w.excluded_moves[1] = PackedMove::NONE;

        assert_eq!(w.hash_stack.len(), stack_len_before);
        assert_eq!(
            w.evaluate_raw(&fast_pos),
            eval_before,
            "NNUE accumulator must remain intact after excluded search"
        );
        assert_eq!(
            fast_pos.corr_keys(),
            keys_before,
            "FastPos corr_keys must remain intact after excluded search"
        );
        assert!(
            s_score < 0,
            "excluded search without Rxd5 should score below 0, got {s_score}"
        );
        let entry = tt.probe(pos_hash).expect("sentinel TT entry");
        assert_eq!(entry.best_move, rxd5_packed);
        assert_eq!(entry.depth, 9);
        assert_eq!(entry.score, 1234);
        assert_eq!(entry.flag, TTFlag::Exact);

        // Single legal move excluded: must return alpha0 cleanly without panicking.
        let forced: Chess = "7k/4Q3/6K1/8/8/8/8/8 b - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut fast_forced = FastPos::from_chess(&forced);
        let only_mv = forced.legal_moves()[0].clone();
        let forced_hash = fast_forced.hash();
        let mut w2 = SearchWorker::new(
            Arc::new(TranspositionTable::new(1)),
            Evaluator::new(),
            &forced,
            &[],
            forced_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            Arc::new(AtomicU64::new(0)),
        );
        w2.hash_stack.push(forced_hash);
        w2.plies_from_null[1] = 0;
        w2.excluded_moves[1] = PackedMove::from_move(&only_mv);
        let forced_in_check = fast_forced.is_check();
        let only_score = w2.negamax(
            &mut fast_forced,
            3,
            -200,
            -199,
            1,
            false,
            true,
            forced_in_check,
        );
        w2.excluded_moves[1] = PackedMove::NONE;
        assert_eq!(only_score, -200);
    }

    #[test]
    fn repetition_scan_never_crosses_null_move_boundary() {
        let root = Chess::default();
        let root_hash = position_hash(&root);
        let tt = Arc::new(TranspositionTable::new(1));
        let stop = Arc::new(AtomicBool::new(false));
        let nodes = Arc::new(AtomicU64::new(0));

        let mut w = SearchWorker::new(
            tt,
            Evaluator::new(),
            &root,
            &[],
            root_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            nodes,
        );

        // Normal search path: [root_hash, h1, root_hash] -> repetition at plies_from_null = 2.
        w.hash_stack.push(0x1111);
        w.hash_stack.push(root_hash);
        assert!(w.is_repetition(root_hash, 10, 2));

        // After a null move at ply 2 -> hash_stack = [root_hash, h1, root_hash, null_hash].
        // Immediately after null move (plies_from_null = 0): must not trigger repetition.
        let null_hash = 0x2222;
        w.hash_stack.push(null_hash);
        assert!(!w.is_repetition(0x1111, 10, 0));

        // 1 normal move after null move (plies_from_null = 1):
        // hash_stack = [root_hash, h1, root_hash, null_hash, root_hash].
        // len - 3 points to `root_hash` BEFORE the null move — must NOT cross the null move!
        w.hash_stack.push(root_hash);
        assert!(!w.is_repetition(root_hash, 10, 1));

        // 2 normal moves after null move (plies_from_null = 2):
        // Repeating `null_hash` within the null subtree IS detected,
        // while matching a pre-null hash 4 plies back is blocked.
        w.hash_stack.push(null_hash);
        assert!(w.is_repetition(null_hash, 10, 2));

        // 3 normal moves after null move (plies_from_null = 3):
        // hash_stack = [root_hash(0), 0x1111(1), root_hash(2), null_hash(3), 0x4444(4), 0x3333(5), root_hash(6)].
        // Pre-null `root_hash` at index 2 is 4 plies back (> 3) and must NOT match.
        w.hash_stack.truncate(4);
        w.hash_stack.push(0x4444);
        w.hash_stack.push(0x3333);
        w.hash_stack.push(root_hash);
        assert!(!w.is_repetition(root_hash, 10, 3));
    }

    #[test]
    fn cont_history_tracks_1ply_2ply_4ply_and_resets_across_null_move() {
        let root = Chess::default();
        let root_hash = position_hash(&root);
        let tt = Arc::new(TranspositionTable::new(1));
        let stop = Arc::new(AtomicBool::new(false));
        let nodes = Arc::new(AtomicU64::new(0));

        let mut w = SearchWorker::new(
            tt,
            Evaluator::new(),
            &root,
            &[],
            root_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            nodes,
        );

        let e2e4 = FastMove::double_push(Square::E2, Square::E4);
        let g1f3 = FastMove::quiet(Square::G1, Square::F3);

        let prev1 = Some((Color::Black, Role::Pawn, Square::E5));
        let prev2 = Some((Color::White, Role::Pawn, Square::E4));
        let prev4 = Some((Color::White, Role::Bishop, Square::C4));

        w.update_quiet_history(Color::White, g1f3, Role::Knight, prev1, prev2, prev4, 1_000);
        // Main + 1-ply + 2-ply + 4-ply = 4 * 1000.
        assert_eq!(
            w.quiet_history_score(Color::White, g1f3, Role::Knight, prev1, prev2, prev4),
            4_000
        );
        // After a null move at ply - 1, prev1 is None -> main + 2-ply + 4-ply remain.
        assert_eq!(
            w.quiet_history_score(Color::White, g1f3, Role::Knight, None, prev2, prev4),
            3_000
        );
        // After a null move at ply - 4 (or ply < 4), prev4 is None -> main + 1-ply + 2-ply remain.
        assert_eq!(
            w.quiet_history_score(Color::White, g1f3, Role::Knight, prev1, prev2, None),
            3_000
        );
        // At root (all prev = None) -> only main history remains.
        assert_eq!(
            w.quiet_history_score(Color::White, g1f3, Role::Knight, None, None, None),
            1_000
        );
        // Unrelated move remains 0.
        assert_eq!(
            w.quiet_history_score(Color::White, e2e4, Role::Pawn, prev1, prev2, prev4),
            0
        );
        // Malus updates all 4 tables symmetrically back toward 0.
        w.update_quiet_history(
            Color::White,
            g1f3,
            Role::Knight,
            prev1,
            prev2,
            prev4,
            -1_000,
        );
        assert!(
            w.quiet_history_score(Color::White, g1f3, Role::Knight, prev1, prev2, prev4) < 0,
            "gravity malus after equal positive bonus should reduce below 0"
        );

        // Verify `prev_move` safety for ply < 4 and null-move interruption on `move_stack`.
        w.move_stack[0] = prev4;
        w.move_stack[1] = Some((Color::Black, Role::Knight, Square::C6));
        w.move_stack[2] = prev2;
        w.move_stack[3] = prev1;

        for ply in 0..4 {
            assert_eq!(w.prev_move(ply, 4), None, "ply {ply} < 4 must return None");
        }
        assert_eq!(w.prev_move(4, 1), prev1);
        assert_eq!(w.prev_move(4, 2), prev2);
        assert_eq!(w.prev_move(4, 4), prev4);

        // Null move recorded at ply 0 interrupts 4-ply lookup at ply 4 without affecting 1/2-ply.
        w.move_stack[0] = None;
        assert_eq!(w.prev_move(4, 4), None);
        assert_eq!(w.prev_move(4, 2), prev2);
        assert_eq!(w.prev_move(4, 1), prev1);

        // Null move at ply 2 interrupts 2-ply at ply 4 while 4-ply from ply 0 (if restored) stays valid.
        w.move_stack[0] = prev4;
        w.move_stack[2] = None;
        assert_eq!(w.prev_move(4, 2), None);
        assert_eq!(w.prev_move(4, 4), prev4);
    }

    fn check_gives_check_dfs(pos: &Chess, depth: u32, tested: &mut usize) {
        if depth == 0 {
            return;
        }
        let fp = FastPos::from_chess(pos);
        for mv in pos.legal_moves() {
            let fmv = FastMove::from_shakmaty(&mv);
            let fast = fp.gives_check(fmv);
            let mut child = pos.clone();
            child.play_unchecked(&mv);
            assert_eq!(
                fast,
                child.is_check(),
                "FastPos::gives_check mismatch for {mv:?} in {:?}",
                shakmaty::fen::Fen::from_position(pos.clone(), shakmaty::EnPassantMode::Legal)
            );
            *tested += 1;
            if depth > 1 {
                check_gives_check_dfs(&child, depth - 1, tested);
            }
        }
    }

    #[test]
    fn fast_gives_check_matches_play_unchecked_exhaustively() {
        use shakmaty::{CastlingMode, fen::Fen};

        // 1. Kiwipete 3-ply DFS.
        let kiwipete: Chess =
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
                .parse::<Fen>()
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
        let mut tested = 0usize;
        check_gives_check_dfs(&kiwipete, 3, &mut tested);
        assert!(
            tested > 90_000,
            "expected >90k Kiwipete moves, got {tested}"
        );

        // 2. All 20 BENCH_FENS 2-ply DFS.
        let mut bench_tested = 0usize;
        for fen in crate::uci::debug::BENCH_FENS {
            let pos: Chess = fen
                .parse::<Fen>()
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            check_gives_check_dfs(&pos, 2, &mut bench_tested);
        }
        assert!(bench_tested > 10_000);

        // 3. Explicit edge cases: EP checks, promotions, standard & Chess960 castling checks.
        let edge_fens = [
            ("8/2k5/8/3pP3/8/8/8/4K3 w - d6 0 1", CastlingMode::Standard),
            ("8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1", CastlingMode::Standard),
            ("7k/8/8/3pP3/2B5/8/8/4K3 w - d6 0 1", CastlingMode::Standard),
            (
                "3k4/8/8/3pP3/8/8/3R4/4K3 w - d6 0 1",
                CastlingMode::Standard,
            ),
            ("8/4P3/8/8/4k3/8/8/4K3 w - - 0 1", CastlingMode::Standard),
            ("3r3k/4P3/8/8/8/8/8/4K2B w - - 0 1", CastlingMode::Standard),
            ("8/8/8/5k2/8/8/8/R3K2R w KQ - 0 1", CastlingMode::Standard),
            ("8/8/8/3k4/8/8/8/R3K2R w KQ - 0 1", CastlingMode::Standard),
            ("r3k2r/8/8/8/5K2/8/8/8 b kq - 0 1", CastlingMode::Standard),
            ("r3k2r/8/8/8/3K4/8/8/8 b kq - 0 1", CastlingMode::Standard),
            ("8/8/8/5k2/8/8/8/R4KR1 w AG - 0 1", CastlingMode::Chess960),
            ("8/8/8/3k4/8/8/8/1RK1R3 w BE - 0 1", CastlingMode::Chess960),
            ("8/8/8/5k2/8/8/8/R5KR w AH - 0 1", CastlingMode::Chess960),
        ];

        let mut edge_tested = 0usize;
        for (fen, mode) in edge_fens {
            let pos: Chess = fen.parse::<Fen>().unwrap().into_position(mode).unwrap();
            check_gives_check_dfs(&pos, 2, &mut edge_tested);
        }
        assert!(edge_tested > 500);
    }

    #[test]
    fn probcut_prunes_winning_capture_balances_stacks_respects_tt_and_refutes_poisoned_capture() {
        use shakmaty::{CastlingMode, fen::Fen, uci::UciMove};

        // 1. Equal-material middlegame where Black's queen on d5 is hanging to `d2d5`.
        //    With `beta = 300`, static eval is well below `beta` (so neither RFP nor NMP
        //    triggers), while `1. Rxd5` wins a full queen and easily clears `pc_beta = 500`.
        let pos: Chess = "r4rk1/ppp2ppp/2n5/3q4/8/5N2/PPPRQPPP/4K2R w K - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut fast_pos = FastPos::from_chess(&pos);
        let pos_hash = fast_pos.hash();
        let rxd5 = "d2d5".parse::<UciMove>().unwrap().to_move(&pos).unwrap();
        let rxd5_packed = PackedMove::from_move(&rxd5);

        let tt = Arc::new(TranspositionTable::new(1));
        let stop = Arc::new(AtomicBool::new(false));
        let mut w = SearchWorker::new(
            Arc::clone(&tt),
            Evaluator::new(),
            &pos,
            &[],
            pos_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            Arc::new(AtomicU64::new(0)),
        );
        w.hash_stack.push(pos_hash);
        w.plies_from_null[1] = 0;

        let eval_before = w.evaluate_raw(&fast_pos);
        let keys_before = fast_pos.corr_keys();
        let stack_len_before = w.hash_stack.len();

        let score = w.negamax(&mut fast_pos, 6, 299, 300, 1, false, true, false);
        assert!(
            score >= 500,
            "expected ProbCut fail-high >= pc_beta (500), got {score}"
        );
        assert_eq!(w.hash_stack.len(), stack_len_before);
        assert_eq!(fast_pos.hash(), pos_hash);
        assert_eq!(fast_pos.corr_keys(), keys_before);
        assert_eq!(
            w.evaluate_raw(&fast_pos),
            eval_before,
            "NNUE accumulator must remain balanced after ProbCut cutoff"
        );

        let entry = tt.probe(pos_hash).expect("ProbCut must populate TT");
        assert_eq!(entry.best_move, rxd5_packed);
        assert_eq!(
            entry.depth, 3,
            "ProbCut cutoff at depth 6 must store depth - 3 = 3"
        );
        assert_eq!(entry.flag, TTFlag::LowerBound);

        // 2. TT early-out: an existing depth >= depth - 3 entry with tt_score < pc_beta
        //    must skip ProbCut and fall through to a full depth-6 search.
        let tt_early = Arc::new(TranspositionTable::new(1));
        tt_early.store(
            pos_hash,
            PackedMove::NONE,
            3,
            350,
            Some(0),
            TTFlag::UpperBound,
        );
        let mut w_early = SearchWorker::new(
            Arc::clone(&tt_early),
            Evaluator::new(),
            &pos,
            &[],
            pos_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            Arc::new(AtomicU64::new(0)),
        );
        w_early.hash_stack.push(pos_hash);
        w_early.plies_from_null[1] = 0;
        let full_score = w_early.negamax(&mut fast_pos, 6, 299, 300, 1, false, true, false);
        assert!(full_score >= 300);
        let full_entry = tt_early.probe(pos_hash).expect("full search TT entry");
        assert!(
            full_entry.depth >= 5,
            "TT early-out must skip ProbCut (depth 3) and run full/IIR search, got depth {}",
            full_entry.depth
        );

        // 3. Abort mid-ProbCut: stacks and FastPos must unwind cleanly.
        let mut w_abort = SearchWorker::new(
            Arc::new(TranspositionTable::new(1)),
            Evaluator::new(),
            &pos,
            &[],
            pos_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            true,
            Instant::now(),
            None,
            false,
            None,
            Some(3),
            Arc::new(AtomicU64::new(0)),
        );
        w_abort.hash_stack.push(pos_hash);
        w_abort.plies_from_null[1] = 0;
        let _ = w_abort.negamax(&mut fast_pos, 6, 299, 300, 1, false, true, false);
        assert!(w_abort.aborted);
        assert_eq!(w_abort.hash_stack.len(), stack_len_before);
        assert_eq!(fast_pos.hash(), pos_hash);
        assert_eq!(fast_pos.corr_keys(), keys_before);
        assert_eq!(
            w_abort.evaluate_raw(&fast_pos),
            eval_before,
            "NNUE accumulator must remain balanced after mid-ProbCut abort"
        );

        // 4. Poisoned capture (`1. Rxd5?? Re1#`): SEE and quiescence pass, but depth-4
        //    reduced search must refute it and fall through cleanly to Stage-2 MovePicker.
        let poisoned: Chess = "4r1k1/5ppp/8/3q4/8/8/3R1PPP/6K1 w - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut fast_poisoned = FastPos::from_chess(&poisoned);
        let poisoned_hash = fast_poisoned.hash();
        let poisoned_rxd5 = "d2d5"
            .parse::<UciMove>()
            .unwrap()
            .to_move(&poisoned)
            .unwrap();
        let mut w_poison = SearchWorker::new(
            Arc::new(TranspositionTable::new(1)),
            Evaluator::new(),
            &poisoned,
            &[],
            poisoned_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            Arc::new(AtomicU64::new(0)),
        );
        let root_moves: Vec<FastMove> = poisoned
            .legal_moves()
            .iter()
            .map(FastMove::from_shakmaty)
            .collect();
        let outcome = w_poison.search_root(
            &mut fast_poisoned,
            &root_moves,
            &[],
            6,
            Window {
                alpha: -INFINITY,
                beta: INFINITY,
            },
            None,
        );
        assert_ne!(
            outcome.best_move,
            Some(FastMove::from_shakmaty(&poisoned_rxd5)),
            "ProbCut must not falsely prune into back-rank mate 1. Rxd5?? Re1#"
        );
    }

    #[test]
    fn capture_lmr_scales_with_history_and_guards_promotions_checks_and_bounds() {
        let normal_cap = FastMove::capture(Square::E4, Square::D5);
        let ep_cap = FastMove::en_passant(Square::E5, Square::D6);
        let quiet_mv = FastMove::quiet(Square::G1, Square::F3);
        let quiet_promo = FastMove::promotion(Square::A7, Square::A8, Role::Queen, false);
        let cap_promo = FastMove::promotion(Square::A7, Square::B8, Role::Queen, true);

        // High positive capture history keeps good captures unreduced (r == 0).
        for (depth, moves) in [(3, 2), (6, 4), (10, 8), (14, 10)] {
            assert_eq!(
                capture_lmr_reduction(
                    depth, moves, normal_cap, false, false, false, false, false, 8_192
                ),
                0,
                "positive capture_history (+8192) should leave good capture unreduced at d={depth}, m={moves}"
            );
            assert_eq!(
                capture_lmr_reduction(
                    depth, moves, normal_cap, false, false, false, false, false, 16_384
                ),
                0,
                "max capture_history (+16384) should leave good capture unreduced at d={depth}, m={moves}"
            );
        }

        // Strongly negative capture history produces positive reduction (1..=3+ plies, clamped).
        let neg_good =
            capture_lmr_reduction(8, 4, normal_cap, false, false, false, false, false, -8_192);
        assert!(
            (2..=4).contains(&neg_good),
            "expected negative cap_hist good capture reduction in 2..=4, got {neg_good}"
        );
        let neg_ep = capture_lmr_reduction(8, 4, ep_cap, false, false, false, false, false, -8_192);
        assert_eq!(neg_ep, neg_good);

        let neg_bad =
            capture_lmr_reduction(8, 16, normal_cap, false, false, false, false, true, -8_192);
        let pos_bad =
            capture_lmr_reduction(8, 16, normal_cap, false, false, false, false, true, 8_192);
        assert!(
            neg_bad > pos_bad,
            "negative cap_hist bad capture ({neg_bad}) must reduce more than positive ({pos_bad})"
        );

        // Bad captures reduce at least as much as good captures (strictly more below clamp).
        let good_neutral =
            capture_lmr_reduction(8, 12, normal_cap, false, false, false, true, false, 0);
        let bad_neutral =
            capture_lmr_reduction(8, 12, normal_cap, false, false, false, true, true, 0);
        assert_eq!(bad_neutral, good_neutral + 1);

        // Promotions, quiet moves, checks (in_check / gives_check), PV nodes, and low depth/moves
        // are NEVER reduced even with worst-case negative capture history.
        for mv in [quiet_mv, quiet_promo, cap_promo] {
            assert_eq!(
                capture_lmr_reduction(10, 12, mv, false, false, false, false, true, -16_384),
                0,
                "non-capture or promotion move must never be reduced by Capture LMR"
            );
        }
        assert_eq!(
            capture_lmr_reduction(10, 12, normal_cap, true, false, false, false, true, -16_384),
            0,
            "PV captures must not be reduced"
        );
        assert_eq!(
            capture_lmr_reduction(10, 12, normal_cap, false, true, false, false, true, -16_384),
            0,
            "in_check captures must not be reduced"
        );
        assert_eq!(
            capture_lmr_reduction(10, 12, normal_cap, false, false, true, false, true, -16_384),
            0,
            "checking captures must not be reduced"
        );
        for d in 0..3 {
            assert_eq!(
                capture_lmr_reduction(d, 10, normal_cap, false, false, false, false, true, -16_384),
                0
            );
        }
        for m in 0..2 {
            assert_eq!(
                capture_lmr_reduction(10, m, normal_cap, false, false, false, false, true, -16_384),
                0
            );
        }

        // Clamp invariant: reduced search depth `(depth - 1 - r)` is always >= 1.
        for depth in 3..=20 {
            for moves in 2..=40 {
                for is_bad in [false, true] {
                    for improving in [false, true] {
                        for cap_hist in [-16_384, -8_192, 0, 8_192, 16_384] {
                            let r = capture_lmr_reduction(
                                depth, moves, normal_cap, false, false, false, improving, is_bad,
                                cap_hist,
                            );
                            assert!(
                                (0..=depth - 2).contains(&r),
                                "r={r} out of 0..={} at d={depth}, m={moves}, bad={is_bad}, imp={improving}, ch={cap_hist}",
                                depth - 2
                            );
                            assert!(depth - 1 - r >= 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn capture_lmr_preserves_tactical_accuracy_even_with_negative_capture_history() {
        use shakmaty::{CastlingMode, fen::Fen, uci::UciMove};

        // Tactical position where White's winning move is a non-checking capture (Nxf7 -> forks Q/R)
        // in the Fried Liver attack (`g5f7`). Even when `capture_history` for `Nxf7` is saturated
        // strongly negative, Capture LMR's full-depth re-search on fail-high must preserve accuracy.
        let pos: Chess = "r1bqk2r/ppp2ppp/2n5/3np1N1/2B5/8/PPPP1PPP/RNBQK2R w KQkq - 0 6"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut fast_pos = FastPos::from_chess(&pos);
        let root_hash = fast_pos.hash();
        let g5f7 =
            FastMove::from_shakmaty(&"g5f7".parse::<UciMove>().unwrap().to_move(&pos).unwrap());

        let tt = Arc::new(TranspositionTable::new(4));
        let stop = Arc::new(AtomicBool::new(false));
        let nodes = Arc::new(AtomicU64::new(0));
        let mut w = SearchWorker::new(
            tt,
            Evaluator::new(),
            &pos,
            &[],
            root_hash,
            Box::default(),
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            nodes,
        );

        // Saturate capture_history negatively for Knight taking Pawn on f7.
        for _ in 0..50 {
            w.capture_history.update_fast(
                Color::White,
                Role::Knight,
                Square::F7,
                Role::Pawn,
                -2_500,
            );
        }
        assert!(
            w.capture_history
                .get_fast(Color::White, Role::Knight, Square::F7, Role::Pawn)
                < -10_000
        );

        let mut root_moves = FastMoveList::new();
        fast_pos.generate_legal_moves(&mut root_moves);
        let mut outcome = None;
        for depth in 1..=7 {
            let preferred = outcome.as_ref().and_then(|o: &RootOutcome| o.best_move);
            outcome = Some(w.search_root(
                &mut fast_pos,
                root_moves.as_slice(),
                &[],
                depth,
                Window {
                    alpha: -INFINITY,
                    beta: INFINITY,
                },
                preferred,
            ));
        }
        let final_out = outcome.expect("search_root outcome");
        assert_eq!(
            final_out.best_move,
            Some(g5f7),
            "Capture LMR with negative cap_hist must still find tactical Nxf7"
        );
        assert!(
            final_out.score > 100,
            "expected winning score for Nxf7, got {}",
            final_out.score
        );
    }
}
