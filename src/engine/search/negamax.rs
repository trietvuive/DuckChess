//! Negamax search with alpha-beta pruning, PVS, logarithmic LMR, RFP, razoring,
//! IIR, LMP, futility pruning, SEE pruning, null-move pruning, staged TT move,
//! singular extensions, multi-cut, negative extensions, incremental NNUE
//! evaluation, and quiescence search.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use shakmaty::{Bitboard, CastlingSide, Chess, Color, Move, Position, Rank, Role, Square, attacks};

use crate::engine::eval::nnue::AccumulatorStack;
use crate::engine::eval::{
    EvalKind, Evaluator, adjust_endgame, apply_rule50_dampening, is_insufficient_material,
    piece_value,
};
use crate::engine::position_hash;
use crate::engine::tt::{PackedMove, TTEntry, TTFlag, TranspositionTable};

use super::corrhist::{CorrHashStack, CorrKeys, CorrectionHistory};
use super::movegen::generate_captures_not_in_check;
use super::ordering::{
    CaptureHistory, ContHistory, CounterMoveTable, HistoryTable, KillerMoves, MAX_MOVES, PrevMove,
    captured_role, history_bonus, pick_next_move, promotion_role, score_moves, score_tactical_move,
};
use super::pv::PvTable;
use super::see::see_ge;
use super::types::{
    DRAW_SCORE, INFINITY, MATE_SCORE, MATE_THRESHOLD, MAX_PLY, PonderControl, score_from_tt,
    score_to_tt,
};
use super::zobrist::{next_hash, next_null_hash};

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
    pub best_move: Option<Move>,
    pub score: i32,
    pub pv: Vec<Move>,
}

/// Scored root move with its principal variation.
pub(super) struct RootCandidate {
    pub mv: Move,
    pub score: i32,
    pub pv: Vec<Move>,
}

/// Per-search invocation context passed to [`SearchWorker::prepare_search`].
pub(super) struct SearchContext<'a> {
    pub(super) tt: Arc<TranspositionTable>,
    pub(super) evaluator: Evaluator,
    pub(super) root_pos: &'a Chess,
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
    pub(super) corr_hash_stack: CorrHashStack,
    pub(super) pv: PvTable,
    pub(super) eval_stack: [i32; MAX_PLY + 2],
    pub(super) move_stack: [Option<PrevMove>; MAX_PLY + 2],
    pub(super) excluded_moves: [PackedMove; MAX_PLY + 2],
    pub(super) singular_exts: [u8; MAX_PLY + 2],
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
            corr_hash_stack: CorrHashStack::empty(),
            pv: PvTable::new(),
            eval_stack: [EVAL_NONE; MAX_PLY + 2],
            move_stack: [None; MAX_PLY + 2],
            excluded_moves: [PackedMove::NONE; MAX_PLY + 2],
            singular_exts: [0; MAX_PLY + 2],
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
                    stack.reset(ctx.root_pos);
                } else {
                    self.nnue_stack = Some(AccumulatorStack::new(ctx.root_pos));
                }
                self.margin_scale = 2;
            }
            EvalKind::Material => {
                self.nnue_stack = None;
                self.margin_scale = 1;
            }
        }

        self.killers.clear();
        self.corr_hash_stack.reset(ctx.root_pos);
        self.pv.clear();
        self.eval_stack.fill(EVAL_NONE);
        self.move_stack.fill(None);
        self.excluded_moves.fill(PackedMove::NONE);
        self.singular_exts.fill(0);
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
        root_pos: &Chess,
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
        let (nnue_stack, margin_scale) = match evaluator.backend() {
            EvalKind::Nnue => (Some(AccumulatorStack::new(root_pos)), 2),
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
            corr_hash_stack: CorrHashStack::new(root_pos),
            pv: PvTable::new(),
            eval_stack: [EVAL_NONE; MAX_PLY + 2],
            move_stack: [None; MAX_PLY + 2],
            excluded_moves: [PackedMove::NONE; MAX_PLY + 2],
            singular_exts: [0; MAX_PLY + 2],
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
    fn evaluate_raw(&mut self, pos: &Chess) -> i32 {
        if let Some(ref mut stack) = self.nnue_stack {
            stack.evaluate_raw(pos)
        } else {
            self.evaluator.evaluate_raw(pos)
        }
    }

    #[inline]
    fn apply_correction(&self, raw_eval: i32, pos: &Chess, keys: CorrKeys) -> i32 {
        let corr = adjust_endgame(
            pos,
            self.corr_hist
                .correction_with_keys(pos.turn(), keys, self.margin_scale),
        );
        let corrected = (raw_eval + corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1);
        apply_rule50_dampening(corrected, pos.halfmoves())
    }

    #[inline]
    fn evaluate_current(&mut self, pos: &Chess) -> i32 {
        let raw = self.evaluate_raw(pos);
        let keys = self.corr_hash_stack.current_keys(pos);
        self.apply_correction(raw, pos, keys)
    }

    #[inline]
    fn push_nnue_move(&mut self, prev_pos: &Chess, mv: &Move) {
        self.corr_hash_stack.push_move(prev_pos, mv);
        if let Some(ref mut stack) = self.nnue_stack {
            stack.push_move(prev_pos, mv);
        }
    }

    #[inline]
    fn push_nnue_null(&mut self) {
        self.corr_hash_stack.push_null();
        if let Some(ref mut stack) = self.nnue_stack {
            stack.push_null();
        }
    }

    #[inline]
    fn pop_nnue(&mut self) {
        self.corr_hash_stack.pop();
        if let Some(ref mut stack) = self.nnue_stack {
            stack.pop();
        }
    }

    #[inline]
    fn quiet_history_score(
        &self,
        side: Color,
        mv: &Move,
        prev1: Option<PrevMove>,
        prev2: Option<PrevMove>,
    ) -> i32 {
        self.history.get(side, mv)
            + self.cont_history.get(side, prev1, mv)
            + self.cont_history.get(side, prev2, mv)
    }

    #[inline]
    fn update_quiet_history(
        &mut self,
        side: Color,
        mv: &Move,
        prev1: Option<PrevMove>,
        prev2: Option<PrevMove>,
        delta: i32,
    ) {
        self.history.update(side, mv, delta);
        self.cont_history.update(side, prev1, mv, delta);
        self.cont_history.update(side, prev2, mv, delta);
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
        pos: &Chess,
        root_moves: &[Move],
        excluded: &[Move],
        depth: i32,
        window: Window,
        preferred_move: Option<&Move>,
    ) -> RootOutcome {
        let mut alpha = window.alpha;
        let beta = window.beta;
        self.pv.clear_ply(0);
        self.killers.clear_ply(1);
        self.move_stack[0] = None;
        self.plies_from_null[0] = self.root_history_len;
        self.singular_exts[0] = 0;
        self.root_depth = depth;
        if self.poll_limits() {
            return RootOutcome {
                best_move: None,
                score: 0,
                pv: Vec::new(),
            };
        }

        let root_hash = self.hash_stack[self.root_history_len];
        let tt_entry = self.tt.probe(root_hash);
        let tt_move = preferred_move
            .map(PackedMove::from_move)
            .or_else(|| tt_entry.map(|e| e.best_move))
            .unwrap_or(PackedMove::NONE);

        let mut legals = shakmaty::MoveList::new();
        for mv in root_moves {
            if !excluded.iter().any(|ex| ex == mv) {
                legals.push(mv.clone());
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
            let keys = self.corr_hash_stack.current_keys(pos);
            let static_eval = self.apply_correction(unscaled, pos, keys);
            (unscaled, static_eval, Some(keys))
        };
        self.eval_stack[0] = root_static_eval;

        let mut scores = [0i32; MAX_MOVES];
        score_moves(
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
            &self.capture_history,
        );

        let alpha0 = alpha;
        let side = pos.turn();
        let mut best_score = -INFINITY;
        let mut best_move: Option<Move> = None;

        let count = legals.len().min(MAX_MOVES);
        for i in 0..count {
            if i > 0 && self.poll_limits() {
                return RootOutcome {
                    best_move: None,
                    score: 0,
                    pv: Vec::new(),
                };
            }
            pick_next_move(&mut legals, &mut scores, i);
            let mv = legals[i].clone();
            let packed = PackedMove::from_move(&mv);
            let is_quiet = !mv.is_capture() && !mv.is_promotion();

            let gives_check = fast_gives_check(pos, &mv);
            let child_hash = next_hash(pos, root_hash, &mv);
            self.tt.prefetch(child_hash);
            let mut child_pos = pos.clone();
            child_pos.play_unchecked(&mv);
            debug_assert_eq!(gives_check, child_pos.is_check());
            debug_assert_eq!(child_hash, position_hash(&child_pos));
            self.hash_stack.push(child_hash);
            self.move_stack[0] = Some(prev_move_of(side, &mv));
            self.plies_from_null[1] = self.plies_from_null[0] + 1;
            self.singular_exts[1] = 0;
            self.push_nnue_move(pos, &mv);

            let score = if i == 0 {
                -self.negamax(
                    &child_pos,
                    depth - 1,
                    -beta,
                    -alpha,
                    1,
                    true,
                    true,
                    gives_check,
                )
            } else {
                let reduction = if depth >= 3 && i >= 3 && is_quiet && !in_check && !gives_check {
                    let mut r = LMR_TABLE[(depth as usize).min(63)][i.min(63)];
                    let hist = self.history.get(side, &mv);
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
                    &child_pos,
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
                        &child_pos,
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
                    s = -self.negamax(
                        &child_pos,
                        depth - 1,
                        -beta,
                        -alpha,
                        1,
                        true,
                        true,
                        gives_check,
                    );
                }
                s
            };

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
                best_move = Some(mv.clone());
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
            && let Some(ref bm) = best_move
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
                && (flag == TTFlag::UpperBound || (!bm.is_capture() && !bm.is_promotion()))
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
                PackedMove::from_move(bm)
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
        pos: &Chess,
        root_moves: &[Move],
        depth: i32,
        best_move: &Move,
        best_score: i32,
        best_pv: Vec<Move>,
        randomness: u32,
    ) -> Vec<RootCandidate> {
        let mut candidates = Vec::with_capacity(root_moves.len().min(8));
        candidates.push(RootCandidate {
            mv: best_move.clone(),
            score: best_score,
            pv: best_pv,
        });

        let window = randomness as i32;
        let side = pos.turn();
        self.move_stack[0] = None;
        self.plies_from_null[0] = self.root_history_len;
        self.singular_exts[0] = 0;
        self.root_depth = depth;
        self.eval_stack[0] = if pos.is_check() {
            EVAL_NONE
        } else {
            self.evaluate_current(pos)
        };

        let root_hash = self.hash_stack[self.root_history_len];
        let mut max_score = best_score;

        for mv in root_moves {
            if mv == best_move {
                continue;
            }
            if self.poll_limits() {
                break;
            }

            let threshold = max_score.saturating_sub(window).max(-INFINITY + 1);

            let gives_check = fast_gives_check(pos, mv);
            let child_hash = next_hash(pos, root_hash, mv);
            self.tt.prefetch(child_hash);
            let mut child_pos = pos.clone();
            child_pos.play_unchecked(mv);
            debug_assert_eq!(gives_check, child_pos.is_check());
            debug_assert_eq!(child_hash, position_hash(&child_pos));
            self.hash_stack.push(child_hash);
            self.move_stack[0] = Some(prev_move_of(side, mv));
            self.plies_from_null[1] = self.plies_from_null[0] + 1;
            self.singular_exts[1] = 0;
            self.push_nnue_move(pos, mv);

            // Fast null-window scout: checks whether `score(mv) >= threshold`.
            let scout = -self.negamax(
                &child_pos,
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
                    &child_pos,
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
                self.pv.update(0, PackedMove::from_move(mv));
                candidates.push(RootCandidate {
                    mv: mv.clone(),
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

    /// Core alpha-beta negamax with TT, check extension, RFP, razoring, NMP, IIR,
    /// staged TT move, LMP, futility pruning, SEE pruning, PVS, and logarithmic LMR.
    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &Chess,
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

        let hash = self.hash_stack[self.hash_stack.len() - 1];
        debug_assert_eq!(in_check, pos.is_check());

        // Draw detection and mate-distance pruning at interior nodes.
        if ply > 0 {
            if is_insufficient_material(pos)
                || self.is_repetition(hash, pos.halfmoves(), self.plies_from_null[ply])
            {
                return DRAW_SCORE;
            }
            if pos.halfmoves() >= 100 && (!in_check || !pos.legal_moves().is_empty()) {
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
            let keys = self.corr_hash_stack.current_keys(pos);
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
        let stalemate_risk = !in_check
            && (pos.board().by_color(pos.turn()).count() <= 3
                || pos.board().occupied().count() <= 6);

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

        // Null-move pruning (skip in PV, in check, excluded searches, consecutive null moves, or pawn-only endgames).
        if !is_pv
            && !in_check
            && !in_excluded
            && allow_null
            && depth >= 3
            && ply > 0
            && beta.abs() < MATE_THRESHOLD
            && eval >= beta
            && has_non_pawn_material(pos)
        {
            let null_hash = next_null_hash(pos, hash);
            self.tt.prefetch(null_hash);
            if let Ok(null_pos) = pos.clone().swap_turn() {
                debug_assert_eq!(null_hash, position_hash(&null_pos));
                let reduction =
                    3 + depth / 4 + ((eval - beta) / (200 * self.margin_scale)).clamp(0, 3);
                let null_depth = (depth - 1 - reduction).max(0);
                self.hash_stack.push(null_hash);
                self.move_stack[ply] = None;
                self.plies_from_null[ply + 1] = 0;
                self.singular_exts[ply + 1] = self.singular_exts[ply];
                self.push_nnue_null();

                let null_score = -self.negamax(
                    &null_pos,
                    null_depth,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    false,
                    false,
                    false,
                );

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
        }

        // Internal Iterative Reductions (IIR): reduce depth when no TT move is available.
        if !in_excluded && depth >= 4 && tt_move.is_none() {
            depth -= 1;
        }

        let alpha0 = alpha;
        let side = pos.turn();
        let prev1 = if ply >= 1 {
            self.move_stack[ply - 1]
        } else {
            None
        };
        let prev2 = if ply >= 2 {
            self.move_stack[ply - 2]
        } else {
            None
        };
        let countermove = prev1.map_or(PackedMove::NONE, |(c, r, sq)| {
            self.countermoves.get(c, r, sq)
        });

        let mut best_score = -INFINITY;
        let mut best_move = PackedMove::NONE;
        let mut best_move_is_quiet = true;
        let mut moves_searched = 0usize;
        let mut quiet_searched = 0usize;

        // Stage 1: Try the TT move first (avoiding legal_moves + score_moves on TT cutoffs).
        let searched_tt_mv = if in_excluded {
            None
        } else {
            tt_move.to_move(pos)
        };
        if let Some(ref mv) = searched_tt_mv {
            let is_quiet = !mv.is_capture() && !mv.is_promotion();
            let packed = PackedMove::from_move(mv);

            // Singular Extensions (+ Multi-Cut & Negative Extensions) on the Stage-1 TT move.
            let mut extension = 0i32;
            let mut added_singular_ext = 0u8;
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
                if tt_score.abs() < MATE_THRESHOLD {
                    let s_beta =
                        (tt_score - 3 * depth * self.margin_scale).max(-MATE_THRESHOLD + 1);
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
                        if ply < max_ext_ply && self.singular_exts[ply] < 4 {
                            extension = 1;
                            added_singular_ext = 1;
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
            let gives_check = fast_gives_check(pos, mv);
            let child_hash = next_hash(pos, hash, mv);
            self.tt.prefetch(child_hash);
            let mut child_pos = pos.clone();
            child_pos.play_unchecked(mv);
            debug_assert_eq!(gives_check, child_pos.is_check());
            debug_assert_eq!(child_hash, position_hash(&child_pos));
            self.hash_stack.push(child_hash);
            self.move_stack[ply] = Some(prev_move_of(side, mv));
            self.plies_from_null[ply + 1] = self.plies_from_null[ply] + 1;
            self.singular_exts[ply + 1] = self.singular_exts[ply] + added_singular_ext;
            self.push_nnue_move(pos, mv);

            let score = -self.negamax(
                &child_pos,
                new_depth,
                -beta,
                -alpha,
                ply + 1,
                is_pv,
                true,
                gives_check,
            );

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
                        self.update_quiet_history(side, mv, prev1, prev2, bonus);
                        if let Some((pc, pr, psq)) = prev1 {
                            self.countermoves.set(pc, pr, psq, packed);
                        }
                    } else if mv.is_capture() {
                        self.capture_history.update(side, mv, bonus);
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

        // Stage 2: Generate and score all remaining legal moves.
        let mut legals = pos.legal_moves();
        if legals.is_empty() {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                DRAW_SCORE
            };
        }

        if let Some(ref tt_mv) = searched_tt_mv
            && let Some(pos_idx) = legals.iter().position(|m| m == tt_mv)
        {
            legals.swap_remove(pos_idx);
        }
        if in_excluded && let Some(pos_idx) = legals.iter().position(|m| excluded_move.matches(m)) {
            legals.swap_remove(pos_idx);
        }

        let mut scores = [0i32; MAX_MOVES];
        score_moves(
            pos,
            &legals,
            &mut scores,
            PackedMove::NONE,
            ply,
            &self.killers,
            countermove,
            &self.history,
            &self.cont_history,
            prev1,
            prev2,
            &self.capture_history,
        );

        let mut tried_quiets = [0usize; MAX_MOVES];
        let mut quiet_count = 0usize;
        let mut tried_captures = [0usize; MAX_MOVES];
        let mut capture_count = 0usize;
        let mut pruned_any = false;

        let count = legals.len().min(MAX_MOVES);
        for i in 0..count {
            pick_next_move(&mut legals, &mut scores, i);
            let mv = &legals[i];
            let move_score = scores[i];
            let is_quiet = !mv.is_capture() && !mv.is_promotion();
            let packed = PackedMove::from_move(mv);
            let gives_check = fast_gives_check(pos, mv);

            // Pre-play move-loop pruning (LMP, futility pruning, SEE pruning) for non-PV,
            // non-checking moves so pruned moves skip `pos.clone()` + `play_unchecked(mv)`.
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
                    if depth <= 4 && alpha.abs() < MATE_THRESHOLD {
                        let fp_margin = (120 + 110 * depth) * self.margin_scale;
                        if eval + fp_margin <= alpha {
                            pruned_any = true;
                            continue;
                        }
                    }

                    // Quiet SEE Pruning at low depth.
                    if depth <= 5 && !see_ge(pos, mv, -20 * depth * depth) {
                        pruned_any = true;
                        continue;
                    }
                } else if mv.is_capture() && !mv.is_promotion() && depth <= 6 {
                    // Capture SEE Pruning at low depth.
                    // In `score_moves`, good captures (`see_ge(pos, mv, 0)`) always score
                    // `>= GOOD_CAPTURE_BASE + 1600 - MAX_HISTORY > 0`, whereas bad captures
                    // score `<= BAD_CAPTURE_BASE + 9000 + MAX_HISTORY/4 < 0`. Since
                    // `-90 * depth < 0`, a non-negative score already proves `see_ge`.
                    if move_score < 0 {
                        if !see_ge(pos, mv, -90 * depth) {
                            pruned_any = true;
                            continue;
                        }
                    } else {
                        debug_assert!(see_ge(pos, mv, -90 * depth));
                    }
                }
            }

            let child_hash = next_hash(pos, hash, mv);
            self.tt.prefetch(child_hash);
            let mut child_pos = pos.clone();
            child_pos.play_unchecked(mv);
            debug_assert_eq!(gives_check, child_pos.is_check());
            debug_assert_eq!(child_hash, position_hash(&child_pos));
            self.hash_stack.push(child_hash);
            self.move_stack[ply] = Some(prev_move_of(side, mv));
            self.plies_from_null[ply + 1] = self.plies_from_null[ply] + 1;
            self.singular_exts[ply + 1] = self.singular_exts[ply];
            self.push_nnue_move(pos, mv);

            let score = if moves_searched == 0 {
                -self.negamax(
                    &child_pos,
                    depth - 1,
                    -beta,
                    -alpha,
                    ply + 1,
                    is_pv,
                    true,
                    gives_check,
                )
            } else {
                // Logarithmic LMR for quiet non-checking moves.
                let reduction =
                    if depth >= 3 && moves_searched >= 2 && is_quiet && !in_check && !gives_check {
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
                        let total_hist = self.quiet_history_score(side, mv, prev1, prev2);
                        r -= (total_hist / 6144).clamp(-2, 2);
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
                    &child_pos,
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
                        &child_pos,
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
                        &child_pos,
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
                        self.update_quiet_history(side, mv, prev1, prev2, bonus);
                        if let Some((pc, pr, psq)) = prev1 {
                            self.countermoves.set(pc, pr, psq, packed);
                        }
                        if let Some(ref tt_mv) = searched_tt_mv
                            && !tt_mv.is_capture()
                            && !tt_mv.is_promotion()
                        {
                            self.update_quiet_history(side, tt_mv, prev1, prev2, -bonus);
                        }
                        for &prev_idx in &tried_quiets[..quiet_count] {
                            self.update_quiet_history(
                                side,
                                &legals[prev_idx],
                                prev1,
                                prev2,
                                -bonus,
                            );
                        }
                    } else if mv.is_capture() {
                        self.capture_history.update(side, mv, bonus);
                    }
                    if let Some(ref tt_mv) = searched_tt_mv
                        && tt_mv.is_capture()
                    {
                        self.capture_history.update(side, tt_mv, -bonus);
                    }
                    for &prev_idx in &tried_captures[..capture_count] {
                        self.capture_history.update(side, &legals[prev_idx], -bonus);
                    }
                }
                break;
            }

            if is_quiet && quiet_count < MAX_MOVES {
                tried_quiets[quiet_count] = i;
                quiet_count += 1;
            } else if mv.is_capture() && capture_count < MAX_MOVES {
                tried_captures[capture_count] = i;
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
        pos: &Chess,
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

        if is_insufficient_material(pos) {
            return DRAW_SCORE;
        }
        debug_assert_eq!(in_check, pos.is_check());
        if pos.halfmoves() >= 100 && (!in_check || !pos.legal_moves().is_empty()) {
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
        pos: &Chess,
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
        let mut precomputed_legals = None;

        if !in_check {
            // Fast lone-king stalemate check (~5-10 ns, zero MoveList alloc) before stand_pat.
            let board = pos.board();
            let own = board.by_color(pos.turn()).count();
            if own == 1 && is_lone_king_stalemate(pos) {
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
                let keys = self.corr_hash_stack.current_keys(pos);
                stand_pat = self.apply_correction(unscaled_stand_pat, pos, keys);
            }

            let low_piece_stalemate_risk = (2..=3).contains(&own) && board.occupied().count() <= 6;
            if stand_pat >= beta {
                if low_piece_stalemate_risk && pos.legal_moves().is_empty() {
                    return DRAW_SCORE;
                }
                return stand_pat;
            }
            if low_piece_stalemate_risk {
                let legals = pos.legal_moves();
                if legals.is_empty() {
                    return DRAW_SCORE;
                }
                precomputed_legals = Some(legals);
            }

            best_score = stand_pat;
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        // Fast tactical generation: when not in check and no pawns are on the pre-promotion
        // rank, `generate_captures_not_in_check()` yields the exact set of legal captures
        // directly from bitboards without generating quiet or castling moves.
        let legals = if let Some(legals) = precomputed_legals {
            legals
        } else if in_check || has_promoting_pawn(pos) {
            pos.legal_moves()
        } else {
            generate_captures_not_in_check(pos)
        };
        if in_check && legals.is_empty() {
            return -MATE_SCORE + ply as i32;
        }

        let side = pos.turn();
        let mut candidates = [(0usize, 0i32); MAX_MOVES];
        let mut n_candidates = 0usize;
        for (idx, mv) in legals.iter().enumerate().take(MAX_MOVES) {
            if !in_check && !mv.is_capture() && !mv.is_promotion() {
                continue;
            }
            candidates[n_candidates] = (
                idx,
                score_tactical_move(mv, side, tt_move, &self.capture_history),
            );
            n_candidates += 1;
        }

        let mut best_move = PackedMove::NONE;
        let (delta_scale, delta_margin) = if self.margin_scale >= 2 {
            (3, 500)
        } else {
            (1, 200)
        };

        for i in 0..n_candidates {
            // Incremental selection sort over tactical candidates.
            let mut best_idx = i;
            for j in (i + 1)..n_candidates {
                if candidates[j].1 > candidates[best_idx].1 {
                    best_idx = j;
                }
            }
            if best_idx != i {
                candidates.swap(i, best_idx);
            }

            let mv = &legals[candidates[i].0];

            // Pre-play pruning in quiescence: SEE < 0 and delta pruning before clone + play_unchecked.
            if !in_check && !mv.is_promotion() {
                if !see_ge(pos, mv, 0) {
                    continue;
                }
                if alpha.abs() < MATE_THRESHOLD && !gives_direct_check(pos, mv) {
                    let gain = captured_role(mv).map_or(0, piece_value) * delta_scale;
                    if stand_pat + gain + delta_margin < alpha {
                        continue;
                    }
                }
            }

            let gives_check = fast_gives_check(pos, mv);
            let child_hash = next_hash(pos, hash, mv);
            self.tt.prefetch(child_hash);
            let mut child_pos = pos.clone();
            child_pos.play_unchecked(mv);
            debug_assert_eq!(gives_check, child_pos.is_check());
            debug_assert_eq!(child_hash, position_hash(&child_pos));
            self.push_nnue_move(pos, mv);

            let score = -self.quiescence(
                &child_pos,
                -beta,
                -alpha,
                ply + 1,
                is_pv,
                child_hash,
                gives_check,
            );

            self.pop_nnue();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = PackedMove::from_move(mv);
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

#[inline]
fn prev_move_of(side: Color, mv: &Move) -> PrevMove {
    (
        side,
        promotion_role(mv).unwrap_or_else(|| mv.role()),
        mv.to(),
    )
}

#[inline]
fn is_lone_king_stalemate(pos: &Chess) -> bool {
    let board = pos.board();
    let us = pos.turn();
    let Some(king_sq) = board.king_of(us) else {
        return false;
    };
    let enemy = !us;
    let occ = board.occupied();
    for sq in attacks::king_attacks(king_sq) {
        if board.attacks_to(sq, enemy, occ).is_empty() {
            return false;
        }
    }
    true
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

#[inline]
fn has_non_pawn_material(pos: &Chess) -> bool {
    let board = pos.board();
    let non_pawns = board.knights() | board.bishops() | board.rooks() | board.queens();
    (non_pawns & pos.us()) != Bitboard::EMPTY
}

#[inline]
fn has_promoting_pawn(pos: &Chess) -> bool {
    let pre_promo_rank = match pos.turn() {
        Color::White => Bitboard::from_rank(Rank::Seventh),
        Color::Black => Bitboard::from_rank(Rank::Second),
    };
    (pos.board().pawns() & pos.us() & pre_promo_rank) != Bitboard::EMPTY
}

/// Fast pre-play check detection for direct checks on the destination square.
#[inline]
fn gives_direct_check(pos: &Chess, mv: &Move) -> bool {
    let Some(them_king) = pos.board().king_of(!pos.turn()) else {
        return false;
    };
    let to = mv.to();
    let role = promotion_role(mv).unwrap_or_else(|| mv.role());
    let occ = pos.board().occupied();
    match role {
        Role::Pawn => attacks::pawn_attacks(pos.turn(), to).contains(them_king),
        Role::Knight => attacks::knight_attacks(to).contains(them_king),
        Role::Bishop => attacks::bishop_attacks(to, occ).contains(them_king),
        Role::Rook => attacks::rook_attacks(to, occ).contains(them_king),
        Role::Queen => attacks::queen_attacks(to, occ).contains(them_king),
        Role::King => false,
    }
}

/// Exact pre-play check detection without cloning `Chess` or calling `play_unchecked`.
///
/// Handles direct checks (including promoted sliders clearing `from`), discovered checks
/// when vacating a ray to the enemy king, en passant direct + dual-vacated discovered
/// checks, and standard/Chess960 castling rook checks.
#[inline]
pub(super) fn fast_gives_check(pos: &Chess, mv: &Move) -> bool {
    let board = pos.board();
    let us = pos.turn();
    let Some(them_king) = board.king_of(!us) else {
        return false;
    };
    let occ = board.occupied();
    let our = board.by_color(us);

    match *mv {
        Move::Normal {
            role,
            from,
            to,
            promotion,
            ..
        } => {
            let occ_after = (occ ^ Bitboard::from_square(from)) | Bitboard::from_square(to);
            let moved_role = promotion.unwrap_or(role);
            let direct = match moved_role {
                Role::Pawn => attacks::pawn_attacks(us, to).contains(them_king),
                Role::Knight => attacks::knight_attacks(to).contains(them_king),
                Role::Bishop => attacks::bishop_attacks(to, occ_after).contains(them_king),
                Role::Rook => attacks::rook_attacks(to, occ_after).contains(them_king),
                Role::Queen => attacks::queen_attacks(to, occ_after).contains(them_king),
                Role::King => false,
            };
            if direct {
                return true;
            }

            // Discovered check: `from` lies on a ray from `them_king` and `to` leaves that ray.
            let ray = attacks::ray(them_king, from);
            if ray.any() && !ray.contains(to) {
                if from.rank() == them_king.rank() || from.file() == them_king.file() {
                    let our_ortho = (our & (board.rooks() | board.queens())).without(from);
                    return (attacks::rook_attacks(them_king, occ_after) & our_ortho).any();
                }
                let our_diag = (our & (board.bishops() | board.queens())).without(from);
                return (attacks::bishop_attacks(them_king, occ_after) & our_diag).any();
            }
            false
        }
        Move::EnPassant { from, to } => {
            if attacks::pawn_attacks(us, to).contains(them_king) {
                return true;
            }
            let cap_sq = Square::from_coords(to.file(), from.rank());
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(to);
            let our_ortho = our & (board.rooks() | board.queens());
            if (attacks::rook_attacks(them_king, occ_after) & our_ortho).any() {
                return true;
            }
            let our_diag = our & (board.bishops() | board.queens());
            (attacks::bishop_attacks(them_king, occ_after) & our_diag).any()
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_queen_side(rook < king);
            let king_to = side.king_to(us);
            let rook_to = side.rook_to(us);
            let occ_after = (occ ^ Bitboard::from_square(king) ^ Bitboard::from_square(rook))
                | Bitboard::from_square(king_to)
                | Bitboard::from_square(rook_to);
            if attacks::rook_attacks(rook_to, occ_after).contains(them_king) {
                return true;
            }
            // Also guard any hypothetical Chess960 rank discovered check after king/rook vacate.
            let our_ortho = (our & (board.rooks() | board.queens())).without(rook);
            (attacks::rook_attacks(them_king, occ_after) & our_ortho).any()
        }
        Move::Put { role, to } => {
            let occ_after = occ | Bitboard::from_square(to);
            match role {
                Role::Pawn => attacks::pawn_attacks(us, to).contains(them_king),
                Role::Knight => attacks::knight_attacks(to).contains(them_king),
                Role::Bishop => attacks::bishop_attacks(to, occ_after).contains(them_king),
                Role::Rook => attacks::rook_attacks(to, occ_after).contains(them_king),
                Role::Queen => attacks::queen_attacks(to, occ_after).contains(them_king),
                Role::King => false,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::Square;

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
        let pos_hash = position_hash(&pos);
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
        let eval_before = w.evaluate_raw(&pos);
        let keys_before = w.corr_hash_stack.current_keys(&pos);
        let stack_len_before = w.hash_stack.len();

        w.excluded_moves[1] = rxd5_packed;
        let s_score = w.negamax(&pos, 3, -500, -499, 1, false, true, pos.is_check());
        w.excluded_moves[1] = PackedMove::NONE;

        assert_eq!(w.hash_stack.len(), stack_len_before);
        assert_eq!(
            w.evaluate_raw(&pos),
            eval_before,
            "NNUE accumulator must remain intact after excluded search"
        );
        assert_eq!(
            w.corr_hash_stack.current_keys(&pos),
            keys_before,
            "CorrHashStack must remain intact after excluded search"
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
        let only_mv = forced.legal_moves()[0].clone();
        let forced_hash = position_hash(&forced);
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
        let only_score = w2.negamax(&forced, 3, -200, -199, 1, false, true, forced.is_check());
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
    fn cont_history_tracks_1ply_2ply_and_resets_across_null_move() {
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

        let e2e4 = root
            .legal_moves()
            .into_iter()
            .find(|m| m.from() == Some(Square::E2) && m.to() == Square::E4)
            .unwrap();
        let g1f3 = root
            .legal_moves()
            .into_iter()
            .find(|m| m.from() == Some(Square::G1) && m.to() == Square::F3)
            .unwrap();

        let prev1 = Some((Color::Black, Role::Pawn, Square::E5));
        let prev2 = Some((Color::White, Role::Pawn, Square::E4));

        w.update_quiet_history(Color::White, &g1f3, prev1, prev2, 1_000);
        // Main + 1-ply + 2-ply = 3 * 1000.
        assert_eq!(
            w.quiet_history_score(Color::White, &g1f3, prev1, prev2),
            3_000
        );
        // After a null move at ply - 1, prev1 is None -> only main + 2-ply remain.
        assert_eq!(
            w.quiet_history_score(Color::White, &g1f3, None, prev2),
            2_000
        );
        // At root (prev1 = None, prev2 = None) -> only main history remains.
        assert_eq!(
            w.quiet_history_score(Color::White, &g1f3, None, None),
            1_000
        );
        // Unrelated move remains 0.
        assert_eq!(w.quiet_history_score(Color::White, &e2e4, prev1, prev2), 0);
    }

    fn check_gives_check_dfs(pos: &Chess, depth: u32, tested: &mut usize) {
        if depth == 0 {
            return;
        }
        for mv in pos.legal_moves() {
            let fast = fast_gives_check(pos, &mv);
            let mut child = pos.clone();
            child.play_unchecked(&mv);
            assert_eq!(
                fast,
                child.is_check(),
                "fast_gives_check mismatch for {mv:?} in {:?}",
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

        // 3. Explicit edge cases: EP checks (direct, rank, file, diagonal discovered),
        //    promotions (including straight push where vacated `from` clears slider ray!),
        //    standard castling checks, and Chess960 castling checks.
        let edge_fens = [
            // EP direct check (e5xd6+)
            ("8/2k5/8/3pP3/8/8/8/4K3 w - d6 0 1", CastlingMode::Standard),
            // EP rank discovered check (both pawns vanish on 5th rank!)
            ("8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1", CastlingMode::Standard),
            // EP diagonal discovered check
            ("7k/8/8/3pP3/2B5/8/8/4K3 w - d6 0 1", CastlingMode::Standard),
            // EP file discovered check (captured pawn uncovers rook on d-file)
            (
                "3k4/8/8/3pP3/8/8/3R4/4K3 w - d6 0 1",
                CastlingMode::Standard,
            ),
            // Straight promotion where pawn vacates `from` (e7) between promoted e8=Q/R and e4 king!
            ("8/4P3/8/8/4k3/8/8/4K3 w - - 0 1", CastlingMode::Standard),
            // Capture promotion + discovered check
            ("3r3k/4P3/8/8/8/8/8/4K2B w - - 0 1", CastlingMode::Standard),
            // Standard O-O and O-O-O rook checks
            ("8/8/8/5k2/8/8/8/R3K2R w KQ - 0 1", CastlingMode::Standard),
            ("8/8/8/3k4/8/8/8/R3K2R w KQ - 0 1", CastlingMode::Standard),
            // Black O-O and O-O-O rook checks
            ("r3k2r/8/8/8/5K2/8/8/8 b kq - 0 1", CastlingMode::Standard),
            ("r3k2r/8/8/8/3K4/8/8/8 b kq - 0 1", CastlingMode::Standard),
            // Chess960 castling checks (overlapping king/rook + rook check + backrank)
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
}
