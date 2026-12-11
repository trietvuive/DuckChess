//! Negamax search with alpha-beta pruning, PVS, LMR, null-move pruning, and quiescence.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use shakmaty::{Bitboard, Chess, Move, Position};

use crate::engine::eval::{Evaluator, is_insufficient_material, piece_value};
use crate::engine::position_hash;
use crate::engine::tt::{PackedMove, TTFlag, TranspositionTable};

use super::ordering::{
    HistoryTable, KillerMoves, MAX_MOVES, captured_role, pick_next_move, score_moves,
    score_tactical_move,
};
use super::pv::PvTable;
use super::types::{
    DRAW_SCORE, INFINITY, MATE_SCORE, MATE_THRESHOLD, MAX_PLY, score_from_tt, score_to_tt,
};

const DELTA_MARGIN: i32 = 600;
const DELTA_PIECE_SCALE: i32 = 4;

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

/// Per-thread mutable search state used during a single `Searcher::search` call.
pub(super) struct SearchWorker {
    pub(super) tt: Arc<TranspositionTable>,
    pub(super) evaluator: Evaluator,
    pub(super) killers: KillerMoves,
    pub(super) history: HistoryTable,
    pub(super) pv: PvTable,
    pub(super) hash_stack: Vec<u64>,
    pub(super) root_history_len: usize,
    pub(super) external_stop: Arc<AtomicBool>,
    pub(super) internal_stop: Arc<AtomicBool>,
    pub(super) start_time: Instant,
    pub(super) time_limit: Option<Duration>,
    pub(super) node_limit: Option<u64>,
    pub(super) global_nodes: Arc<AtomicU64>,
    pub(super) local_nodes: u64,
    pub(super) flushed_nodes: u64,
    pub(super) check_interval: u64,
    pub(super) seldepth: u32,
    pub(super) aborted: bool,
    pub(super) allow_time_abort: bool,
}

impl SearchWorker {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        tt: Arc<TranspositionTable>,
        evaluator: Evaluator,
        history: &[u64],
        root_hash: u64,
        external_stop: Arc<AtomicBool>,
        internal_stop: Arc<AtomicBool>,
        start_time: Instant,
        time_limit: Option<Duration>,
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

        let check_interval = node_limit.map_or(1024, |limit| (limit / 8).clamp(1, 1024));

        Self {
            tt,
            evaluator,
            killers: KillerMoves::new(),
            history: HistoryTable::new(),
            pv: PvTable::new(),
            hash_stack,
            root_history_len,
            external_stop,
            internal_stop,
            start_time,
            time_limit,
            node_limit,
            global_nodes,
            local_nodes: 0,
            flushed_nodes: 0,
            check_interval,
            seldepth: 0,
            aborted: false,
            allow_time_abort: false,
        }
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

    /// Poll external/internal stop flags, node cap, and time budget.
    pub(super) fn poll_limits(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.external_stop.load(Ordering::Relaxed) || self.internal_stop.load(Ordering::Relaxed)
        {
            self.aborted = true;
            return true;
        }
        if let Some(limit) = self.node_limit
            && self.total_nodes() >= limit
        {
            self.aborted = true;
            self.internal_stop.store(true, Ordering::Relaxed);
            return true;
        }
        if self.allow_time_abort
            && self
                .time_limit
                .is_some_and(|limit| self.start_time.elapsed() >= limit)
        {
            self.aborted = true;
            self.internal_stop.store(true, Ordering::Relaxed);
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
    fn is_repetition(&self, hash: u64, halfmoves: u32) -> bool {
        let len = self.hash_stack.len();
        if len < 3 || halfmoves < 2 {
            return false;
        }
        let earliest = (len - 1).saturating_sub(halfmoves as usize);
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
        if self.poll_limits() {
            return RootOutcome {
                best_move: None,
                score: 0,
                pv: Vec::new(),
            };
        }

        let root_hash = self.hash_stack[self.root_history_len];
        let tt_move = preferred_move
            .map(PackedMove::from_move)
            .or_else(|| self.tt.probe(root_hash).map(|e| e.best_move))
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

        let mut scores = [0i32; MAX_MOVES];
        score_moves(
            &legals,
            &mut scores,
            pos.turn(),
            tt_move,
            0,
            &self.killers,
            &self.history,
        );

        let alpha0 = alpha;
        let in_check = pos.is_check();
        let mut best_score = -INFINITY;
        let mut best_move: Option<Move> = None;

        let count = legals.len().min(MAX_MOVES);
        for i in 0..count {
            pick_next_move(&mut legals, &mut scores, i);
            let mv = legals[i].clone();

            let mut child_pos = pos.clone();
            child_pos.play_unchecked(&mv);
            let child_hash = position_hash(&child_pos);
            self.hash_stack.push(child_hash);

            let score = if i == 0 {
                -self.negamax(&child_pos, depth - 1, -beta, -alpha, 1, true, true)
            } else {
                let gives_check = child_pos.is_check();
                let reduction = calculate_lmr_reduction(depth, i, &mv, in_check, gives_check);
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
                );
                if !self.aborted && reduction > 0 && s > alpha {
                    s = -self.negamax(&child_pos, depth - 1, -alpha - 1, -alpha, 1, false, true);
                }
                if !self.aborted && s > alpha {
                    s = -self.negamax(&child_pos, depth - 1, -beta, -alpha, 1, true, true);
                }
                s
            };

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
                self.pv.update(0, &mv);
            }

            if alpha >= beta {
                break;
            }
        }

        // Only write root TT when searching the full root set (not an excluded MultiPV pass).
        if excluded.is_empty()
            && let Some(ref bm) = best_move
        {
            let flag = if best_score >= beta {
                TTFlag::LowerBound
            } else if best_score <= alpha0 {
                TTFlag::UpperBound
            } else {
                TTFlag::Exact
            };
            self.tt.store(
                root_hash,
                PackedMove::from_move(bm),
                depth.clamp(0, i32::from(i8::MAX)) as i8,
                score_to_tt(best_score, 0),
                flag,
            );
        }

        RootOutcome {
            best_move,
            score: best_score,
            pv: self.pv.root_pv(),
        }
    }

    /// Root search used when `randomness > 0`: computes exact scores for the top `num_pvs`
    /// moves and every move within `randomness` centipawns of the best move, pruning worse
    /// moves with alpha-beta.
    pub(super) fn search_root_candidates(
        &mut self,
        pos: &Chess,
        root_moves: &[Move],
        depth: i32,
        randomness: u32,
        num_pvs: usize,
        prev_order: &[Move],
    ) -> Vec<RootCandidate> {
        let mut legals = shakmaty::MoveList::new();
        for mv in prev_order {
            if root_moves.iter().any(|r| r == mv) {
                legals.push(mv.clone());
            }
        }
        for mv in root_moves {
            if !legals.iter().any(|existing| existing == mv) {
                legals.push(mv.clone());
            }
        }

        let mut candidates: Vec<RootCandidate> = Vec::with_capacity(legals.len());
        let window = randomness as i32;

        for mv in &legals {
            if self.poll_limits() {
                return Vec::new();
            }

            let low = if candidates.len() < num_pvs {
                -INFINITY
            } else {
                let best = candidates[0].score;
                let nth = candidates[num_pvs - 1].score;
                (nth.min(best.saturating_sub(window)) - 1).max(-INFINITY)
            };

            self.pv.clear_ply(1);
            let mut child_pos = pos.clone();
            child_pos.play_unchecked(mv);
            let child_hash = position_hash(&child_pos);
            self.hash_stack.push(child_hash);

            let score = -self.negamax(&child_pos, depth - 1, -INFINITY, -low, 1, true, true);

            self.hash_stack.pop();

            if self.aborted {
                return Vec::new();
            }

            if score > low || candidates.len() < num_pvs {
                self.pv.update(0, mv);
                candidates.push(RootCandidate {
                    mv: mv.clone(),
                    score,
                    pv: self.pv.root_pv(),
                });
                candidates.sort_by_key(|a| std::cmp::Reverse(a.score));
            }
        }

        candidates
    }

    /// Core alpha-beta negamax with TT, check extension, NMP, PVS, and LMR.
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
    ) -> i32 {
        if self.tick_node() {
            return 0;
        }
        if ply as u32 > self.seldepth {
            self.seldepth = ply as u32;
        }
        self.pv.clear_ply(ply);

        let hash = self.hash_stack[self.hash_stack.len() - 1];

        // Draw detection at interior nodes.
        if ply > 0 {
            if is_insufficient_material(pos) || self.is_repetition(hash, pos.halfmoves()) {
                return DRAW_SCORE;
            }
            if pos.halfmoves() >= 100 && (!pos.is_check() || !pos.legal_moves().is_empty()) {
                return DRAW_SCORE;
            }

            // Mate distance pruning.
            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        if ply >= MAX_PLY {
            return self.evaluator.evaluate(pos);
        }

        let in_check = pos.is_check();
        if in_check && ply + 1 < MAX_PLY {
            depth += 1;
        }

        // Single TT probe per node (uses extended depth so probe and store match).
        let tt_entry = self.tt.probe(hash);
        let tt_move = tt_entry.map_or(PackedMove::NONE, |e| e.best_move);
        if !is_pv
            && ply > 0
            && depth > 0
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

        if depth <= 0 {
            return self.quiescence(pos, alpha, beta, ply, is_pv);
        }

        // Null-move pruning (skip in PV, in check, consecutive null moves, or pawn-only endgames).
        if !is_pv
            && !in_check
            && allow_null
            && depth >= 3
            && ply > 0
            && has_non_pawn_material(pos)
            && let Ok(null_pos) = pos.clone().swap_turn()
        {
            let reduction = 3 + depth / 6;
            let null_depth = (depth - 1 - reduction).max(0);
            let null_hash = position_hash(&null_pos);
            self.hash_stack.push(null_hash);

            let null_score = -self.negamax(
                &null_pos,
                null_depth,
                -beta,
                -beta + 1,
                ply + 1,
                false,
                false,
            );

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

        let mut legals = pos.legal_moves();
        if legals.is_empty() {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                DRAW_SCORE
            };
        }

        let mut scores = [0i32; MAX_MOVES];
        let side = pos.turn();
        score_moves(
            &legals,
            &mut scores,
            side,
            tt_move,
            ply,
            &self.killers,
            &self.history,
        );

        let alpha0 = alpha;
        let mut best_score = -INFINITY;
        let mut best_move = PackedMove::NONE;
        let mut tried_quiets = [0usize; MAX_MOVES];
        let mut quiet_count = 0usize;

        let count = legals.len().min(MAX_MOVES);
        for i in 0..count {
            pick_next_move(&mut legals, &mut scores, i);
            let mv = &legals[i];
            let is_quiet = !mv.is_capture() && !mv.is_promotion();

            let mut child_pos = pos.clone();
            child_pos.play_unchecked(mv);
            let child_hash = position_hash(&child_pos);
            self.hash_stack.push(child_hash);

            let score = if i == 0 {
                -self.negamax(&child_pos, depth - 1, -beta, -alpha, ply + 1, is_pv, true)
            } else {
                let gives_check = child_pos.is_check();
                let reduction = calculate_lmr_reduction(depth, i, mv, in_check, gives_check);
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
                    );
                }

                // Re-search with full window at PV nodes if null-window failed high.
                if !self.aborted && is_pv && s > alpha {
                    s = -self.negamax(&child_pos, depth - 1, -beta, -alpha, ply + 1, true, true);
                }
                s
            };

            self.hash_stack.pop();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = PackedMove::from_move(mv);
            }

            if score > alpha {
                alpha = score;
                if is_pv {
                    self.pv.update(ply, mv);
                }
            }

            if alpha >= beta {
                if !in_check && is_quiet {
                    self.killers.add(mv, ply);
                    self.history.add(side, mv, depth);
                    for &prev_idx in &tried_quiets[..quiet_count] {
                        self.history.penalize(side, &legals[prev_idx], depth);
                    }
                }
                break;
            }

            if is_quiet && quiet_count < MAX_MOVES {
                tried_quiets[quiet_count] = i;
                quiet_count += 1;
            }
        }

        let flag = if best_score >= beta {
            TTFlag::LowerBound
        } else if best_score <= alpha0 {
            TTFlag::UpperBound
        } else {
            TTFlag::Exact
        };
        self.tt.store(
            hash,
            best_move,
            depth.clamp(0, i32::from(i8::MAX)) as i8,
            score_to_tt(best_score, ply),
            flag,
        );

        best_score
    }

    /// Quiescence search: fail-soft tactical search with proper in-check handling,
    /// MVV-LVA ordering, delta pruning, and TT caching.
    fn quiescence(
        &mut self,
        pos: &Chess,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        is_pv: bool,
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
        if pos.halfmoves() >= 100 && (!pos.is_check() || !pos.legal_moves().is_empty()) {
            return DRAW_SCORE;
        }
        if ply >= MAX_PLY {
            return self.evaluator.evaluate(pos);
        }

        let hash = position_hash(pos);
        let tt_entry = self.tt.probe(hash);
        let tt_move = tt_entry.map_or(PackedMove::NONE, |e| e.best_move);
        if !is_pv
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

        let in_check = pos.is_check();
        let alpha0 = alpha;
        let mut stand_pat = -INFINITY;
        let mut best_score = -INFINITY;

        if !in_check {
            stand_pat = self.evaluator.evaluate(pos);
            if stand_pat >= beta {
                return stand_pat;
            }
            best_score = stand_pat;
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let legals = pos.legal_moves();
        if in_check && legals.is_empty() {
            return -MATE_SCORE + ply as i32;
        }

        // Collect & score either all evasions (when in check) or captures + promotions.
        let mut candidates = [(0usize, 0i32); MAX_MOVES];
        let mut n_candidates = 0usize;
        for (idx, mv) in legals.iter().enumerate().take(MAX_MOVES) {
            if !in_check && !mv.is_capture() && !mv.is_promotion() {
                continue;
            }
            candidates[n_candidates] = (idx, score_tactical_move(mv, tt_move));
            n_candidates += 1;
        }

        let mut best_move = PackedMove::NONE;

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

            let mut child_pos = pos.clone();
            child_pos.play_unchecked(mv);

            // Delta pruning: skip hopeless captures unless in check, promoting, or giving check.
            if !in_check && !mv.is_promotion() && !child_pos.is_check() {
                let gain = captured_role(mv).map_or(0, piece_value) * DELTA_PIECE_SCALE;
                if stand_pat + gain + DELTA_MARGIN < alpha {
                    continue;
                }
            }

            let score = -self.quiescence(&child_pos, -beta, -alpha, ply + 1, is_pv);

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
        self.tt
            .store(hash, best_move, 0, score_to_tt(best_score, ply), flag);

        best_score
    }
}

#[inline]
fn has_non_pawn_material(pos: &Chess) -> bool {
    let board = pos.board();
    let non_pawns = board.knights() | board.bishops() | board.rooks() | board.queens();
    (non_pawns & pos.us()) != Bitboard::EMPTY
}

#[inline]
fn calculate_lmr_reduction(
    depth: i32,
    move_index: usize,
    mv: &Move,
    in_check: bool,
    gives_check: bool,
) -> i32 {
    if depth < 3
        || move_index < 4
        || mv.is_capture()
        || mv.is_promotion()
        || in_check
        || gives_check
    {
        0
    } else {
        1 + (move_index / 8) as i32
    }
}
