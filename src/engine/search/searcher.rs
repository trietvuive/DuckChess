//! Searcher: iterative deepening driver, aspiration windows, MultiPV, time management,
//! randomness, and Lazy SMP coordination.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use shakmaty::{Chess, Color, Move, Position};

use crate::engine::eval::{EvalKind, Evaluator};
use crate::engine::position_hash;
use crate::engine::tt::{DEFAULT_HASH_MB, MAX_HASH_MB, MIN_HASH_MB, TranspositionTable};

use super::negamax::{SearchWorker, Window};
use super::types::{
    DRAW_SCORE, INFINITY, MATE_SCORE, MATE_THRESHOLD, MAX_DEPTH, MAX_MULTI_PV, MAX_RANDOMNESS,
    MAX_THREADS, Score, SearchInfo, SearchLimits, SearchResult,
};

const MOVE_OVERHEAD_MS: u64 = 25;

/// Stateful search engine holding transposition table and search configuration.
pub struct Searcher {
    tt: Arc<TranspositionTable>,
    evaluator: Evaluator,
    num_threads: usize,
    multi_pv: usize,
    randomness: u32,
}

impl Searcher {
    #[must_use]
    pub fn new() -> Self {
        Self::with_hash_mb(DEFAULT_HASH_MB)
    }

    #[must_use]
    pub fn with_hash_mb(size_mb: usize) -> Self {
        Self {
            tt: Arc::new(TranspositionTable::new(size_mb)),
            evaluator: Evaluator::new(),
            num_threads: 1,
            multi_pv: 1,
            randomness: 0,
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
    }

    pub fn set_hash_mb(&mut self, size_mb: usize) {
        let clamped = size_mb.clamp(MIN_HASH_MB, MAX_HASH_MB);
        if clamped != self.tt.size_mb() {
            self.tt = Arc::new(TranspositionTable::new(clamped));
        }
    }

    #[must_use]
    pub fn hash_mb(&self) -> usize {
        self.tt.size_mb()
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.num_threads = threads.clamp(1, MAX_THREADS);
    }

    #[must_use]
    pub const fn threads(&self) -> usize {
        self.num_threads
    }

    pub fn set_multi_pv(&mut self, multi_pv: usize) {
        self.multi_pv = multi_pv.clamp(1, MAX_MULTI_PV);
    }

    #[must_use]
    pub const fn multi_pv(&self) -> usize {
        self.multi_pv
    }

    pub fn set_randomness(&mut self, cp: u32) {
        self.randomness = cp.min(MAX_RANDOMNESS);
    }

    #[must_use]
    pub const fn randomness(&self) -> u32 {
        self.randomness
    }

    pub fn set_eval_kind(&mut self, kind: EvalKind) {
        self.evaluator.set_backend(kind);
    }

    #[must_use]
    pub const fn eval_kind(&self) -> EvalKind {
        self.evaluator.backend()
    }

    /// Static evaluation (centipawns, side to move).
    #[must_use]
    pub fn evaluate(&self, pos: &Chess) -> i32 {
        self.evaluator.evaluate(pos)
    }

    /// Compute the per-move time allocation from UCI time controls, if any.
    #[must_use]
    pub fn calculate_time(limits: &SearchLimits, side: Color) -> Option<Duration> {
        if limits.infinite {
            return None;
        }
        if let Some(mt) = limits.movetime {
            return Some(mt);
        }

        let time = match side {
            Color::White => limits.wtime,
            Color::Black => limits.btime,
        }?;
        let inc = match side {
            Color::White => limits.winc,
            Color::Black => limits.binc,
        }
        .unwrap_or(Duration::ZERO);

        let moves_to_go = u64::from(limits.movestogo.unwrap_or(30).max(1));
        let time_ms = u64::try_from(time.as_millis()).unwrap_or(u64::MAX);
        let inc_ms = u64::try_from(inc.as_millis()).unwrap_or(u64::MAX);

        let usable_ms = time_ms.saturating_sub(MOVE_OVERHEAD_MS).max(1);
        let alloc_ms = (usable_ms / moves_to_go + inc_ms / 2)
            .min(usable_ms / 2)
            .max(1);
        Some(Duration::from_millis(alloc_ms))
    }

    /// Convenience search wrapper with empty history, fresh stop flag, and no info callback.
    pub fn search_simple(&mut self, pos: &Chess, limits: &SearchLimits) -> SearchResult {
        let stop = Arc::new(AtomicBool::new(false));
        self.search(pos, &[], limits, stop, |_| {})
    }

    /// Run iterative deepening search on `pos` with game `history` hashes, `limits`,
    /// external `stop` flag (never reset by `Searcher`), and progress callback `on_info`.
    pub fn search<F: FnMut(&SearchInfo)>(
        &mut self,
        pos: &Chess,
        history: &[u64],
        limits: &SearchLimits,
        stop: Arc<AtomicBool>,
        mut on_info: F,
    ) -> SearchResult {
        let all_legals = pos.legal_moves();
        let root_moves: Vec<Move> = if limits.searchmoves.is_empty() {
            all_legals.into_iter().collect()
        } else {
            all_legals
                .into_iter()
                .filter(|mv| limits.searchmoves.iter().any(|sm| sm == mv))
                .collect()
        };

        if root_moves.is_empty() {
            let terminal_score = if pos.is_check() {
                -MATE_SCORE
            } else {
                DRAW_SCORE
            };
            return SearchResult {
                best_move: None,
                ponder_move: None,
                score: terminal_score,
                depth: 0,
                nodes: 0,
                pv: Vec::new(),
            };
        }

        self.tt.new_search();

        let start_time = Instant::now();
        let time_limit = Self::calculate_time(limits, pos.turn());
        let max_depth = limits.depth.map_or(MAX_DEPTH, |d| d.clamp(1, MAX_DEPTH));
        let root_hash = position_hash(pos);
        let internal_stop = Arc::new(AtomicBool::new(false));
        let global_nodes = Arc::new(AtomicU64::new(0));

        let mut main_worker = SearchWorker::new(
            Arc::clone(&self.tt),
            self.evaluator,
            history,
            root_hash,
            Arc::clone(&stop),
            Arc::clone(&internal_stop),
            start_time,
            time_limit,
            limits.nodes,
            Arc::clone(&global_nodes),
        );

        let num_helpers = self.num_threads.saturating_sub(1);
        if num_helpers == 0 {
            self.run_main_iterative(
                &mut main_worker,
                pos,
                &root_moves,
                max_depth,
                limits,
                &mut on_info,
            )
        } else {
            let tt = Arc::clone(&self.tt);
            let evaluator = self.evaluator;
            let node_limit = limits.nodes;

            std::thread::scope(|scope| {
                for helper_idx in 0..num_helpers {
                    let mut helper = SearchWorker::new(
                        Arc::clone(&tt),
                        evaluator,
                        history,
                        root_hash,
                        Arc::clone(&stop),
                        Arc::clone(&internal_stop),
                        start_time,
                        time_limit,
                        node_limit,
                        Arc::clone(&global_nodes),
                    );
                    let helper_pos = pos.clone();
                    let helper_moves = root_moves.clone();
                    let thread_id = helper_idx + 1;

                    scope.spawn(move || {
                        run_helper_iterative(
                            &mut helper,
                            &helper_pos,
                            &helper_moves,
                            max_depth,
                            thread_id,
                        );
                    });
                }

                let res = self.run_main_iterative(
                    &mut main_worker,
                    pos,
                    &root_moves,
                    max_depth,
                    limits,
                    &mut on_info,
                );
                internal_stop.store(true, Ordering::Relaxed);
                res
            })
        }
    }

    fn run_main_iterative<F: FnMut(&SearchInfo)>(
        &self,
        worker: &mut SearchWorker,
        pos: &Chess,
        root_moves: &[Move],
        max_depth: u32,
        limits: &SearchLimits,
        on_info: &mut F,
    ) -> SearchResult {
        let num_pvs = self.multi_pv.clamp(1, root_moves.len());
        let mut best_result = SearchResult {
            best_move: Some(root_moves[0].clone()),
            ponder_move: None,
            score: 0,
            depth: 0,
            nodes: 0,
            pv: vec![root_moves[0].clone()],
        };

        let mut prev_scores: Vec<i32> = vec![0; num_pvs];
        let mut prev_moves: Vec<Option<Move>> = vec![None; num_pvs];
        let mut prev_order: Vec<Move> = Vec::new();
        let mut final_candidates: Vec<(Move, i32, Vec<Move>)> = Vec::new();

        for depth in 1..=max_depth {
            // Allow depth 1 to complete unless externally stopped or node-capped.
            worker.allow_time_abort = depth > 1;
            if worker.poll_limits() {
                break;
            }
            worker.seldepth = 0;

            if self.randomness > 0 {
                let candidates = worker.search_root_candidates(
                    pos,
                    root_moves,
                    depth as i32,
                    self.randomness,
                    num_pvs,
                    &prev_order,
                );
                if worker.aborted || candidates.is_empty() {
                    break;
                }

                prev_order = candidates.iter().map(|c| c.mv.clone()).collect();
                let top_score = candidates[0].score;
                let top_pv = candidates[0].pv.clone();
                let top_move = candidates[0].mv.clone();

                let elapsed = worker.start_time.elapsed();
                let nodes = worker.total_nodes();
                let nps = compute_nps(nodes, elapsed);
                let hashfull = self.tt.hashfull();

                for (idx, cand) in candidates.iter().take(num_pvs).enumerate() {
                    let info = SearchInfo {
                        depth,
                        seldepth: worker.seldepth.max(depth),
                        multipv: idx + 1,
                        score: Score::from_raw(cand.score),
                        nodes,
                        nps,
                        hashfull,
                        time: elapsed,
                        pv: cand.pv.clone(),
                    };
                    on_info(&info);
                }

                final_candidates = candidates
                    .into_iter()
                    .map(|c| (c.mv, c.score, c.pv))
                    .collect();

                best_result = SearchResult {
                    best_move: Some(top_move),
                    ponder_move: top_pv.get(1).cloned(),
                    score: top_score,
                    depth,
                    nodes,
                    pv: top_pv,
                };
            } else {
                let mut excluded: Vec<Move> = Vec::with_capacity(num_pvs);
                let mut iter_lines: Vec<(Move, i32, Vec<Move>)> = Vec::with_capacity(num_pvs);

                for pv_idx in 0..num_pvs {
                    let prev_score = prev_scores[pv_idx];
                    let preferred = prev_moves[pv_idx].as_ref();

                    let mut delta = 50;
                    let (mut alpha, mut beta) = if depth >= 4 && prev_score.abs() < MATE_THRESHOLD {
                        (
                            (prev_score - delta).max(-INFINITY),
                            (prev_score + delta).min(INFINITY),
                        )
                    } else {
                        (-INFINITY, INFINITY)
                    };

                    let outcome = loop {
                        let out = worker.search_root(
                            pos,
                            root_moves,
                            &excluded,
                            depth as i32,
                            Window { alpha, beta },
                            preferred,
                        );
                        if worker.aborted {
                            break None;
                        }
                        if out.score <= alpha && alpha > -INFINITY {
                            beta = (alpha + beta) / 2;
                            alpha = (alpha - delta).max(-INFINITY);
                            delta = (delta * 2).min(INFINITY);
                        } else if out.score >= beta && beta < INFINITY {
                            beta = (beta + delta).min(INFINITY);
                            delta = (delta * 2).min(INFINITY);
                        } else {
                            break Some(out);
                        }
                    };

                    let Some(out) = outcome else {
                        break;
                    };
                    let Some(mv) = out.best_move else {
                        break;
                    };

                    prev_scores[pv_idx] = out.score;
                    prev_moves[pv_idx] = Some(mv.clone());
                    excluded.push(mv.clone());
                    iter_lines.push((mv, out.score, out.pv));
                }

                if worker.aborted || iter_lines.len() < num_pvs {
                    break;
                }

                iter_lines.sort_by_key(|a| std::cmp::Reverse(a.1));
                let elapsed = worker.start_time.elapsed();
                let nodes = worker.total_nodes();
                let nps = compute_nps(nodes, elapsed);
                let hashfull = self.tt.hashfull();

                for (idx, (mv, score, pv)) in iter_lines.iter().enumerate() {
                    prev_scores[idx] = *score;
                    prev_moves[idx] = Some(mv.clone());
                    let info = SearchInfo {
                        depth,
                        seldepth: worker.seldepth.max(depth),
                        multipv: idx + 1,
                        score: Score::from_raw(*score),
                        nodes,
                        nps,
                        hashfull,
                        time: elapsed,
                        pv: pv.clone(),
                    };
                    on_info(&info);
                }

                let (top_move, top_score, top_pv) = iter_lines.remove(0);
                best_result = SearchResult {
                    best_move: Some(top_move),
                    ponder_move: top_pv.get(1).cloned(),
                    score: top_score,
                    depth,
                    nodes,
                    pv: top_pv,
                };
            }

            if should_stop_on_mate(best_result.score, depth, num_pvs, limits) {
                break;
            }
        }

        // Apply randomness once on the final completed depth's candidate pool.
        if self.randomness > 0 && !final_candidates.is_empty() {
            let best_score = final_candidates[0].1;
            let threshold = best_score.saturating_sub(self.randomness as i32);
            let eligible: Vec<&(Move, i32, Vec<Move>)> = final_candidates
                .iter()
                .filter(|(_, s, _)| *s >= threshold)
                .collect();
            if !eligible.is_empty() {
                let chosen = eligible[rand::random_range(0..eligible.len())];
                best_result.best_move = Some(chosen.0.clone());
                best_result.score = chosen.1;
                best_result.ponder_move = chosen.2.get(1).cloned();
                best_result.pv = chosen.2.clone();
            }
        }

        worker.flush_nodes();
        best_result.nodes = worker.total_nodes();
        best_result
    }
}

impl Default for Searcher {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper thread iterative deepening loop for Lazy SMP with depth diversity.
fn run_helper_iterative(
    worker: &mut SearchWorker,
    pos: &Chess,
    root_moves: &[Move],
    max_depth: u32,
    thread_id: usize,
) {
    worker.allow_time_abort = true;
    let mut prev_score: i32 = 0;
    let mut prev_move: Option<Move> = None;

    for depth in 1..=max_depth {
        if worker.poll_limits() {
            break;
        }
        // Stagger depths across helpers to diversify tree exploration.
        if depth > 1 && (depth as usize + thread_id).is_multiple_of(3) {
            continue;
        }

        let mut delta = 50;
        let (mut alpha, mut beta) = if depth >= 4 && prev_score.abs() < MATE_THRESHOLD {
            (
                (prev_score - delta).max(-INFINITY),
                (prev_score + delta).min(INFINITY),
            )
        } else {
            (-INFINITY, INFINITY)
        };

        loop {
            let out = worker.search_root(
                pos,
                root_moves,
                &[],
                depth as i32,
                Window { alpha, beta },
                prev_move.as_ref(),
            );
            if worker.aborted {
                break;
            }
            if out.score <= alpha && alpha > -INFINITY {
                beta = (alpha + beta) / 2;
                alpha = (alpha - delta).max(-INFINITY);
                delta = (delta * 2).min(INFINITY);
            } else if out.score >= beta && beta < INFINITY {
                beta = (beta + delta).min(INFINITY);
                delta = (delta * 2).min(INFINITY);
            } else {
                prev_score = out.score;
                prev_move = out.best_move;
                break;
            }
        }
    }

    worker.flush_nodes();
}

fn should_stop_on_mate(score: i32, depth: u32, num_pvs: usize, limits: &SearchLimits) -> bool {
    if let Some(target_mate) = limits.mate
        && let Score::Mate(m) = Score::from_raw(score)
        && m > 0
        && (m as u32) <= target_mate
    {
        return true;
    }
    num_pvs == 1 && !limits.infinite && score.abs() >= MATE_SCORE - depth as i32
}

fn compute_nps(nodes: u64, elapsed: Duration) -> u64 {
    let secs = elapsed.as_secs_f64();
    if secs > 0.0 {
        (nodes as f64 / secs) as u64
    } else {
        0
    }
}
