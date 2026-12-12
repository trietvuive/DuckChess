//! Searcher: iterative deepening driver, aspiration windows, MultiPV, soft/hard
//! time management, fast randomness, and Lazy SMP coordination.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use shakmaty::{Chess, Color, Move, Position};

use crate::engine::eval::{EvalKind, Evaluator};
use crate::engine::position_hash;
use crate::engine::tt::{DEFAULT_HASH_MB, MAX_HASH_MB, MIN_HASH_MB, TranspositionTable};

use super::corrhist::CorrectionHistory;
use super::negamax::{SearchWorker, Window};
use super::types::{
    DEFAULT_MOVE_OVERHEAD_MS, DRAW_SCORE, INFINITY, MATE_SCORE, MATE_THRESHOLD, MAX_DEPTH,
    MAX_MOVE_OVERHEAD_MS, MAX_MULTI_PV, MAX_RANDOMNESS, MAX_THREADS, MIN_MOVE_OVERHEAD_MS,
    PonderControl, Score, SearchInfo, SearchLimits, SearchResult,
};

const EMERGENCY_USABLE_MS: u64 = 20;
const EMERGENCY_HARD_CAP_MS: u64 = 5;
const MIN_HELPER_BUDGET: Duration = Duration::from_millis(10);

/// Soft and hard time limits for a single search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeBudget {
    pub optimal: Duration,
    pub soft: Duration,
    pub hard: Duration,
    pub emergency: bool,
}

/// Stateful search engine holding transposition table and search configuration.
pub struct Searcher {
    tt: Arc<TranspositionTable>,
    evaluator: Evaluator,
    corr_hist: Option<Box<CorrectionHistory>>,
    num_threads: usize,
    multi_pv: usize,
    randomness: u32,
    move_overhead_ms: u64,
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
            corr_hist: Some(Box::new(CorrectionHistory::new())),
            num_threads: 1,
            multi_pv: 1,
            randomness: 0,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        if let Some(ref mut corr_hist) = self.corr_hist {
            corr_hist.clear();
        }
    }

    pub fn set_hash_mb(&mut self, size_mb: usize) {
        let clamped = size_mb.clamp(MIN_HASH_MB, MAX_HASH_MB);
        if clamped != self.tt.size_mb() {
            // Drop the previous table before allocating the new one so large hash
            // resizes do not transiently double peak RAM.
            if self.tt.size_mb() > MIN_HASH_MB && clamped > MIN_HASH_MB {
                self.tt = Arc::new(TranspositionTable::new(MIN_HASH_MB));
            }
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

    pub fn set_move_overhead_ms(&mut self, overhead_ms: u64) {
        self.move_overhead_ms = overhead_ms.clamp(MIN_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS);
    }

    #[must_use]
    pub const fn move_overhead_ms(&self) -> u64 {
        self.move_overhead_ms
    }

    pub fn set_eval_kind(&mut self, kind: EvalKind) {
        if kind != self.evaluator.backend() {
            self.evaluator.set_backend(kind);
            if let Some(ref mut corr_hist) = self.corr_hist {
                corr_hist.clear();
            }
        }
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

    /// Compute the optimal per-move time allocation from UCI time controls using the
    /// default move overhead (`DEFAULT_MOVE_OVERHEAD_MS`), if any.
    #[must_use]
    pub fn calculate_time(limits: &SearchLimits, side: Color) -> Option<Duration> {
        Self::calculate_time_budget_with_overhead(limits, side, DEFAULT_MOVE_OVERHEAD_MS, 0)
            .map(|b| b.optimal)
    }

    /// Compute `(optimal, soft, hard, emergency)` time limits using this searcher's
    /// configured `Move Overhead` and `Randomness`.
    #[must_use]
    pub fn calculate_time_budget(&self, limits: &SearchLimits, side: Color) -> Option<TimeBudget> {
        Self::calculate_time_budget_with_overhead(
            limits,
            side,
            self.move_overhead_ms,
            self.randomness,
        )
    }

    /// Compute `(optimal, soft, hard, emergency)` time limits from UCI time controls
    /// with an explicit `move_overhead_ms` safety buffer.
    #[must_use]
    pub fn calculate_time_budget_with_overhead(
        limits: &SearchLimits,
        side: Color,
        move_overhead_ms: u64,
        randomness: u32,
    ) -> Option<TimeBudget> {
        if limits.infinite {
            return None;
        }
        if let Some(mt) = limits.movetime {
            if mt.is_zero() {
                return Some(TimeBudget {
                    optimal: Duration::ZERO,
                    soft: Duration::ZERO,
                    hard: Duration::ZERO,
                    emergency: true,
                });
            }
            // Reserve a small tail for the final-depth randomness scout pass when enabled.
            let soft = if randomness > 0 {
                let ms = u64::try_from(mt.as_millis()).unwrap_or(u64::MAX);
                Duration::from_millis(((ms * 75) / 100).max(1))
            } else {
                mt
            };
            return Some(TimeBudget {
                optimal: mt,
                soft,
                hard: mt,
                emergency: false,
            });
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

        let time_ms = u64::try_from(time.as_millis()).unwrap_or(u64::MAX);
        let inc_ms = u64::try_from(inc.as_millis()).unwrap_or(u64::MAX);
        let overhead_ms = move_overhead_ms.clamp(MIN_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS);
        let usable_ms = time_ms.saturating_sub(overhead_ms);

        // Emergency low-clock mode: complete depth 1 and play immediately so we never flag.
        if usable_ms <= EMERGENCY_USABLE_MS {
            let hard_ms = usable_ms.min(EMERGENCY_HARD_CAP_MS);
            return Some(TimeBudget {
                optimal: Duration::from_millis(hard_ms),
                soft: Duration::ZERO,
                hard: Duration::from_millis(hard_ms),
                emergency: true,
            });
        }

        // Strict per-move hard cap leaving a guaranteed safety reserve on top of move overhead.
        let max_hard_ms = if let Some(mtg) = limits.movestogo {
            let m = u64::from(mtg.max(1));
            if m == 1 {
                (usable_ms * 60) / 100
            } else {
                (usable_ms / m.min(5)).min((usable_ms * 45) / 100)
            }
        } else if inc_ms == 0 {
            // Sudden death: never risk more than 25% of usable clock on a single move.
            usable_ms / 4
        } else {
            // Increment games: keep at least 60% of usable clock in reserve (increment arrives after move).
            (usable_ms * 40) / 100
        }
        .max(1);

        let divisor = if let Some(mtg) = limits.movestogo {
            u64::from(mtg.max(1)).saturating_add(1)
        } else if inc_ms == 0 {
            if usable_ms < 3_000 {
                38
            } else if usable_ms < 10_000 {
                32
            } else {
                28
            }
        } else {
            34
        };

        let inc_bonus = (inc_ms.saturating_mul(3)) / 4;
        let optimal_ms = (usable_ms / divisor)
            .saturating_add(inc_bonus)
            .min(max_hard_ms)
            .max(1);

        let soft_ms = ((optimal_ms.saturating_mul(70)) / 100)
            .min(max_hard_ms)
            .max(1);

        let hard_ms = ((optimal_ms.saturating_mul(22)) / 10)
            .min(max_hard_ms)
            .max(soft_ms);

        Some(TimeBudget {
            optimal: Duration::from_millis(optimal_ms),
            soft: Duration::from_millis(soft_ms),
            hard: Duration::from_millis(hard_ms),
            emergency: false,
        })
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
        on_info: F,
    ) -> SearchResult {
        self.search_with_ponder(pos, history, limits, stop, None, on_info)
    }

    /// Run iterative deepening search with optional UCI [`PonderControl`].
    ///
    /// When `ponder` is `Some` and not yet hit, time limits remain suspended so the
    /// engine keeps searching on the opponent's clock. Once [`PonderControl::hit`]
    /// is called, the precomputed `TimeBudget` activates seamlessly measured from
    /// the hit timestamp without restarting the search.
    pub fn search_with_ponder<F: FnMut(&SearchInfo)>(
        &mut self,
        pos: &Chess,
        history: &[u64],
        limits: &SearchLimits,
        stop: Arc<AtomicBool>,
        ponder: Option<Arc<PonderControl>>,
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
        let time_budget = self.calculate_time_budget(limits, pos.turn());
        let hard_limit = time_budget.map(|b| b.hard);
        let emergency = time_budget.is_some_and(|b| b.emergency);
        let max_depth = limits.depth.map_or(MAX_DEPTH, |d| d.clamp(1, MAX_DEPTH));
        let root_hash = position_hash(pos);
        let internal_stop = Arc::new(AtomicBool::new(false));
        let helper_stop = Arc::new(AtomicBool::new(false));
        let global_nodes = Arc::new(AtomicU64::new(0));

        let corr_hist = self
            .corr_hist
            .take()
            .unwrap_or_else(|| Box::new(CorrectionHistory::new()));

        let mut main_worker = Box::new(SearchWorker::new(
            Arc::clone(&self.tt),
            self.evaluator,
            pos,
            history,
            root_hash,
            corr_hist,
            Arc::clone(&stop),
            Arc::clone(&internal_stop),
            Arc::clone(&helper_stop),
            true,
            start_time,
            hard_limit,
            emergency,
            ponder.clone(),
            limits.nodes,
            Arc::clone(&global_nodes),
        ));

        let skip_helpers = time_budget.is_some_and(|b| b.emergency || b.hard < MIN_HELPER_BUDGET);
        let num_helpers = if skip_helpers {
            0
        } else {
            self.num_threads.saturating_sub(1)
        };
        let result = if num_helpers == 0 {
            self.run_main_iterative(
                &mut main_worker,
                pos,
                &root_moves,
                max_depth,
                limits,
                time_budget,
                &mut on_info,
            )
        } else {
            let tt = Arc::clone(&self.tt);
            let evaluator = self.evaluator;
            let node_limit = limits.nodes;

            std::thread::scope(|scope| {
                for helper_idx in 0..num_helpers {
                    let helper_corr_hist = main_worker.corr_hist.clone();
                    let mut helper = Box::new(SearchWorker::new(
                        Arc::clone(&tt),
                        evaluator,
                        pos,
                        history,
                        root_hash,
                        helper_corr_hist,
                        Arc::clone(&stop),
                        Arc::clone(&internal_stop),
                        Arc::clone(&helper_stop),
                        false,
                        start_time,
                        hard_limit,
                        emergency,
                        ponder.clone(),
                        node_limit,
                        Arc::clone(&global_nodes),
                    ));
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
                    time_budget,
                    &mut on_info,
                );
                helper_stop.store(true, Ordering::Relaxed);
                internal_stop.store(true, Ordering::Relaxed);
                res
            })
        };
        self.corr_hist = Some(main_worker.corr_hist);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_main_iterative<F: FnMut(&SearchInfo)>(
        &self,
        worker: &mut SearchWorker,
        pos: &Chess,
        root_moves: &[Move],
        max_depth: u32,
        limits: &SearchLimits,
        time_budget: Option<TimeBudget>,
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
        let mut prev_iter_best_move: Option<Move> = None;
        let mut prev_iter_score: i32 = 0;
        let mut stable_iters: u32 = 0;

        for depth in 1..=max_depth {
            // Allow depth 1 to complete unless externally stopped or node-capped.
            worker.allow_time_abort = depth > 1;
            if worker.poll_limits() {
                break;
            }
            worker.seldepth = 0;

            let mut excluded: Vec<Move> = Vec::with_capacity(num_pvs);
            let mut iter_lines: Vec<(Move, i32, Vec<Move>)> = Vec::with_capacity(num_pvs);

            for pv_idx in 0..num_pvs {
                let prev_score = prev_scores[pv_idx];
                let mut preferred = prev_moves[pv_idx].clone();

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
                        preferred.as_ref(),
                    );
                    if worker.aborted {
                        break None;
                    }
                    if out.score <= alpha && alpha > -INFINITY {
                        beta = (alpha + beta) / 2;
                        alpha = (alpha - delta).max(-INFINITY);
                        delta = (delta * 2).min(INFINITY);
                    } else if out.score >= beta && beta < INFINITY {
                        if out.best_move.is_some() {
                            preferred = out.best_move;
                        }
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

            let best_move_changed = depth >= 2 && prev_iter_best_move.as_ref() != Some(&top_move);
            let score_drop = depth >= 2
                && prev_iter_score.abs() < MATE_THRESHOLD
                && top_score.abs() < MATE_THRESHOLD
                && (prev_iter_score - top_score) >= 30 * worker.margin_scale;

            if best_move_changed {
                stable_iters = 0;
            } else if depth >= 2 {
                stable_iters += 1;
            }
            prev_iter_best_move = Some(top_move.clone());
            prev_iter_score = top_score;

            best_result = SearchResult {
                best_move: Some(top_move),
                ponder_move: top_pv.get(1).cloned(),
                score: top_score,
                depth,
                nodes,
                pv: top_pv,
            };

            if should_stop_on_mate(best_result.score, depth, num_pvs, limits) {
                break;
            }

            // Stop immediately after depth 1 if only one legal move exists (timed/unrestricted
            // games) once the active clock is running (not while pondering on opponent's time).
            if root_moves.len() == 1
                && worker.clock_elapsed().is_some()
                && limits.depth.is_none()
                && limits.nodes.is_none()
                && !limits.infinite
                && limits.mate.is_none()
            {
                break;
            }

            // Time management: while pondering (`clock_elapsed()` is `None`), keep deepening.
            // Once the active clock is running, stop immediately on emergency low clock or hard
            // limit, and scale soft limit by best-move stability/instability (never past hard limit).
            if let Some(budget) = time_budget
                && let Some(clock_elapsed) = worker.clock_elapsed()
            {
                if budget.emergency || clock_elapsed >= budget.hard {
                    break;
                }

                let effective_soft = if limits.movetime.is_some() {
                    budget.soft
                } else {
                    let soft_ms = u64::try_from(budget.soft.as_millis()).unwrap_or(u64::MAX);
                    if best_move_changed && score_drop {
                        Duration::from_millis((soft_ms.saturating_mul(180)) / 100)
                    } else if best_move_changed || score_drop {
                        Duration::from_millis((soft_ms.saturating_mul(140)) / 100)
                    } else if stable_iters >= 6 && depth >= 5 {
                        Duration::from_millis(((soft_ms.saturating_mul(75)) / 100).max(1))
                    } else if stable_iters >= 4 && depth >= 5 {
                        Duration::from_millis(((soft_ms.saturating_mul(82)) / 100).max(1))
                    } else if stable_iters >= 2 && depth >= 5 {
                        Duration::from_millis(((soft_ms.saturating_mul(90)) / 100).max(1))
                    } else {
                        budget.soft
                    }
                    .min(budget.hard)
                };

                if clock_elapsed >= effective_soft {
                    break;
                }
            }
        }

        // Stop Lazy SMP helpers immediately once main iterative deepening finishes.
        worker.helper_stop.store(true, Ordering::Relaxed);

        // Apply fast randomness scout pass once at the final completed depth.
        if self.randomness > 0
            && best_result.depth >= 1
            && root_moves.len() > 1
            && !worker.aborted
            && !time_budget.is_some_and(|b| b.emergency)
            && let Some(ref bm) = best_result.best_move
        {
            worker.allow_time_abort = true;
            if !worker.poll_limits() {
                let candidates = worker.collect_random_candidates(
                    pos,
                    root_moves,
                    best_result.depth as i32,
                    bm,
                    best_result.score,
                    best_result.pv.clone(),
                    self.randomness,
                );
                if !candidates.is_empty() {
                    let chosen = &candidates[rand::random_range(0..candidates.len())];
                    best_result.best_move = Some(chosen.mv.clone());
                    best_result.score = chosen.score;
                    best_result.ponder_move = chosen.pv.get(1).cloned();
                    best_result.pv = chosen.pv.clone();
                }
            }
        }

        // Recover a legal ponder move from the TT if the final PV only contains the best move.
        if best_result.ponder_move.is_none()
            && let Some(ref bm) = best_result.best_move
        {
            let mut next_pos = pos.clone();
            next_pos.play_unchecked(bm);
            let next_hash = position_hash(&next_pos);
            if let Some(entry) = self.tt.probe(next_hash)
                && let Some(pm) = entry.best_move.to_move(&next_pos)
            {
                best_result.ponder_move = Some(pm);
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

        let mut preferred = prev_move.clone();
        loop {
            let out = worker.search_root(
                pos,
                root_moves,
                &[],
                depth as i32,
                Window { alpha, beta },
                preferred.as_ref(),
            );
            if worker.aborted {
                break;
            }
            if out.score <= alpha && alpha > -INFINITY {
                beta = (alpha + beta) / 2;
                alpha = (alpha - delta).max(-INFINITY);
                delta = (delta * 2).min(INFINITY);
            } else if out.score >= beta && beta < INFINITY {
                if out.best_move.is_some() {
                    preferred = out.best_move;
                }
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
