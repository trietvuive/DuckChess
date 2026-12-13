//! Searcher: iterative deepening driver, aspiration windows, MultiPV, soft/hard
//! time management, fast randomness, and Lazy SMP coordination.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use shakmaty::{Chess, Color, Move};

use crate::engine::board::{FastMove, FastMoveList, FastPos};
use crate::engine::eval::{EvalKind, Evaluator};
use crate::engine::tt::{DEFAULT_HASH_MB, MAX_HASH_MB, MIN_HASH_MB, TranspositionTable};

use super::negamax::{SearchContext, SearchWorker, Window};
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

/// Completed search summary contributed by a Lazy SMP worker for best-thread voting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreadVoteCandidate {
    pub completed_depth: u32,
    pub seldepth: u32,
    pub score: i32,
    pub best_move: Move,
    pub pv: Vec<Move>,
}

/// Varied `(period, phase)` depth-skip schedule per helper index (`thread_id - 1`).
///
/// Uses periods across `[2, 3, 4, 5, 6, 7]` with staggered phases so helpers explore
/// distinct depth progressions instead of mirroring every 3 threads.
const HELPER_SKIP_SCHEDULE: [(usize, usize); 20] = [
    (2, 0),
    (3, 0),
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 2),
    (3, 1),
    (4, 2),
    (5, 2),
    (2, 1),
    (6, 3),
    (7, 3),
    (4, 3),
    (5, 3),
    (6, 4),
    (7, 4),
    (3, 2),
    (5, 4),
    (6, 5),
    (7, 1),
];

#[inline]
const fn should_helper_skip_depth(depth: u32, thread_id: usize) -> bool {
    if depth <= 1 || thread_id == 0 {
        return false;
    }
    let idx = (thread_id - 1) % HELPER_SKIP_SCHEDULE.len();
    let (period, phase) = HELPER_SKIP_SCHEDULE[idx];
    (depth as usize + phase).is_multiple_of(period)
}

/// Select the winning worker index from completed Lazy SMP candidates using
/// Stockfish-style best-thread voting.
///
/// - Candidates with `completed_depth == 0` are ignored.
/// - If any candidate found a winning mate (`score >= MATE_THRESHOLD`), prefers the
///   shortest mate (highest `score`, breaking ties by highest `completed_depth`, then
///   lowest index so the main thread wins exact ties).
/// - Otherwise accumulates `vote[mv] += (score - min_score + 14 * margin_scale) * completed_depth`
///   across all completed threads, selects the move with the highest total vote (breaking
///   ties in favor of the earliest thread's move), and returns the thread playing that move
///   with the highest `(completed_depth, score)` (preferring the earliest thread on ties).
#[must_use]
pub fn select_best_thread(candidates: &[ThreadVoteCandidate], margin_scale: i32) -> Option<usize> {
    let valid_indices: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.completed_depth >= 1)
        .map(|(idx, _)| idx)
        .collect();
    if valid_indices.is_empty() {
        return None;
    }

    // 1. Prefer shortest winning mate if any thread proved a forced mate.
    let mut best_mate: Option<usize> = None;
    for &idx in &valid_indices {
        let cand = &candidates[idx];
        if cand.score >= MATE_THRESHOLD {
            let replace = match best_mate {
                None => true,
                Some(cur_idx) => {
                    let cur = &candidates[cur_idx];
                    (cand.score, cand.completed_depth) > (cur.score, cur.completed_depth)
                }
            };
            if replace {
                best_mate = Some(idx);
            }
        }
    }
    if best_mate.is_some() {
        return best_mate;
    }

    // 2. Exclude severely lagging threads (< half of max completed depth) from non-mate
    //    voting so shallow horizon-noise scores from just-woken helpers never override deep lines.
    let max_completed_depth = valid_indices
        .iter()
        .map(|&idx| candidates[idx].completed_depth)
        .max()
        .unwrap_or(1);
    let voting_indices: Vec<usize> = valid_indices
        .into_iter()
        .filter(|&idx| candidates[idx].completed_depth.saturating_mul(2) >= max_completed_depth)
        .collect();

    // 3. Accumulate Stockfish-style weighted votes per distinct root move.
    let min_score = voting_indices
        .iter()
        .map(|&idx| candidates[idx].score)
        .min()
        .unwrap_or(0);
    let offset = i64::from(14 * margin_scale.max(1));

    let mut move_votes: Vec<(&Move, i64)> = Vec::with_capacity(voting_indices.len());
    for &idx in &voting_indices {
        let cand = &candidates[idx];
        let weight = (i64::from(cand.score) - i64::from(min_score) + offset)
            * i64::from(cand.completed_depth);
        if let Some(entry) = move_votes.iter_mut().find(|(mv, _)| *mv == &cand.best_move) {
            entry.1 += weight;
        } else {
            move_votes.push((&cand.best_move, weight));
        }
    }

    let mut winning_move = move_votes[0].0;
    let mut winning_vote = move_votes[0].1;
    for &(mv, vote) in &move_votes[1..] {
        if vote > winning_vote {
            winning_vote = vote;
            winning_move = mv;
        }
    }

    let mut best_idx: Option<usize> = None;
    for &idx in &voting_indices {
        let cand = &candidates[idx];
        if &cand.best_move != winning_move {
            continue;
        }
        let replace = match best_idx {
            None => true,
            Some(cur_idx) => {
                let cur = &candidates[cur_idx];
                (cand.completed_depth, cand.score) > (cur.completed_depth, cur.score)
            }
        };
        if replace {
            best_idx = Some(idx);
        }
    }
    best_idx
}

struct HelperJob {
    tt: Arc<TranspositionTable>,
    evaluator: Evaluator,
    pos: Chess,
    history: Vec<u64>,
    root_moves: Vec<FastMove>,
    root_hash: u64,
    max_depth: u32,
    external_stop: Arc<AtomicBool>,
    internal_stop: Arc<AtomicBool>,
    helper_stop: Arc<AtomicBool>,
    start_time: Instant,
    time_limit: Option<Duration>,
    emergency: bool,
    ponder: Option<Arc<PonderControl>>,
    node_limit: Option<u64>,
    global_nodes: Arc<AtomicU64>,
}

struct PoolState {
    search_gen: u64,
    clear_gen: u64,
    job: Option<Arc<HelperJob>>,
    active_helpers: usize,
    results: Vec<Option<ThreadVoteCandidate>>,
    shutdown: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    wake_helpers: Condvar,
    wake_main: Condvar,
}

impl PoolShared {
    fn new() -> Self {
        Self {
            state: Mutex::new(PoolState {
                search_gen: 0,
                clear_gen: 0,
                job: None,
                active_helpers: 0,
                results: Vec::new(),
                shutdown: false,
            }),
            wake_helpers: Condvar::new(),
            wake_main: Condvar::new(),
        }
    }
}

/// Persistent background OS thread pool for Lazy SMP helper workers.
struct HelperPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl HelperPool {
    fn new() -> Self {
        Self {
            shared: Arc::new(PoolShared::new()),
            handles: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.handles.len()
    }

    /// Signal parked helpers to zero their local tables before their next search.
    fn mark_clear(&self) {
        if self.handles.is_empty() {
            return;
        }
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.clear_gen = state.clear_gen.wrapping_add(1);
    }

    /// Ensure exactly `target_helpers` persistent OS threads are ready.
    fn ensure_size(
        &mut self,
        target_helpers: usize,
        tt: &Arc<TranspositionTable>,
        evaluator: Evaluator,
    ) {
        if self.handles.len() == target_helpers {
            return;
        }
        if target_helpers < self.handles.len() {
            self.shutdown();
            if target_helpers == 0 {
                return;
            }
        }

        let (initial_search_gen, initial_clear_gen) = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.results.resize(target_helpers, None);
            (state.search_gen, state.clear_gen)
        };

        for helper_idx in self.handles.len()..target_helpers {
            let shared = Arc::clone(&self.shared);
            let helper_tt = Arc::clone(tt);
            let handle = thread::Builder::new()
                .name(format!("duck-smp-{}", helper_idx + 1))
                .spawn(move || {
                    helper_thread_loop(
                        shared,
                        helper_idx,
                        initial_search_gen,
                        initial_clear_gen,
                        helper_tt,
                        evaluator,
                    );
                })
                .expect("failed to spawn Lazy SMP helper thread");
            self.handles.push(handle);
        }
    }

    /// Dispatch a search wave to all parked helpers.
    fn start_wave(&mut self, job: Arc<HelperJob>) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        debug_assert_eq!(state.active_helpers, 0);
        state.results.fill(None);
        state.active_helpers = self.handles.len();
        state.job = Some(job);
        state.search_gen = state.search_gen.wrapping_add(1);
        self.shared.wake_helpers.notify_all();
    }

    /// Wait for all helpers in the active wave to park and collect their best candidates.
    fn wait_wave(&mut self) -> Vec<ThreadVoteCandidate> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while state.active_helpers > 0 {
            state = self
                .shared
                .wake_main
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.job = None;
        state.results.iter_mut().filter_map(Option::take).collect()
    }

    /// Cleanly stop and join all persistent helper threads.
    fn shutdown(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.shutdown = true;
            self.shared.wake_helpers.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
        self.shared = Arc::new(PoolShared::new());
    }
}

impl Drop for HelperPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct HelperCompletionGuard<'a> {
    shared: &'a PoolShared,
    helper_idx: usize,
    result: Option<ThreadVoteCandidate>,
}

impl Drop for HelperCompletionGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = state.results.get_mut(self.helper_idx) {
            *slot = self.result.take();
        }
        if state.active_helpers > 0 {
            state.active_helpers -= 1;
            if state.active_helpers == 0 {
                self.shared.wake_main.notify_one();
            }
        }
    }
}

struct WaveGuard<'a> {
    pool: &'a mut HelperPool,
    internal_stop: &'a AtomicBool,
    helper_stop: &'a AtomicBool,
    finished: bool,
}

impl WaveGuard<'_> {
    fn finish(mut self) -> Vec<ThreadVoteCandidate> {
        self.helper_stop.store(true, Ordering::Relaxed);
        self.internal_stop.store(true, Ordering::Relaxed);
        self.finished = true;
        self.pool.wait_wave()
    }
}

impl Drop for WaveGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.helper_stop.store(true, Ordering::Relaxed);
            self.internal_stop.store(true, Ordering::Relaxed);
            let _ = self.pool.wait_wave();
        }
    }
}

fn helper_thread_loop(
    shared: Arc<PoolShared>,
    helper_idx: usize,
    initial_search_gen: u64,
    initial_clear_gen: u64,
    initial_tt: Arc<TranspositionTable>,
    initial_evaluator: Evaluator,
) {
    let thread_id = helper_idx + 1;
    let mut worker = SearchWorker::new_persistent(initial_tt, initial_evaluator, false);
    let mut helper_pos = FastPos::default();
    let mut last_search_gen = initial_search_gen;
    let mut last_clear_gen = initial_clear_gen;

    loop {
        let (job, clear_gen) = {
            let mut state = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            while !state.shutdown && state.search_gen == last_search_gen {
                state = shared
                    .wake_helpers
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if state.shutdown {
                return;
            }
            last_search_gen = state.search_gen;
            (state.job.clone(), state.clear_gen)
        };

        let mut completion = HelperCompletionGuard {
            shared: &shared,
            helper_idx,
            result: None,
        };

        if last_clear_gen != clear_gen {
            worker.clear_tables();
            last_clear_gen = clear_gen;
        }

        let Some(job) = job else {
            continue;
        };

        if job.external_stop.load(Ordering::Relaxed)
            || job.internal_stop.load(Ordering::Relaxed)
            || job.helper_stop.load(Ordering::Relaxed)
        {
            continue;
        }

        helper_pos.reset_from_chess(&job.pos);
        worker.prepare_search(SearchContext {
            tt: Arc::clone(&job.tt),
            evaluator: job.evaluator,
            root_pos: &helper_pos,
            history: &job.history,
            root_hash: job.root_hash,
            external_stop: Arc::clone(&job.external_stop),
            internal_stop: Arc::clone(&job.internal_stop),
            helper_stop: Arc::clone(&job.helper_stop),
            start_time: job.start_time,
            time_limit: job.time_limit,
            emergency: job.emergency,
            ponder: job.ponder.clone(),
            node_limit: job.node_limit,
            global_nodes: Arc::clone(&job.global_nodes),
        });

        completion.result = run_helper_iterative(
            &mut worker,
            &mut helper_pos,
            &job.root_moves,
            job.max_depth,
            thread_id,
        );
    }
}

/// Stateful search engine holding transposition table, persistent worker state,
/// persistent Lazy SMP helper pool, and search configuration.
pub struct Searcher {
    tt: Arc<TranspositionTable>,
    evaluator: Evaluator,
    main_worker: Box<SearchWorker>,
    main_pos: FastPos,
    pool: HelperPool,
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
        let tt = Arc::new(TranspositionTable::new(size_mb));
        let evaluator = Evaluator::new();
        let main_worker = SearchWorker::new_persistent(Arc::clone(&tt), evaluator, true);
        Self {
            tt,
            evaluator,
            main_worker,
            main_pos: FastPos::default(),
            pool: HelperPool::new(),
            num_threads: 1,
            multi_pv: 1,
            randomness: 0,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.main_worker.clear_tables();
        self.pool.mark_clear();
    }

    pub fn set_hash_mb(&mut self, size_mb: usize) {
        let clamped = size_mb.clamp(MIN_HASH_MB, MAX_HASH_MB);
        if clamped != self.tt.size_mb() {
            // Stop parked helpers before resizing so they release old TT Arcs and
            // start with cleanly zeroed local tables after the resize.
            self.pool.shutdown();
            // Drop the previous table before allocating the new one so large hash
            // resizes do not transiently double peak RAM.
            if self.tt.size_mb() > MIN_HASH_MB && clamped > MIN_HASH_MB {
                let tmp = Arc::new(TranspositionTable::new(MIN_HASH_MB));
                self.main_worker.tt = Arc::clone(&tmp);
                self.tt = tmp;
            }
            let new_tt = Arc::new(TranspositionTable::new(clamped));
            self.main_worker.tt = Arc::clone(&new_tt);
            self.tt = new_tt;
        }
    }

    #[must_use]
    pub fn hash_mb(&self) -> usize {
        self.tt.size_mb()
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.num_threads = threads.clamp(1, MAX_THREADS);
        let target_helpers = self.num_threads.saturating_sub(1);
        if self.pool.len() > target_helpers {
            self.pool.shutdown();
        }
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
            self.main_worker.clear_tables();
            if kind == EvalKind::Material {
                self.main_worker.nnue_stack = None;
            }
            self.pool.mark_clear();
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
        self.main_pos.reset_from_chess(pos);
        let mut all_legals = FastMoveList::new();
        self.main_pos.generate_legal_moves(&mut all_legals);
        let root_moves: Vec<FastMove> = if limits.searchmoves.is_empty() {
            all_legals.as_slice().to_vec()
        } else {
            let allowed: Vec<FastMove> = limits
                .searchmoves
                .iter()
                .map(FastMove::from_shakmaty)
                .collect();
            all_legals
                .iter()
                .copied()
                .filter(|mv| allowed.contains(mv))
                .collect()
        };

        if root_moves.is_empty() {
            let terminal_score = if self.main_pos.is_check() {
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
        let time_budget = self.calculate_time_budget(limits, self.main_pos.turn());
        let hard_limit = time_budget.map(|b| b.hard);
        let emergency = time_budget.is_some_and(|b| b.emergency);
        let max_depth = limits.depth.map_or(MAX_DEPTH, |d| d.clamp(1, MAX_DEPTH));
        let root_hash = self.main_pos.hash();
        let internal_stop = Arc::new(AtomicBool::new(false));
        let helper_stop = Arc::new(AtomicBool::new(false));
        let global_nodes = Arc::new(AtomicU64::new(0));

        let is_pondering = ponder.as_ref().is_some_and(|p| !p.is_hit());
        let single_forced_move = root_moves.len() == 1
            && !is_pondering
            && limits.depth.is_none()
            && limits.nodes.is_none()
            && !limits.infinite
            && limits.mate.is_none();
        let skip_helpers = stop.load(Ordering::Relaxed)
            || single_forced_move
            || (!is_pondering
                && time_budget.is_some_and(|b| b.emergency || b.hard < MIN_HELPER_BUDGET));
        let num_helpers = if skip_helpers {
            0
        } else {
            self.num_threads.saturating_sub(1)
        };
        let multi_pv = self.multi_pv;
        let randomness = self.randomness;

        let (mut best_result, helper_candidates) = if num_helpers == 0 {
            self.main_worker.prepare_search(SearchContext {
                tt: Arc::clone(&self.tt),
                evaluator: self.evaluator,
                root_pos: &self.main_pos,
                history,
                root_hash,
                external_stop: Arc::clone(&stop),
                internal_stop: Arc::clone(&internal_stop),
                helper_stop: Arc::clone(&helper_stop),
                start_time,
                time_limit: hard_limit,
                emergency,
                ponder: ponder.clone(),
                node_limit: limits.nodes,
                global_nodes: Arc::clone(&global_nodes),
            });
            let res = run_main_iterative(
                &mut self.main_worker,
                &mut self.main_pos,
                &root_moves,
                max_depth,
                limits,
                time_budget,
                multi_pv,
                randomness,
                &mut on_info,
            );
            (res, Vec::new())
        } else {
            self.pool.ensure_size(num_helpers, &self.tt, self.evaluator);
            let job = Arc::new(HelperJob {
                tt: Arc::clone(&self.tt),
                evaluator: self.evaluator,
                pos: pos.clone(),
                history: history.to_vec(),
                root_moves: root_moves.clone(),
                root_hash,
                max_depth,
                external_stop: Arc::clone(&stop),
                internal_stop: Arc::clone(&internal_stop),
                helper_stop: Arc::clone(&helper_stop),
                start_time,
                time_limit: hard_limit,
                emergency,
                ponder: ponder.clone(),
                node_limit: limits.nodes,
                global_nodes: Arc::clone(&global_nodes),
            });
            self.pool.start_wave(job);
            let wave = WaveGuard {
                pool: &mut self.pool,
                internal_stop: &internal_stop,
                helper_stop: &helper_stop,
                finished: false,
            };

            self.main_worker.prepare_search(SearchContext {
                tt: Arc::clone(&self.tt),
                evaluator: self.evaluator,
                root_pos: &self.main_pos,
                history,
                root_hash,
                external_stop: Arc::clone(&stop),
                internal_stop: Arc::clone(&internal_stop),
                helper_stop: Arc::clone(&helper_stop),
                start_time,
                time_limit: hard_limit,
                emergency,
                ponder: ponder.clone(),
                node_limit: limits.nodes,
                global_nodes: Arc::clone(&global_nodes),
            });
            let res = run_main_iterative(
                &mut self.main_worker,
                &mut self.main_pos,
                &root_moves,
                max_depth,
                limits,
                time_budget,
                multi_pv,
                randomness,
                &mut on_info,
            );
            let helpers = wave.finish();
            (res, helpers)
        };

        // Re-read total nodes after all helpers have flushed and parked.
        best_result.nodes = self.main_worker.total_nodes();

        // Stockfish-style best-thread voting when searching a single unrestricted PV without randomness.
        if multi_pv == 1
            && randomness == 0
            && limits.searchmoves.is_empty()
            && !helper_candidates.is_empty()
        {
            let mut candidates = Vec::with_capacity(helper_candidates.len() + 1);
            let main_has_candidate = if best_result.depth >= 1
                && let Some(ref bm) = best_result.best_move
            {
                candidates.push(ThreadVoteCandidate {
                    completed_depth: best_result.depth,
                    seldepth: best_result.depth,
                    score: best_result.score,
                    best_move: bm.clone(),
                    pv: best_result.pv.clone(),
                });
                true
            } else {
                false
            };
            candidates.extend(helper_candidates);

            if let Some(winner_idx) = select_best_thread(&candidates, self.main_worker.margin_scale)
                && (!main_has_candidate || winner_idx > 0)
            {
                let winner = &candidates[winner_idx];
                best_result.best_move = Some(winner.best_move.clone());
                best_result.ponder_move = winner.pv.get(1).cloned();
                best_result.score = winner.score;
                best_result.depth = winner.completed_depth;
                best_result.pv = winner.pv.clone();

                let elapsed = start_time.elapsed();
                let info = SearchInfo {
                    depth: winner.completed_depth,
                    seldepth: winner.seldepth.max(winner.completed_depth),
                    multipv: 1,
                    score: Score::from_raw(winner.score),
                    nodes: best_result.nodes,
                    nps: compute_nps(best_result.nodes, elapsed),
                    hashfull: self.tt.hashfull(),
                    time: elapsed,
                    pv: winner.pv.clone(),
                };
                on_info(&info);
            }
        }

        // Recover a legal ponder move from the TT if the final PV only contains the best move.
        if best_result.ponder_move.is_none()
            && let Some(ref bm) = best_result.best_move
        {
            let bm_fast = FastMove::from_shakmaty(bm);
            self.main_pos.make_move(bm_fast);
            let next_hash = self.main_pos.hash();
            if let Some(entry) = self.tt.probe(next_hash)
                && let Some(pm) = self.main_pos.decode_packed_move(entry.best_move)
            {
                best_result.ponder_move = Some(pm.to_shakmaty(&self.main_pos));
            }
            self.main_pos.unmake_move(bm_fast);
        }

        best_result
    }
}

#[allow(clippy::too_many_arguments)]
fn run_main_iterative<F: FnMut(&SearchInfo)>(
    worker: &mut SearchWorker,
    pos: &mut FastPos,
    root_moves: &[FastMove],
    max_depth: u32,
    limits: &SearchLimits,
    time_budget: Option<TimeBudget>,
    multi_pv: usize,
    randomness: u32,
    on_info: &mut F,
) -> SearchResult {
    let num_pvs = multi_pv.clamp(1, root_moves.len());
    let first_sm = root_moves[0].to_shakmaty(pos);
    let mut best_result = SearchResult {
        best_move: Some(first_sm.clone()),
        ponder_move: None,
        score: 0,
        depth: 0,
        nodes: 0,
        pv: vec![first_sm],
    };

    let mut prev_scores: Vec<i32> = vec![0; num_pvs];
    let mut prev_moves: Vec<Option<FastMove>> = vec![None; num_pvs];
    let mut prev_iter_best_move: Option<FastMove> = None;
    let mut prev_iter_score: i32 = 0;
    let mut stable_iters: u32 = 0;
    let mut best_fast_move = root_moves[0];

    for depth in 1..=max_depth {
        // Allow depth 1 to complete unless externally stopped or node-capped.
        worker.allow_time_abort = depth > 1;
        if worker.poll_limits() {
            break;
        }
        worker.seldepth = 0;

        let mut excluded: Vec<FastMove> = Vec::with_capacity(num_pvs);
        let mut iter_lines: Vec<(FastMove, i32, Vec<Move>)> = Vec::with_capacity(num_pvs);

        for pv_idx in 0..num_pvs {
            let prev_score = prev_scores[pv_idx];
            let mut preferred = prev_moves[pv_idx];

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
            prev_moves[pv_idx] = Some(mv);
            excluded.push(mv);
            iter_lines.push((mv, out.score, out.pv));
        }

        if worker.aborted || iter_lines.len() < num_pvs {
            break;
        }

        iter_lines.sort_by_key(|a| std::cmp::Reverse(a.1));
        let elapsed = worker.start_time.elapsed();
        let nodes = worker.total_nodes();
        let nps = compute_nps(nodes, elapsed);
        let hashfull = worker.tt.hashfull();

        for (idx, (mv, score, pv)) in iter_lines.iter().enumerate() {
            prev_scores[idx] = *score;
            prev_moves[idx] = Some(*mv);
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

        let best_move_changed = depth >= 2 && prev_iter_best_move != Some(top_move);
        let score_drop = depth >= 2
            && prev_iter_score.abs() < MATE_THRESHOLD
            && top_score.abs() < MATE_THRESHOLD
            && (prev_iter_score - top_score) >= 30 * worker.margin_scale;

        if best_move_changed {
            stable_iters = 0;
        } else if depth >= 2 {
            stable_iters += 1;
        }
        prev_iter_best_move = Some(top_move);
        prev_iter_score = top_score;
        best_fast_move = top_move;

        best_result = SearchResult {
            best_move: Some(top_move.to_shakmaty(pos)),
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
        // limit, and scale soft limit by Node TM and move/score stability (never past hard limit).
        if let Some(budget) = time_budget
            && let Some(clock_elapsed) = worker.clock_elapsed()
        {
            if budget.emergency || clock_elapsed >= budget.hard {
                break;
            }

            let (best_move_nodes, tm_total_nodes) = if num_pvs == 1 {
                (worker.root_move_nodes(top_move), worker.local_nodes)
            } else {
                (0, 0)
            };
            let effective_soft = compute_effective_soft_limit(
                budget,
                limits.movetime.is_some(),
                depth,
                best_move_changed,
                score_drop,
                stable_iters,
                best_move_nodes,
                tm_total_nodes,
            );

            if clock_elapsed >= effective_soft {
                break;
            }
        }
    }

    // Stop Lazy SMP helpers immediately once main iterative deepening finishes.
    worker.helper_stop.store(true, Ordering::Relaxed);

    // Apply fast randomness scout pass once at the final completed depth.
    if randomness > 0
        && best_result.depth >= 1
        && root_moves.len() > 1
        && !worker.aborted
        && !time_budget.is_some_and(|b| b.emergency)
    {
        worker.allow_time_abort = true;
        if !worker.poll_limits() {
            let candidates = worker.collect_random_candidates(
                pos,
                root_moves,
                best_result.depth as i32,
                best_fast_move,
                best_result.score,
                best_result.pv.clone(),
                randomness,
            );
            if !candidates.is_empty() {
                let chosen = &candidates[rand::random_range(0..candidates.len())];
                best_result.best_move = Some(chosen.mv.to_shakmaty(pos));
                best_result.score = chosen.score;
                best_result.ponder_move = chosen.pv.get(1).cloned();
                best_result.pv = chosen.pv.clone();
            }
        }
    }

    worker.flush_nodes();
    best_result.nodes = worker.total_nodes();
    best_result
}

impl Default for Searcher {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper thread iterative deepening loop for Lazy SMP with varied depth skipping
/// and per-thread aspiration window offsets.
fn run_helper_iterative(
    worker: &mut SearchWorker,
    pos: &mut FastPos,
    root_moves: &[FastMove],
    max_depth: u32,
    thread_id: usize,
) -> Option<ThreadVoteCandidate> {
    worker.allow_time_abort = true;
    let mut prev_score: i32 = 0;
    let mut prev_move: Option<FastMove> = None;
    let mut best_completed: Option<ThreadVoteCandidate> = None;

    for depth in 1..=max_depth {
        if worker.poll_limits() {
            break;
        }
        // Stagger depths across helpers using varied periods so threads t and t+3 never mirror.
        if depth > 1 && depth < max_depth && should_helper_skip_depth(depth, thread_id) {
            continue;
        }
        worker.seldepth = 0;

        let mut delta = 50 + ((thread_id % 4) as i32) * 10;
        let (mut alpha, mut beta) = if depth >= 4 && prev_score.abs() < MATE_THRESHOLD {
            (
                (prev_score - delta).max(-INFINITY),
                (prev_score + delta).min(INFINITY),
            )
        } else {
            (-INFINITY, INFINITY)
        };

        let mut preferred = prev_move;
        let outcome = loop {
            let out = worker.search_root(
                pos,
                root_moves,
                &[],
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

        prev_score = out.score;
        prev_move = Some(mv);
        let sm = mv.to_shakmaty(pos);
        let pv = if out.pv.is_empty() {
            vec![sm.clone()]
        } else {
            out.pv
        };
        best_completed = Some(ThreadVoteCandidate {
            completed_depth: depth,
            seldepth: worker.seldepth.max(depth),
            score: out.score,
            best_move: sm,
            pv,
        });
    }

    worker.flush_nodes();
    best_completed
}

/// Compute the effective soft time limit after completing an iteration, combining
/// Node-Based Time Management (Node TM) with move/score stability.
///
/// - For `movetime` searches, returns `budget.soft` unchanged.
/// - For clock-based searches at `depth >= 5` with `total_nodes > 0`, scales by
///   `node_tm_scale = (1.5 - best_move_frac) * 1.35` combined with bounded
///   stability/instability factors so easy moves save time and uncertain positions
///   extend without double-penalizing or ever exceeding `budget.hard`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_effective_soft_limit(
    budget: TimeBudget,
    is_movetime: bool,
    depth: u32,
    best_move_changed: bool,
    score_drop: bool,
    stable_iters: u32,
    best_move_nodes: u64,
    total_nodes: u64,
) -> Duration {
    if is_movetime {
        return budget.soft;
    }

    let soft_ms = u64::try_from(budget.soft.as_millis()).unwrap_or(u64::MAX);
    if soft_ms == 0 {
        return Duration::ZERO;
    }

    let scaled_ms = if depth >= 5 && total_nodes > 0 {
        let best_move_frac = (best_move_nodes as f64 / total_nodes as f64).clamp(0.0, 1.0);
        let node_tm_scale = (1.5 - best_move_frac) * 1.35;

        // Moderate stability multipliers when Node TM is active to avoid double-counting
        // easy-move stability or newly-switched best-move low node share.
        let stability_scale = if best_move_changed && score_drop {
            1.45
        } else if score_drop {
            1.35
        } else if best_move_changed {
            1.20
        } else if stable_iters >= 6 {
            0.90
        } else if stable_iters >= 4 {
            0.95
        } else {
            1.00
        };

        ((soft_ms as f64) * node_tm_scale * stability_scale).round() as u64
    } else if best_move_changed && score_drop {
        (soft_ms.saturating_mul(180)) / 100
    } else if best_move_changed || score_drop {
        (soft_ms.saturating_mul(140)) / 100
    } else if stable_iters >= 6 && depth >= 5 {
        (soft_ms.saturating_mul(75)) / 100
    } else if stable_iters >= 4 && depth >= 5 {
        (soft_ms.saturating_mul(82)) / 100
    } else if stable_iters >= 2 && depth >= 5 {
        (soft_ms.saturating_mul(90)) / 100
    } else {
        soft_ms
    };

    Duration::from_millis(scaled_ms.max(1)).min(budget.hard)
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

#[cfg(test)]
mod tests {
    use shakmaty::{CastlingMode, Position, fen::Fen};

    use super::*;

    #[test]
    fn helper_skip_schedule_avoids_mod3_mirroring() {
        for t in 1..=8 {
            let pat_t: Vec<bool> = (1..=24).map(|d| should_helper_skip_depth(d, t)).collect();
            let pat_t3: Vec<bool> = (1..=24)
                .map(|d| should_helper_skip_depth(d, t + 3))
                .collect();
            assert_ne!(
                pat_t,
                pat_t3,
                "threads {t} and {} must not mirror skip schedules",
                t + 3
            );
            assert!(!pat_t[0], "depth 1 must never be skipped for thread {t}");
        }
    }

    #[test]
    fn searcher_ages_persistent_history_on_consecutive_moves_and_zeroes_on_clear() {
        let pos: Chess = "r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();

        let mut searcher = Searcher::with_hash_mb(2);
        let res1 = searcher.search_simple(
            &pos,
            &SearchLimits {
                depth: Some(5),
                ..Default::default()
            },
        );
        assert!(res1.best_move.is_some());

        // Capture a non-zero quiet history entry learned during move 1.
        let sample_mv = pos
            .legal_moves()
            .into_iter()
            .find(|mv| !mv.is_capture() && searcher.main_worker.history.get(pos.turn(), mv) != 0);
        let mv = sample_mv.expect("depth-5 middlegame search must populate quiet history");
        let before_val = searcher.main_worker.history.get(pos.turn(), &mv);
        assert_ne!(before_val, 0);

        // A pre-stopped consecutive search triggers prepare_search() aging without adding new updates.
        let stopped = Arc::new(AtomicBool::new(true));
        let _ = searcher.search(
            &pos,
            &[],
            &SearchLimits {
                depth: Some(5),
                ..Default::default()
            },
            stopped,
            |_| {},
        );
        let after_age = searcher.main_worker.history.get(pos.turn(), &mv);
        assert_eq!(
            after_age,
            before_val / 2,
            "consecutive search must halve persistent history entries"
        );

        // Calling clear() must zero all persistent tables completely.
        searcher.clear();
        assert_eq!(searcher.main_worker.history.get(pos.turn(), &mv), 0);
        assert!(!searcher.main_worker.tables_warm);
    }

    #[test]
    fn root_move_nodes_accumulates_accurately_and_resets_between_searches() {
        let pos: Chess = "r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();

        let mut searcher = Searcher::with_hash_mb(2);
        let res1 = searcher.search_simple(
            &pos,
            &SearchLimits {
                depth: Some(6),
                ..Default::default()
            },
        );
        let best1 = FastMove::from_shakmaty(res1.best_move.as_ref().expect("best move"));
        let sum1: u64 = searcher.main_worker.root_move_nodes.iter().sum();
        let best_nodes1 = searcher.main_worker.root_move_nodes(best1);

        assert!(res1.nodes > 0);
        assert_eq!(
            sum1, searcher.main_worker.local_nodes,
            "sum of per-root-move nodes must exactly match worker.local_nodes"
        );
        assert_eq!(sum1, res1.nodes);
        assert!(
            best_nodes1 > 0 && best_nodes1 <= sum1,
            "best move node count {best_nodes1} must be in (0, {sum1}]"
        );

        // A pre-stopped search must reset all root_move_nodes entries to zero.
        let stopped = Arc::new(AtomicBool::new(true));
        let _ = searcher.search(
            &pos,
            &[],
            &SearchLimits {
                depth: Some(6),
                ..Default::default()
            },
            stopped,
            |_| {},
        );
        assert_eq!(
            searcher.main_worker.root_move_nodes.iter().sum::<u64>(),
            0,
            "prepare_search must reset root_move_nodes between searches"
        );

        // A subsequent search on a different position must track only its own root moves.
        let pos2 = Chess::default();
        let res2 = searcher.search_simple(
            &pos2,
            &SearchLimits {
                depth: Some(5),
                ..Default::default()
            },
        );
        let best2 = FastMove::from_shakmaty(res2.best_move.as_ref().expect("best move"));
        let sum2: u64 = searcher.main_worker.root_move_nodes.iter().sum();
        assert_eq!(sum2, res2.nodes);
        assert!(searcher.main_worker.root_move_nodes(best2) > 0);
    }

    #[test]
    fn node_tm_scales_soft_limit_and_strictly_respects_hard_limit() {
        let budget = TimeBudget {
            optimal: Duration::from_millis(1_000),
            soft: Duration::from_millis(700),
            hard: Duration::from_millis(2_200),
            emergency: false,
        };

        // High best-move share (90%): (1.5 - 0.90) * 1.35 = 0.81x -> tightens soft limit.
        let easy = compute_effective_soft_limit(budget, false, 6, false, false, 0, 9_000, 10_000);
        assert_eq!(easy, Duration::from_millis(567));
        assert!(easy < budget.soft);

        // Low best-move share (20%): (1.5 - 0.20) * 1.35 = 1.755x -> extends soft limit.
        let complex =
            compute_effective_soft_limit(budget, false, 6, false, false, 0, 2_000, 10_000);
        assert_eq!(complex, Duration::from_millis(1_229));
        assert!(complex > budget.soft);
        assert!(complex <= budget.hard);

        // Strictly monotonic: lower best-move share always allocates >= as much soft time.
        let medium = compute_effective_soft_limit(budget, false, 6, false, false, 0, 5_000, 10_000);
        assert!(easy < medium && medium < complex);

        // Easy + high stability does not over-penalize (0.81 * 0.90 = 0.729x -> 510ms).
        let easy_stable =
            compute_effective_soft_limit(budget, false, 8, false, false, 6, 9_000, 10_000);
        assert_eq!(easy_stable, Duration::from_millis(510));
        assert!(easy_stable < easy);

        // Score drop still extends even when best-move share is high.
        let drop_high_share =
            compute_effective_soft_limit(budget, false, 8, false, true, 5, 8_500, 10_000);
        assert!(drop_high_share > budget.soft);

        // Extreme instability + minimal share must never exceed hard limit.
        let tight_budget = TimeBudget {
            optimal: Duration::from_millis(1_000),
            soft: Duration::from_millis(700),
            hard: Duration::from_millis(1_100),
            emergency: false,
        };
        let capped =
            compute_effective_soft_limit(tight_budget, false, 8, true, true, 0, 500, 10_000);
        assert_eq!(capped, tight_budget.hard);

        // Shallow depth (< 5) bypasses Node TM and uses base stability rules.
        let shallow_easy =
            compute_effective_soft_limit(budget, false, 4, false, false, 0, 9_500, 10_000);
        let shallow_complex =
            compute_effective_soft_limit(budget, false, 4, false, false, 0, 1_000, 10_000);
        assert_eq!(shallow_easy, budget.soft);
        assert_eq!(shallow_complex, budget.soft);

        // Fixed movetime bypasses Node TM completely.
        let mt_soft = compute_effective_soft_limit(budget, true, 8, true, true, 0, 1_000, 10_000);
        assert_eq!(mt_soft, budget.soft);

        // Zero soft budget (emergency) stays zero.
        let zero_budget = TimeBudget {
            optimal: Duration::from_millis(5),
            soft: Duration::ZERO,
            hard: Duration::from_millis(5),
            emergency: true,
        };
        assert_eq!(
            compute_effective_soft_limit(zero_budget, false, 6, true, true, 0, 1_000, 10_000),
            Duration::ZERO
        );
    }
}
