//! Move ordering: TT move, SEE-partitioned captures with capture history, promotions,
//! compact killer moves, countermoves, and gravity quiet history.

use shakmaty::{Chess, Color, Move, MoveList, Position, Role, Square};

use crate::engine::eval::piece_value;
use crate::engine::tt::PackedMove;

use super::see::see_ge;
use super::types::MAX_PLY;

pub(super) const MAX_MOVES: usize = 256;

const TT_MOVE_SCORE: i32 = 1_000_000;
const CAPTURE_PROMO_BASE: i32 = 500_000;
const QUIET_PROMO_BASE: i32 = 400_000;
const GOOD_CAPTURE_BASE: i32 = 200_000;
const KILLER_PRIMARY_SCORE: i32 = 90_000;
const KILLER_SECONDARY_SCORE: i32 = 80_000;
const COUNTERMOVE_SCORE: i32 = 70_000;
const QUIET_UNDERPROMO_BASE: i32 = 50_000;
const BAD_CAPTURE_BASE: i32 = -100_000;
const MAX_HISTORY: i32 = 16_384;

#[inline]
const fn color_idx(color: Color) -> usize {
    match color {
        Color::White => 0,
        Color::Black => 1,
    }
}

#[inline]
const fn role_idx(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

/// Compact 2-slot-per-ply killer table using 2-byte [`PackedMove`]s.
pub(super) struct KillerMoves {
    moves: [[PackedMove; 2]; MAX_PLY],
}

impl KillerMoves {
    pub(super) const fn new() -> Self {
        Self {
            moves: [[PackedMove::NONE; 2]; MAX_PLY],
        }
    }

    #[inline]
    pub(super) fn clear_ply(&mut self, ply: usize) {
        if ply < MAX_PLY {
            self.moves[ply] = [PackedMove::NONE; 2];
        }
    }

    #[inline]
    pub(super) fn add(&mut self, mv: PackedMove, ply: usize) {
        if ply < MAX_PLY && !mv.is_none() && self.moves[ply][0] != mv {
            self.moves[ply][1] = self.moves[ply][0];
            self.moves[ply][0] = mv;
        }
    }

    #[inline]
    pub(super) fn is_killer(&self, mv: PackedMove, ply: usize) -> bool {
        ply < MAX_PLY && !mv.is_none() && (self.moves[ply][0] == mv || self.moves[ply][1] == mv)
    }

    #[inline]
    pub(super) fn score(&self, mv: PackedMove, ply: usize) -> Option<i32> {
        if ply >= MAX_PLY || mv.is_none() {
            return None;
        }
        if self.moves[ply][0] == mv {
            Some(KILLER_PRIMARY_SCORE)
        } else if self.moves[ply][1] == mv {
            Some(KILLER_SECONDARY_SCORE)
        } else {
            None
        }
    }
}

/// Countermove heuristic indexed by `(prev_color, prev_piece_role, prev_to_square)`.
pub(super) struct CounterMoveTable {
    table: [[[PackedMove; 64]; 6]; 2],
}

impl CounterMoveTable {
    pub(super) const fn new() -> Self {
        Self {
            table: [[[PackedMove::NONE; 64]; 6]; 2],
        }
    }

    #[inline]
    pub(super) fn set(
        &mut self,
        prev_color: Color,
        prev_role: Role,
        prev_to: Square,
        mv: PackedMove,
    ) {
        self.table[color_idx(prev_color)][role_idx(prev_role)][prev_to as usize] = mv;
    }

    #[inline]
    pub(super) fn get(&self, prev_color: Color, prev_role: Role, prev_to: Square) -> PackedMove {
        self.table[color_idx(prev_color)][role_idx(prev_role)][prev_to as usize]
    }
}

/// Quiet butterfly history table with gravity scaling (`[-MAX_HISTORY, MAX_HISTORY]`).
pub(super) struct HistoryTable {
    table: [[[i16; 64]; 64]; 2],
}

impl HistoryTable {
    pub(super) const fn new() -> Self {
        Self {
            table: [[[0; 64]; 64]; 2],
        }
    }

    pub(super) fn add(&mut self, color: Color, mv: &Move, depth: i32) {
        let Some(from) = mv.from() else {
            return;
        };
        let bonus = (depth * depth).min(400);
        let entry = &mut self.table[color_idx(color)][from as usize][mv.to() as usize];
        let cur = i32::from(*entry);
        let updated = cur + bonus - (cur * bonus) / MAX_HISTORY;
        *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
    }

    pub(super) fn penalize(&mut self, color: Color, mv: &Move, depth: i32) {
        let Some(from) = mv.from() else {
            return;
        };
        let penalty = (depth * depth).min(400);
        let entry = &mut self.table[color_idx(color)][from as usize][mv.to() as usize];
        let cur = i32::from(*entry);
        let updated = cur - penalty - (cur * penalty) / MAX_HISTORY;
        *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
    }

    #[inline]
    pub(super) fn get(&self, color: Color, mv: &Move) -> i32 {
        let Some(from) = mv.from() else {
            return 0;
        };
        i32::from(self.table[color_idx(color)][from as usize][mv.to() as usize])
    }
}

/// Capture history indexed by `(color, attacker_role, to_square, captured_role)`.
pub(super) struct CaptureHistory {
    table: [[[[i16; 6]; 64]; 6]; 2],
}

impl CaptureHistory {
    pub(super) const fn new() -> Self {
        Self {
            table: [[[[0; 6]; 64]; 6]; 2],
        }
    }

    pub(super) fn add(&mut self, color: Color, mv: &Move, depth: i32) {
        let Some(victim) = captured_role(mv) else {
            return;
        };
        let bonus = (depth * depth).min(400);
        let entry = &mut self.table[color_idx(color)][role_idx(mv.role())][mv.to() as usize]
            [role_idx(victim)];
        let cur = i32::from(*entry);
        let updated = cur + bonus - (cur * bonus) / MAX_HISTORY;
        *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
    }

    pub(super) fn penalize(&mut self, color: Color, mv: &Move, depth: i32) {
        let Some(victim) = captured_role(mv) else {
            return;
        };
        let penalty = (depth * depth).min(400);
        let entry = &mut self.table[color_idx(color)][role_idx(mv.role())][mv.to() as usize]
            [role_idx(victim)];
        let cur = i32::from(*entry);
        let updated = cur - penalty - (cur * penalty) / MAX_HISTORY;
        *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
    }

    #[inline]
    pub(super) fn get(&self, color: Color, mv: &Move) -> i32 {
        let Some(victim) = captured_role(mv) else {
            return 0;
        };
        i32::from(
            self.table[color_idx(color)][role_idx(mv.role())][mv.to() as usize][role_idx(victim)],
        )
    }
}

/// Role captured by `mv` (including en passant pawns).
#[inline]
pub(super) const fn captured_role(mv: &Move) -> Option<Role> {
    match mv {
        Move::Normal { capture, .. } => *capture,
        Move::EnPassant { .. } => Some(Role::Pawn),
        Move::Castle { .. } | Move::Put { .. } => None,
    }
}

/// Role promoted to by `mv`, if any.
#[inline]
pub(super) const fn promotion_role(mv: &Move) -> Option<Role> {
    match mv {
        Move::Normal { promotion, .. } => *promotion,
        Move::EnPassant { .. } | Move::Castle { .. } | Move::Put { .. } => None,
    }
}

#[inline]
pub(super) fn mvv_lva(mv: &Move) -> i32 {
    let victim = match captured_role(mv) {
        Some(role) => piece_value(role),
        None => 0,
    };
    let attacker = piece_value(mv.role());
    victim * 10 - attacker
}

/// Score all moves in `legals` into `scores` without heap allocations.
///
/// Captures are split via [`see_ge`] into good captures (above killers) and bad
/// captures (below quiet moves).
#[allow(clippy::too_many_arguments)]
pub(super) fn score_moves(
    pos: &Chess,
    legals: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: PackedMove,
    ply: usize,
    killers: &KillerMoves,
    countermove: PackedMove,
    history: &HistoryTable,
    capture_history: &CaptureHistory,
) {
    let color = pos.turn();
    let count = legals.len().min(MAX_MOVES);
    for i in 0..count {
        let mv = &legals[i];
        let packed = PackedMove::from_move(mv);
        scores[i] = if !tt_move.is_none() && packed == tt_move {
            TT_MOVE_SCORE
        } else if let Some(promo) = promotion_role(mv) {
            if mv.is_capture() {
                if see_ge(pos, mv, 0) {
                    CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva(mv)
                } else {
                    BAD_CAPTURE_BASE + piece_value(promo) + mvv_lva(mv)
                }
            } else if promo == Role::Queen {
                QUIET_PROMO_BASE + piece_value(promo)
            } else {
                QUIET_UNDERPROMO_BASE + piece_value(promo)
            }
        } else if mv.is_capture() {
            let cap_hist = capture_history.get(color, mv);
            if see_ge(pos, mv, 0) {
                GOOD_CAPTURE_BASE + mvv_lva(mv) * 16 + cap_hist
            } else {
                BAD_CAPTURE_BASE + mvv_lva(mv) + cap_hist / 4
            }
        } else if let Some(killer_score) = killers.score(packed, ply) {
            killer_score
        } else if !countermove.is_none() && packed == countermove {
            COUNTERMOVE_SCORE
        } else {
            history.get(color, mv)
        };
    }
}

/// Score a tactical move for quiescence search.
#[inline]
pub(super) fn score_tactical_move(
    mv: &Move,
    color: Color,
    tt_move: PackedMove,
    capture_history: &CaptureHistory,
) -> i32 {
    if tt_move.matches(mv) {
        TT_MOVE_SCORE
    } else if let Some(promo) = promotion_role(mv) {
        if mv.is_capture() {
            CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva(mv)
        } else if promo == Role::Queen {
            QUIET_PROMO_BASE + piece_value(promo)
        } else {
            QUIET_UNDERPROMO_BASE + piece_value(promo)
        }
    } else if mv.is_capture() {
        GOOD_CAPTURE_BASE + mvv_lva(mv) * 16 + capture_history.get(color, mv)
    } else {
        0
    }
}

/// Incremental selection sort: swap the highest-scoring move in `start..count` into `start`.
#[inline]
pub(super) fn pick_next_move(legals: &mut MoveList, scores: &mut [i32; MAX_MOVES], start: usize) {
    let count = legals.len().min(MAX_MOVES);
    let mut best_idx = start;
    let mut best_score = scores[start];
    for (i, &score) in scores.iter().enumerate().take(count).skip(start + 1) {
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    if best_idx != start {
        legals.swap(start, best_idx);
        scores.swap(start, best_idx);
    }
}
