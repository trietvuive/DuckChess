//! Move ordering: TT move, MVV-LVA captures, promotions, killer moves, and gravity history.

use shakmaty::{Color, Move, MoveList, Role};

use crate::engine::eval::piece_value;
use crate::engine::tt::PackedMove;

use super::types::MAX_PLY;

pub(super) const MAX_MOVES: usize = 256;

const TT_MOVE_SCORE: i32 = 1_000_000;
const CAPTURE_PROMO_BASE: i32 = 200_000;
const QUIET_PROMO_BASE: i32 = 150_000;
const CAPTURE_BASE: i32 = 100_000;
const KILLER_PRIMARY_SCORE: i32 = 90_000;
const KILLER_SECONDARY_SCORE: i32 = 80_000;
const MAX_HISTORY: i32 = 16_384;

pub(super) struct KillerMoves {
    moves: [[Option<Move>; 2]; MAX_PLY],
}

impl KillerMoves {
    pub(super) fn new() -> Self {
        Self {
            moves: [const { [None, None] }; MAX_PLY],
        }
    }

    pub(super) fn add(&mut self, mv: &Move, ply: usize) {
        if ply < MAX_PLY && self.moves[ply][0].as_ref() != Some(mv) {
            self.moves[ply][1] = self.moves[ply][0].take();
            self.moves[ply][0] = Some(mv.clone());
        }
    }

    #[inline]
    pub(super) fn score(&self, mv: &Move, ply: usize) -> Option<i32> {
        if ply >= MAX_PLY {
            return None;
        }
        if self.moves[ply][0].as_ref() == Some(mv) {
            Some(KILLER_PRIMARY_SCORE)
        } else if self.moves[ply][1].as_ref() == Some(mv) {
            Some(KILLER_SECONDARY_SCORE)
        } else {
            None
        }
    }
}

pub(super) struct HistoryTable {
    table: [[[i32; 64]; 64]; 2],
}

impl HistoryTable {
    pub(super) const fn new() -> Self {
        Self {
            table: [[[0; 64]; 64]; 2],
        }
    }

    #[inline]
    const fn color_idx(color: Color) -> usize {
        match color {
            Color::White => 0,
            Color::Black => 1,
        }
    }

    pub(super) fn add(&mut self, color: Color, mv: &Move, depth: i32) {
        let Some(from) = mv.from() else {
            return;
        };
        let bonus = (depth * depth).min(400);
        let entry = &mut self.table[Self::color_idx(color)][from as usize][mv.to() as usize];
        *entry += bonus - (*entry * bonus) / MAX_HISTORY;
    }

    pub(super) fn penalize(&mut self, color: Color, mv: &Move, depth: i32) {
        let Some(from) = mv.from() else {
            return;
        };
        let penalty = (depth * depth).min(400);
        let entry = &mut self.table[Self::color_idx(color)][from as usize][mv.to() as usize];
        *entry -= penalty + (*entry * penalty) / MAX_HISTORY;
    }

    #[inline]
    pub(super) fn get(&self, color: Color, mv: &Move) -> i32 {
        let Some(from) = mv.from() else {
            return 0;
        };
        self.table[Self::color_idx(color)][from as usize][mv.to() as usize]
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
pub(super) fn score_moves(
    legals: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    color: Color,
    tt_move: PackedMove,
    ply: usize,
    killers: &KillerMoves,
    history: &HistoryTable,
) {
    let count = legals.len().min(MAX_MOVES);
    for i in 0..count {
        let mv = &legals[i];
        scores[i] = if tt_move.matches(mv) {
            TT_MOVE_SCORE
        } else if let Some(promo) = promotion_role(mv) {
            if mv.is_capture() {
                CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva(mv)
            } else {
                QUIET_PROMO_BASE + piece_value(promo)
            }
        } else if mv.is_capture() {
            CAPTURE_BASE + mvv_lva(mv)
        } else if let Some(killer_score) = killers.score(mv, ply) {
            killer_score
        } else {
            history.get(color, mv)
        };
    }
}

/// Score a tactical move for quiescence search.
#[inline]
pub(super) fn score_tactical_move(mv: &Move, tt_move: PackedMove) -> i32 {
    if tt_move.matches(mv) {
        TT_MOVE_SCORE
    } else if let Some(promo) = promotion_role(mv) {
        if mv.is_capture() {
            CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva(mv)
        } else {
            QUIET_PROMO_BASE + piece_value(promo)
        }
    } else if mv.is_capture() {
        CAPTURE_BASE + mvv_lva(mv)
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
