//! Classical material, mobility, and tempo evaluation (centipawns, side to move).

use shakmaty::{Board, Chess, Color, Position, Role, attacks};

use crate::engine::board::FastPos;

use super::piece_value;

/// Tempo bonus for the side to move (centipawns), applied only to classical evaluation.
pub const TEMPO_CP: i32 = 18;

fn material_balance(board: &Board) -> i32 {
    let white = board.by_color(Color::White);
    let black = board.by_color(Color::Black);
    let mut score = 0;

    for role in [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
    ] {
        let pieces = board.by_role(role);
        let diff = (pieces & white).count() as i32 - (pieces & black).count() as i32;
        score += diff * piece_value(role);
    }

    score
}

/// Mobility score for one side: sum of `(weight * reachable_squares)` for non-pawn, non-king pieces.
fn mobility(board: &Board, color: Color) -> i32 {
    let occupied = board.occupied();
    let friendly = board.by_color(color);
    let non_friendly = !friendly;
    let mut score = 0;

    for sq in board.knights() & friendly {
        score += 4 * (attacks::knight_attacks(sq) & non_friendly).count() as i32;
    }
    for sq in board.bishops() & friendly {
        score += 5 * (attacks::bishop_attacks(sq, occupied) & non_friendly).count() as i32;
    }
    for sq in board.rooks() & friendly {
        score += 2 * (attacks::rook_attacks(sq, occupied) & non_friendly).count() as i32;
    }
    for sq in board.queens() & friendly {
        score += (attacks::queen_attacks(sq, occupied) & non_friendly).count() as i32;
    }

    score
}

/// Material + mobility + tempo in centipawns from the side-to-move perspective.
#[must_use]
pub fn evaluate(pos: &Chess) -> i32 {
    let board = pos.board();
    let white_pov =
        material_balance(board) + mobility(board, Color::White) - mobility(board, Color::Black);
    let stm = match pos.turn() {
        Color::White => white_pov,
        Color::Black => -white_pov,
    };
    stm + TEMPO_CP
}

/// Material + mobility + tempo evaluated directly on a [`FastPos`].
#[must_use]
pub(crate) fn evaluate_fast(pos: &FastPos) -> i32 {
    let white = pos.white();
    let black = pos.black();
    let occupied = pos.occupied();

    let mut material = 0;
    for role in [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
    ] {
        let pieces = pos.by_role(role);
        let diff = (pieces & white).count() as i32 - (pieces & black).count() as i32;
        material += diff * piece_value(role);
    }

    let mob = |color: Color| -> i32 {
        let friendly = pos.by_color(color);
        let non_friendly = !friendly;
        let mut score = 0;
        for sq in pos.knights() & friendly {
            score += 4 * (attacks::knight_attacks(sq) & non_friendly).count() as i32;
        }
        for sq in pos.bishops() & friendly {
            score += 5 * (attacks::bishop_attacks(sq, occupied) & non_friendly).count() as i32;
        }
        for sq in pos.rooks() & friendly {
            score += 2 * (attacks::rook_attacks(sq, occupied) & non_friendly).count() as i32;
        }
        for sq in pos.queens() & friendly {
            score += (attacks::queen_attacks(sq, occupied) & non_friendly).count() as i32;
        }
        score
    };

    let white_pov = material + mob(Color::White) - mob(Color::Black);
    let stm = match pos.turn() {
        Color::White => white_pov,
        Color::Black => -white_pov,
    };
    stm + TEMPO_CP
}
