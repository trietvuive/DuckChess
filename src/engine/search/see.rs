//! Fast bitboard Static Exchange Evaluation (SEE) with x-ray discovery.

use shakmaty::{Bitboard, Board, Chess, Color, Move, Position, Role, Square, attacks};

use crate::engine::board::{FastMove, FastPos};

/// Material values used strictly for SEE swap evaluation.
///
/// The king is assigned a value larger than any possible material gain so
/// king captures naturally terminate exchanges unless the capture is safe.
#[inline]
const fn see_piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 100,
        Role::Knight => 320,
        Role::Bishop => 330,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 20_000,
    }
}

/// All pieces (both colors) currently attacking `sq` given `occupied`.
#[inline]
fn attackers_to(board: &Board, sq: Square, occupied: Bitboard) -> Bitboard {
    let white_pawns = attacks::pawn_attacks(Color::Black, sq) & board.pawns() & board.white();
    let black_pawns = attacks::pawn_attacks(Color::White, sq) & board.pawns() & board.black();
    let knights = attacks::knight_attacks(sq) & board.knights();
    let kings = attacks::king_attacks(sq) & board.kings();
    let diag = attacks::bishop_attacks(sq, occupied) & (board.bishops() | board.queens());
    let ortho = attacks::rook_attacks(sq, occupied) & (board.rooks() | board.queens());

    white_pawns | black_pawns | knights | kings | diag | ortho
}

/// Find the least valuable attacker for `side` in `attackers`.
#[inline]
fn least_valuable_attacker(
    board: &Board,
    attackers: Bitboard,
    side: Color,
) -> Option<(Role, Square)> {
    let ours = attackers & board.by_color(side);
    if ours == Bitboard::EMPTY {
        return None;
    }
    for role in [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
        Role::King,
    ] {
        let subset = ours & board.by_role(role);
        if let Some(sq) = subset.first() {
            return Some((role, sq));
        }
    }
    None
}

/// Returns `true` if the static exchange evaluation of `mv` in `pos` is at least `threshold`.
///
/// Handles normal captures, quiet moves, en passant captures (uncovering x-rays behind both
/// the moving pawn and the captured pawn), promotions, king capture legality, and slider
/// x-ray batteries along diagonals and ranks/files.
#[must_use]
pub fn see_ge(pos: &Chess, mv: &Move, threshold: i32) -> bool {
    let (from, to, initial_gain, moved_val, ep_captured_sq) = match *mv {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            let cap_val = capture.map_or(0, see_piece_value);
            let (gain, landed_val) = match promotion {
                Some(promo) => {
                    let promo_val = see_piece_value(promo);
                    (cap_val + promo_val - see_piece_value(Role::Pawn), promo_val)
                }
                None => (cap_val, see_piece_value(role)),
            };
            (from, to, gain, landed_val, None)
        }
        Move::EnPassant { from, to } => {
            let ep_sq = Square::from_coords(to.file(), from.rank());
            let pawn_val = see_piece_value(Role::Pawn);
            (from, to, pawn_val, pawn_val, Some(ep_sq))
        }
        Move::Castle { .. } | Move::Put { .. } => return 0 >= threshold,
    };

    // If even an uncontested capture cannot reach `threshold`, fail immediately.
    let mut swap = initial_gain - threshold;
    if swap < 0 {
        return false;
    }

    // If losing the moved piece immediately still meets `threshold`, succeed immediately.
    swap = moved_val - 1 - swap;
    if swap < 0 {
        return true;
    }

    let board = pos.board();
    let bishops_queens = board.bishops() | board.queens();
    let rooks_queens = board.rooks() | board.queens();

    let mut occupied = (board.occupied() ^ Bitboard::from_square(from)) | Bitboard::from_square(to);
    if let Some(ep_sq) = ep_captured_sq {
        occupied ^= Bitboard::from_square(ep_sq);
    }

    let mut attackers = attackers_to(board, to, occupied) & occupied;
    let mut stm = !pos.turn();
    // `res` tracks whether the mover (`pos.turn()`) wins the `>= threshold` test if `stm` stands pat.
    let mut res = true;

    while let Some((att_role, att_sq)) = least_valuable_attacker(board, attackers, stm) {
        if att_role == Role::King {
            // A king can only capture on `to` if the opponent has no remaining attackers on `to`.
            if (attackers & board.by_color(!stm)) == Bitboard::EMPTY {
                res = !res;
            }
            break;
        }

        res = !res;
        swap = see_piece_value(att_role) - 1 - swap;
        if swap < 0 {
            break;
        }

        occupied ^= Bitboard::from_square(att_sq);

        // Reveal any slider x-ray attackers uncovered by removing `att_sq`.
        match att_role {
            Role::Pawn | Role::Bishop => {
                attackers |= attacks::bishop_attacks(to, occupied) & bishops_queens;
            }
            Role::Rook => {
                attackers |= attacks::rook_attacks(to, occupied) & rooks_queens;
            }
            Role::Queen => {
                attackers |= (attacks::bishop_attacks(to, occupied) & bishops_queens)
                    | (attacks::rook_attacks(to, occupied) & rooks_queens);
            }
            Role::Knight | Role::King => {}
        }
        attackers &= occupied;

        stm = !stm;
    }

    res
}

/// Find the least valuable attacker for `side` in `attackers` on a [`FastPos`].
#[inline]
fn least_valuable_attacker_fast(
    pos: &FastPos,
    attackers: Bitboard,
    side: Color,
) -> Option<(Role, Square)> {
    let ours = attackers & pos.by_color(side);
    if ours == Bitboard::EMPTY {
        return None;
    }
    for role in [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
        Role::King,
    ] {
        let subset = ours & pos.by_role(role);
        if let Some(sq) = subset.first() {
            return Some((role, sq));
        }
    }
    None
}

/// Fast-path Static Exchange Evaluation directly on [`FastPos`] and [`FastMove`].
#[must_use]
pub(super) fn see_ge_fast(pos: &FastPos, mv: FastMove, threshold: i32) -> bool {
    if mv.is_castle() {
        return 0 >= threshold;
    }

    let from = mv.from();
    let to = mv.to();
    let (initial_gain, moved_val, ep_captured_sq) = if mv.is_en_passant() {
        let ep_sq = Square::from_coords(to.file(), from.rank());
        let pawn_val = see_piece_value(Role::Pawn);
        (pawn_val, pawn_val, Some(ep_sq))
    } else {
        let cap_val = pos.captured_role(mv).map_or(0, see_piece_value);
        let (gain, landed_val) = match mv.promotion_role() {
            Some(promo) => {
                let promo_val = see_piece_value(promo);
                (cap_val + promo_val - see_piece_value(Role::Pawn), promo_val)
            }
            None => (cap_val, see_piece_value(pos.moved_role(mv))),
        };
        (gain, landed_val, None)
    };

    let mut swap = initial_gain - threshold;
    if swap < 0 {
        return false;
    }

    swap = moved_val - 1 - swap;
    if swap < 0 {
        return true;
    }

    let bishops_queens = pos.bishops_and_queens();
    let rooks_queens = pos.rooks_and_queens();

    let mut occupied = (pos.occupied() ^ Bitboard::from_square(from)) | Bitboard::from_square(to);
    if let Some(ep_sq) = ep_captured_sq {
        occupied ^= Bitboard::from_square(ep_sq);
    }

    let mut attackers = pos.all_attackers_to(to, occupied) & occupied;
    let mut stm = !pos.turn();
    let mut res = true;

    while let Some((att_role, att_sq)) = least_valuable_attacker_fast(pos, attackers, stm) {
        if att_role == Role::King {
            if (attackers & pos.by_color(!stm)) == Bitboard::EMPTY {
                res = !res;
            }
            break;
        }

        res = !res;
        swap = see_piece_value(att_role) - 1 - swap;
        if swap < 0 {
            break;
        }

        occupied ^= Bitboard::from_square(att_sq);

        match att_role {
            Role::Pawn | Role::Bishop => {
                attackers |= attacks::bishop_attacks(to, occupied) & bishops_queens;
            }
            Role::Rook => {
                attackers |= attacks::rook_attacks(to, occupied) & rooks_queens;
            }
            Role::Queen => {
                attackers |= (attacks::bishop_attacks(to, occupied) & bishops_queens)
                    | (attacks::rook_attacks(to, occupied) & rooks_queens);
            }
            Role::Knight | Role::King => {}
        }
        attackers &= occupied;

        stm = !stm;
    }

    res
}
