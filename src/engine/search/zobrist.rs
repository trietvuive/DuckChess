//! O(1) incremental `shakmaty::zobrist::Zobrist64` hashing (Polyglot-compatible,
//! `EnPassantMode::Legal`).
//!
//! Uses `shakmaty::zobrist::ZobristValue` directly on `Zobrist64` so all piece,
//! side-to-move, castling-right, and en-passant keys are guaranteed 100%
//! bit-for-bit identical to `pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal)`.

use shakmaty::zobrist::{Zobrist64, ZobristValue};
use shakmaty::{Bitboard, CastlingSide, Chess, Move, Position, Role, Square, attacks};

/// Returns `true` if `ep_sq` (from `pos.maybe_ep_square()`) has at least one legal
/// en passant capture in `pos`, without allocating a `MoveList`.
#[inline]
fn has_legal_ep(pos: &Chess, ep_sq: Square) -> bool {
    let us = pos.turn();
    let them = !us;
    let board = pos.board();
    let attackers = attacks::pawn_attacks(them, ep_sq) & board.pawns() & board.by_color(us);
    if attackers.is_empty() {
        return false;
    }
    let Some(our_king) = board.king_of(us) else {
        return false;
    };
    let occ = board.occupied();
    for from in attackers {
        let cap_sq = Square::from_coords(ep_sq.file(), from.rank());
        let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
            | Bitboard::from_square(ep_sq);
        if board
            .attacks_to(our_king, them, occ_after)
            .without(cap_sq)
            .is_empty()
        {
            return true;
        }
    }
    false
}

/// Returns `true` if a double pawn push `from -> to` by `pos.turn()` creates a
/// legal en passant capture onto `ep_sq` for the opponent, evaluated directly on
/// the pre-move position `pos` (so the exact child Zobrist key is known before
/// cloning/playing `mv`).
#[inline]
fn double_push_creates_legal_ep(pos: &Chess, from: Square, ep_sq: Square) -> bool {
    let us = pos.turn();
    let them = !us;
    let board = pos.board();
    let enemy_pawns = attacks::pawn_attacks(us, ep_sq) & board.pawns() & board.by_color(them);
    if enemy_pawns.is_empty() {
        return false;
    }
    let Some(them_king) = board.king_of(them) else {
        return false;
    };
    let occ = board.occupied();
    for enemy_from in enemy_pawns {
        // After our double push (`from -> to`) followed by enemy EP (`enemy_from -> ep_sq`,
        // capturing our pawn on `to`): `from`, `to`, and `enemy_from` are all empty and
        // `ep_sq` is occupied. Excluding `from` from `board.attacks_to` accounts for our
        // moved-and-captured pawn no longer being on the board.
        let occ_ep = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(enemy_from))
            | Bitboard::from_square(ep_sq);
        if board
            .attacks_to(them_king, us, occ_ep)
            .without(from)
            .is_empty()
        {
            return true;
        }
    }
    false
}

/// Compute the exact child `Zobrist64` hash after playing legal move `mv` from `pos`,
/// without needing the post-move `Chess` position (enabling pre-play TT prefetching).
#[inline]
#[must_use]
pub(super) fn next_hash(pos: &Chess, prev_hash: u64, mv: &Move) -> u64 {
    let us = pos.turn();
    let them = !us;
    let castles = pos.castles();

    let mut h = prev_hash ^ Zobrist64::zobrist_for_white_turn().0;

    // Clear the previous legal en passant key, if any.
    if let Some(old_ep) = pos.maybe_ep_square()
        && has_legal_ep(pos, old_ep)
    {
        h ^= Zobrist64::zobrist_for_en_passant_file(old_ep.file()).0;
    }

    match *mv {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            let landed = promotion.unwrap_or(role);
            h ^= Zobrist64::zobrist_for_piece(from, role.of(us)).0;
            h ^= Zobrist64::zobrist_for_piece(to, landed.of(us)).0;
            if let Some(cap_role) = capture {
                h ^= Zobrist64::zobrist_for_piece(to, cap_role.of(them)).0;
            }

            if castles.any() {
                if role == Role::King {
                    if castles.has(us, CastlingSide::KingSide) {
                        h ^= Zobrist64::zobrist_for_castling_right(us, CastlingSide::KingSide).0;
                    }
                    if castles.has(us, CastlingSide::QueenSide) {
                        h ^= Zobrist64::zobrist_for_castling_right(us, CastlingSide::QueenSide).0;
                    }
                } else if role == Role::Rook {
                    if castles.rook(us, CastlingSide::KingSide) == Some(from) {
                        h ^= Zobrist64::zobrist_for_castling_right(us, CastlingSide::KingSide).0;
                    } else if castles.rook(us, CastlingSide::QueenSide) == Some(from) {
                        h ^= Zobrist64::zobrist_for_castling_right(us, CastlingSide::QueenSide).0;
                    }
                }
                if capture == Some(Role::Rook) {
                    if castles.rook(them, CastlingSide::KingSide) == Some(to) {
                        h ^= Zobrist64::zobrist_for_castling_right(them, CastlingSide::KingSide).0;
                    } else if castles.rook(them, CastlingSide::QueenSide) == Some(to) {
                        h ^= Zobrist64::zobrist_for_castling_right(them, CastlingSide::QueenSide).0;
                    }
                }
            }

            // Double pawn push: XOR new EP file only if opponent has a legal EP capture.
            if role == Role::Pawn && u8::from(from).abs_diff(u8::from(to)) == 16 {
                let ep_sq = Square::new((u32::from(from) + u32::from(to)) / 2);
                if double_push_creates_legal_ep(pos, from, ep_sq) {
                    h ^= Zobrist64::zobrist_for_en_passant_file(ep_sq.file()).0;
                }
            }
        }
        Move::EnPassant { from, to } => {
            let cap_sq = Square::from_coords(to.file(), from.rank());
            h ^= Zobrist64::zobrist_for_piece(from, Role::Pawn.of(us)).0;
            h ^= Zobrist64::zobrist_for_piece(to, Role::Pawn.of(us)).0;
            h ^= Zobrist64::zobrist_for_piece(cap_sq, Role::Pawn.of(them)).0;
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_queen_side(rook < king);
            let king_to = side.king_to(us);
            let rook_to = side.rook_to(us);
            h ^= Zobrist64::zobrist_for_piece(king, Role::King.of(us)).0;
            h ^= Zobrist64::zobrist_for_piece(king_to, Role::King.of(us)).0;
            h ^= Zobrist64::zobrist_for_piece(rook, Role::Rook.of(us)).0;
            h ^= Zobrist64::zobrist_for_piece(rook_to, Role::Rook.of(us)).0;
            if castles.has(us, CastlingSide::KingSide) {
                h ^= Zobrist64::zobrist_for_castling_right(us, CastlingSide::KingSide).0;
            }
            if castles.has(us, CastlingSide::QueenSide) {
                h ^= Zobrist64::zobrist_for_castling_right(us, CastlingSide::QueenSide).0;
            }
        }
        Move::Put { role, to } => {
            h ^= Zobrist64::zobrist_for_piece(to, role.of(us)).0;
        }
    }

    h
}

/// Compute the exact `Zobrist64` hash after a null move (`pos.swap_turn()`).
#[inline]
#[must_use]
pub(super) fn next_null_hash(pos: &Chess, prev_hash: u64) -> u64 {
    let mut h = prev_hash ^ Zobrist64::zobrist_for_white_turn().0;
    if let Some(old_ep) = pos.maybe_ep_square()
        && has_legal_ep(pos, old_ep)
    {
        h ^= Zobrist64::zobrist_for_en_passant_file(old_ep.file()).0;
    }
    h
}

#[cfg(test)]
mod tests {
    use shakmaty::{CastlingMode, EnPassantMode, fen::Fen};

    use super::*;
    use crate::engine::position_hash;

    fn verify_dfs(pos: &Chess, hash: u64, depth: u32, tested: &mut usize) {
        assert_eq!(
            hash,
            position_hash(pos),
            "hash mismatch at {}",
            Fen::from_position(pos.clone(), EnPassantMode::Legal)
        );
        if !pos.is_check()
            && let Ok(null_pos) = pos.clone().swap_turn()
        {
            assert_eq!(
                next_null_hash(pos, hash),
                position_hash(&null_pos),
                "null-move hash mismatch at {}",
                Fen::from_position(pos.clone(), EnPassantMode::Legal)
            );
        }
        if depth == 0 {
            return;
        }
        for mv in pos.legal_moves() {
            let child_hash = next_hash(pos, hash, &mv);
            let mut child = pos.clone();
            child.play_unchecked(&mv);
            assert_eq!(
                child_hash,
                position_hash(&child),
                "next_hash mismatch for {mv:?} from {}",
                Fen::from_position(pos.clone(), EnPassantMode::Legal)
            );
            *tested += 1;
            if depth > 1 {
                verify_dfs(&child, child_hash, depth - 1, tested);
            }
        }
    }

    #[test]
    fn incremental_zobrist_matches_shakmaty_exhaustively() {
        // 1. Kiwipete 3-ply DFS (castling, rook captures destroying rights, promotions, EP, pins).
        let kiwipete: Chess =
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
                .parse::<Fen>()
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
        let mut tested = 0usize;
        verify_dfs(&kiwipete, position_hash(&kiwipete), 3, &mut tested);
        assert!(
            tested > 90_000,
            "expected >90k Kiwipete moves, got {tested}"
        );

        // 2. All 20 BENCH_FENS 2-ply DFS + null-move checks.
        let mut bench_tested = 0usize;
        for fen in crate::uci::debug::BENCH_FENS {
            let pos: Chess = fen
                .parse::<Fen>()
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            verify_dfs(&pos, position_hash(&pos), 2, &mut bench_tested);
        }
        assert!(bench_tested > 10_000);

        // 3. Tricky EP legal vs pseudo-legal (horizontal pin, diagonal pin, check evasion,
        //    double-push creating pseudo-legal-only vs legal EP) + castling + Chess960.
        let edge_fens = [
            // Double push creates ILLEGAL EP (horizontal pin: black king h4, black pawn d4, white rook a4 -> c2-c4!)
            ("8/8/8/8/R2p3k/8/2P5/4K3 w - - 0 1", CastlingMode::Standard),
            // Double push creates LEGAL EP (black pawn d4, no pin -> c2-c4!)
            ("7k/8/8/8/3p4/8/2P5/4K3 w - - 0 1", CastlingMode::Standard),
            // Double push gives direct pawn check (c2-c4+ vs d5 king); opponent CAN capture EP (d4xc3) to evade!
            ("8/8/8/3k4/3p4/8/2P5/4K3 w - - 0 1", CastlingMode::Standard),
            // Double push gives discovered bishop check (b1->e4 via c2-c4+); pseudo-legal d4xc3 is ILLEGAL!
            ("8/8/8/8/3pk3/8/2P5/1B2K3 w - - 0 1", CastlingMode::Standard),
            // Double push creates diagonal-pinned enemy pawn (c2-c4, d4 pinned to g7 king by a1 bishop)
            ("8/6k1/8/8/3p4/8/2P5/B3K3 w - - 0 1", CastlingMode::Standard),
            // Existing pseudo-legal EP (not legal due to horizontal pin) cleared on next move + NMP
            ("8/8/8/K1pP3r/8/8/8/7k w - c6 0 1", CastlingMode::Standard),
            // Existing legal EP cleared on next move + NMP
            (
                "r1bq1rk1/ppp1b1pp/2n1p3/3pPp2/3P4/2N2N2/PPP1BPPP/R1BQ1RK1 w - f6 0 8",
                CastlingMode::Standard,
            ),
            // Rook captures rook destroying BOTH sides' castling rights simultaneously
            (
                "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                CastlingMode::Standard,
            ),
            // Chess960 castling (overlapping king/rook squares + rook captures)
            (
                "rk2r2q/pppppppp/8/8/8/8/PPPPPPPP/RK2R2Q w AEae - 0 1",
                CastlingMode::Chess960,
            ),
            (
                "1rk1r3/8/8/8/8/8/8/1RK1R3 w BEbe - 0 1",
                CastlingMode::Chess960,
            ),
            ("4k3/8/8/8/8/8/8/R4KR1 w AG - 0 1", CastlingMode::Chess960),
            ("4k3/8/8/8/8/8/8/R5KR w AH - 0 1", CastlingMode::Chess960),
        ];

        let mut edge_tested = 0usize;
        for (fen, mode) in edge_fens {
            let pos: Chess = fen.parse::<Fen>().unwrap().into_position(mode).unwrap();
            verify_dfs(&pos, position_hash(&pos), 2, &mut edge_tested);
        }
        assert!(edge_tested > 500);
    }
}
