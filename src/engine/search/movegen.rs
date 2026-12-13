//! Custom legal tactical-only (capture) move generator for quiescence search.
//!
//! `shakmaty::Position::capture_moves()` is not overridden for `Chess`, so it
//! generates all legal moves (including quiets and castling) and then filters
//! them with `.retain(|m| m.is_capture())`. This module computes legal captures
//! directly from [`shakmaty::Board`] bitboards and [`shakmaty::attacks`],
//! producing the exact same [`MoveList`] as `pos.capture_moves()`.

use shakmaty::{
    Bitboard, Board, Chess, Color, EnPassantMode, Move, MoveList, Position, Role, Square, attacks,
};

const NOT_FILE_A: Bitboard = Bitboard(!0x0101_0101_0101_0101);
const NOT_FILE_H: Bitboard = Bitboard(!0x8080_8080_8080_8080);

/// Generates all legal capture moves (normal captures, capture-promotions, and
/// legal en passant captures), matching `pos.capture_moves()` exactly without
/// generating quiet or castling moves.
#[must_use]
pub fn generate_captures(pos: &Chess) -> MoveList {
    let checkers = pos.checkers();
    if checkers.is_empty() {
        generate_captures_not_in_check(pos)
    } else {
        generate_captures_in_check(pos, checkers)
    }
}

/// Fast path for [`generate_captures`] when the caller already knows `!pos.is_check()`.
#[must_use]
pub(super) fn generate_captures_not_in_check(pos: &Chess) -> MoveList {
    debug_assert!(!pos.is_check());

    let mut moves = MoveList::new();
    let board = pos.board();
    let us = pos.turn();
    let enemy = !us;
    let us_bb = board.by_color(us);
    let them = board.by_color(enemy);
    let occ = board.occupied();

    let Some(king) = board.king_of(us) else {
        return moves;
    };

    let enemy_ortho = them & board.rooks_and_queens();
    let enemy_diag = them & board.bishops_and_queens();
    let pinned = compute_pinned(king, occ, enemy_ortho, enemy_diag);

    let our_pawns = us_bb & board.pawns();

    // 1. En passant captures.
    if let Some(ep_to) = pos.ep_square(EnPassantMode::Always) {
        let ep_attackers = our_pawns & attacks::pawn_attacks(enemy, ep_to);
        for from in ep_attackers {
            let cap_sq = Square::from_coords(ep_to.file(), from.rank());
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(ep_to);
            if (attacks::rook_attacks(king, occ_after) & enemy_ortho).is_empty()
                && (attacks::bishop_attacks(king, occ_after) & enemy_diag).is_empty()
            {
                moves.push(Move::EnPassant { from, to: ep_to });
            }
        }
    }

    // 2. Normal pawn captures and capture-promotions (west then east).
    let (west_caps, west_back, east_caps, east_back) = match us {
        Color::White => (
            Bitboard((our_pawns & NOT_FILE_A).0 << 7) & them,
            -7i32,
            Bitboard((our_pawns & NOT_FILE_H).0 << 9) & them,
            -9i32,
        ),
        Color::Black => (
            Bitboard((our_pawns & NOT_FILE_A).0 >> 9) & them,
            9i32,
            Bitboard((our_pawns & NOT_FILE_H).0 >> 7) & them,
            7i32,
        ),
    };
    push_pawn_captures(board, king, pinned, west_caps, west_back, &mut moves);
    push_pawn_captures(board, king, pinned, east_caps, east_back, &mut moves);

    // 3. Knight captures (pinned knights can never move).
    for from in (us_bb & board.knights()) & !pinned {
        for to in attacks::knight_attacks(from) & them {
            moves.push(Move::Normal {
                role: Role::Knight,
                from,
                capture: board.role_at(to),
                to,
                promotion: None,
            });
        }
    }

    // 4. Bishop captures.
    for from in us_bb & board.bishops() {
        let mut targets = attacks::bishop_attacks(from, occ) & them;
        if targets.is_empty() {
            continue;
        }
        if pinned.contains(from) {
            targets &= attacks::ray(king, from);
        }
        for to in targets {
            moves.push(Move::Normal {
                role: Role::Bishop,
                from,
                capture: board.role_at(to),
                to,
                promotion: None,
            });
        }
    }

    // 5. Rook captures.
    for from in us_bb & board.rooks() {
        let mut targets = attacks::rook_attacks(from, occ) & them;
        if targets.is_empty() {
            continue;
        }
        if pinned.contains(from) {
            targets &= attacks::ray(king, from);
        }
        for to in targets {
            moves.push(Move::Normal {
                role: Role::Rook,
                from,
                capture: board.role_at(to),
                to,
                promotion: None,
            });
        }
    }

    // 6. Queen captures.
    for from in us_bb & board.queens() {
        let mut targets = attacks::queen_attacks(from, occ) & them;
        if targets.is_empty() {
            continue;
        }
        if pinned.contains(from) {
            targets &= attacks::ray(king, from);
        }
        for to in targets {
            moves.push(Move::Normal {
                role: Role::Queen,
                from,
                capture: board.role_at(to),
                to,
                promotion: None,
            });
        }
    }

    // 7. King captures (removing our king from occupancy guards against x-ray rays).
    push_king_captures(board, king, enemy, them, occ, &mut moves);

    moves
}

/// Fast capture evasion generator when the side to move is in check.
fn generate_captures_in_check(pos: &Chess, checkers: Bitboard) -> MoveList {
    let mut moves = MoveList::new();
    let board = pos.board();
    let us = pos.turn();
    let enemy = !us;
    let us_bb = board.by_color(us);
    let them = board.by_color(enemy);
    let occ = board.occupied();

    let Some(king) = board.king_of(us) else {
        return moves;
    };

    let our_pawns = us_bb & board.pawns();

    // 1. En passant evasions (capturing a checking pawn or blocking a slider check).
    if let Some(ep_to) = pos.ep_square(EnPassantMode::Always) {
        let ep_attackers = our_pawns & attacks::pawn_attacks(enemy, ep_to);
        for from in ep_attackers {
            let cap_sq = Square::from_coords(ep_to.file(), from.rank());
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(ep_to);
            if board
                .attacks_to(king, enemy, occ_after)
                .without(cap_sq)
                .is_empty()
            {
                moves.push(Move::EnPassant { from, to: ep_to });
            }
        }
    }

    // 2. King capture evasions (always checked with king removed from occupancy).
    push_king_captures(board, king, enemy, them, occ, &mut moves);

    // 3. In single check, unpinned non-king pieces may capture the checking piece.
    let Some(checker) = checkers.single_square() else {
        return moves;
    };

    let enemy_ortho = them & board.rooks_and_queens();
    let enemy_diag = them & board.bishops_and_queens();
    let pinned = compute_pinned(king, occ, enemy_ortho, enemy_diag);
    let target = Bitboard::from_square(checker);
    let capture = board.role_at(checker);

    let (west_caps, west_back, east_caps, east_back) = match us {
        Color::White => (
            Bitboard((our_pawns & NOT_FILE_A).0 << 7) & target,
            -7i32,
            Bitboard((our_pawns & NOT_FILE_H).0 << 9) & target,
            -9i32,
        ),
        Color::Black => (
            Bitboard((our_pawns & NOT_FILE_A).0 >> 9) & target,
            9i32,
            Bitboard((our_pawns & NOT_FILE_H).0 >> 7) & target,
            7i32,
        ),
    };
    push_pawn_captures(board, king, pinned, west_caps, west_back, &mut moves);
    push_pawn_captures(board, king, pinned, east_caps, east_back, &mut moves);

    let unpinned_us = us_bb & !pinned;

    for from in attacks::knight_attacks(checker) & unpinned_us & board.knights() {
        moves.push(Move::Normal {
            role: Role::Knight,
            from,
            capture,
            to: checker,
            promotion: None,
        });
    }
    for from in attacks::bishop_attacks(checker, occ) & unpinned_us & board.bishops() {
        moves.push(Move::Normal {
            role: Role::Bishop,
            from,
            capture,
            to: checker,
            promotion: None,
        });
    }
    for from in attacks::rook_attacks(checker, occ) & unpinned_us & board.rooks() {
        moves.push(Move::Normal {
            role: Role::Rook,
            from,
            capture,
            to: checker,
            promotion: None,
        });
    }
    for from in attacks::queen_attacks(checker, occ) & unpinned_us & board.queens() {
        moves.push(Move::Normal {
            role: Role::Queen,
            from,
            capture,
            to: checker,
            promotion: None,
        });
    }

    moves
}

/// Computes all single-blocker pieces lying between `king` and an aligned enemy slider.
#[inline]
fn compute_pinned(
    king: Square,
    occ: Bitboard,
    enemy_ortho: Bitboard,
    enemy_diag: Bitboard,
) -> Bitboard {
    let snipers = (attacks::rook_attacks(king, Bitboard::EMPTY) & enemy_ortho)
        | (attacks::bishop_attacks(king, Bitboard::EMPTY) & enemy_diag);

    let mut pinned = Bitboard::EMPTY;
    for sniper in snipers {
        let between = attacks::between(king, sniper) & occ;
        if !between.more_than_one() {
            pinned |= between;
        }
    }
    pinned
}

#[inline]
fn push_pawn_captures(
    board: &Board,
    king: Square,
    pinned: Bitboard,
    caps: Bitboard,
    back_offset: i32,
    moves: &mut MoveList,
) {
    if caps.is_empty() {
        return;
    }

    for to in caps & !Bitboard::BACKRANKS {
        let from = Square::new((to as u32).wrapping_add_signed(back_offset));
        if pinned.contains(from) && !attacks::aligned(king, from, to) {
            continue;
        }
        moves.push(Move::Normal {
            role: Role::Pawn,
            from,
            capture: board.role_at(to),
            to,
            promotion: None,
        });
    }

    let promos = caps & Bitboard::BACKRANKS;
    if promos.any() {
        for to in promos {
            let from = Square::new((to as u32).wrapping_add_signed(back_offset));
            if pinned.contains(from) && !attacks::aligned(king, from, to) {
                continue;
            }
            let capture = board.role_at(to);
            for promotion in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight] {
                moves.push(Move::Normal {
                    role: Role::Pawn,
                    from,
                    capture,
                    to,
                    promotion: Some(promotion),
                });
            }
        }
    }
}

#[inline]
fn push_king_captures(
    board: &Board,
    king: Square,
    enemy: Color,
    them: Bitboard,
    occ: Bitboard,
    moves: &mut MoveList,
) {
    let king_caps = attacks::king_attacks(king) & them;
    if king_caps.is_empty() {
        return;
    }
    let occ_without_king = occ ^ Bitboard::from_square(king);
    for to in king_caps {
        if board.attacks_to(to, enemy, occ_without_king).is_empty() {
            moves.push(Move::Normal {
                role: Role::King,
                from: king,
                capture: board.role_at(to),
                to,
                promotion: None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::fen::Fen;
    use shakmaty::{CastlingMode, Chess, Move, Position};

    use crate::uci::debug::BENCH_FENS;

    use super::*;

    fn move_sort_key(mv: &Move) -> (u8, u8, u8, u8, u8) {
        match *mv {
            Move::Normal {
                role,
                from,
                capture,
                to,
                promotion,
            } => (
                0,
                role as u8,
                from as u8,
                to as u8,
                (capture.map_or(0, |r| r as u8) << 4) | promotion.map_or(0, |r| r as u8),
            ),
            Move::EnPassant { from, to } => (1, 0, from as u8, to as u8, 0),
            Move::Castle { king, rook } => (2, 0, king as u8, rook as u8, 0),
            Move::Put { role, to } => (3, role as u8, 0, to as u8, 0),
        }
    }

    fn assert_captures_exact(pos: &Chess, mode: CastlingMode) {
        let expected = pos.capture_moves();
        let actual = generate_captures(pos);

        // Verify exact sequence match as well as sorted set match.
        let mut expected_sorted: Vec<Move> = expected.iter().cloned().collect();
        let mut actual_sorted: Vec<Move> = actual.iter().cloned().collect();
        expected_sorted.sort_by_key(move_sort_key);
        actual_sorted.sort_by_key(move_sort_key);

        assert_eq!(
            actual_sorted,
            expected_sorted,
            "sorted capture set mismatch for FEN {}",
            Fen::from_position(pos.clone(), EnPassantMode::Always)
        );
        assert_eq!(
            actual.as_slice(),
            expected.as_slice(),
            "capture ordering mismatch for FEN {} ({mode:?})",
            Fen::from_position(pos.clone(), EnPassantMode::Always)
        );

        if !pos.is_check() {
            let fast = generate_captures_not_in_check(pos);
            assert_eq!(
                fast.as_slice(),
                expected.as_slice(),
                "not-in-check fast path mismatch for FEN {}",
                Fen::from_position(pos.clone(), EnPassantMode::Always)
            );
        }
    }

    fn dfs_verify(pos: &Chess, depth: u32, mode: CastlingMode, visited: &mut usize) {
        *visited += 1;
        assert_captures_exact(pos, mode);
        if depth == 0 {
            return;
        }
        for mv in pos.legal_moves() {
            let mut child = pos.clone();
            child.play_unchecked(&mv);
            dfs_verify(&child, depth - 1, mode, visited);
        }
    }

    fn parse_fen(fen: &str, mode: CastlingMode) -> Chess {
        fen.parse::<Fen>()
            .unwrap_or_else(|e| panic!("invalid FEN '{fen}': {e}"))
            .into_position(mode)
            .unwrap_or_else(|e| panic!("illegal position '{fen}': {e}"))
    }

    #[test]
    fn bench_fens_two_ply_dfs_exact() {
        let mut visited = 0usize;
        for fen in BENCH_FENS {
            let pos = parse_fen(fen, CastlingMode::Standard);
            dfs_verify(&pos, 2, CastlingMode::Standard, &mut visited);
        }
        assert!(
            visited >= 15_000,
            "expected at least 15,000 positions across BENCH_FENS 2-ply DFS, got {visited}"
        );
    }

    #[test]
    fn kiwipete_three_ply_dfs_exact() {
        let kiwipete = parse_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            CastlingMode::Standard,
        );
        let mut visited = 0usize;
        dfs_verify(&kiwipete, 3, CastlingMode::Standard, &mut visited);
        // Root (1) + ply 1 (48) + ply 2 (2039) + ply 3 (97862) = 99,950 positions.
        assert_eq!(visited, 1 + 48 + 2_039 + 97_862);
    }

    #[test]
    fn en_passant_horizontal_and_diagonal_pins_exact() {
        // Classic Perft Position 3 with horizontal EP pin (plus 3-ply DFS).
        let ep_perft3 = parse_fen(
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            CastlingMode::Standard,
        );
        let mut visited = 0usize;
        dfs_verify(&ep_perft3, 3, CastlingMode::Standard, &mut visited);
        assert!(visited > 2_000);

        let ep_fens = [
            // White horizontal EP pin (left-to-right and right-to-left)
            "8/8/8/KPp4r/8/8/8/7k w - c6 0 1",
            "8/8/8/r4pPK/8/8/8/k7 w - f6 0 1",
            "8/8/8/K1Pp3q/8/8/8/7k w - d6 0 1",
            // Black horizontal EP pin (left-to-right and right-to-left)
            "7K/8/8/8/R4Ppk/8/8/8 b - f3 0 1",
            "7K/8/8/8/k1pP3R/8/8/8 b - d3 0 1",
            "7K/8/8/8/Q3pP1k/8/8/8 b - f3 0 1",
            // Double EP attackers where one is vertically pinned and the other is legal
            "q6k/8/8/PpP5/8/8/8/K7 w - b6 0 1",
            "k6r/8/8/5pPp/8/8/8/7K w - f6 0 1",
            "Q6K/8/8/8/pPp5/8/8/k7 b - b3 0 1",
            // Diagonal pin along EP ray (legal!) vs uncovering diagonal pin via captured pawn (illegal!)
            "7b/8/8/4Pp2/8/8/1K6/7k w - f6 0 1",
            "6b1/8/8/3Pp3/8/8/1K6/7k w - e6 0 1",
            "7k/8/1b6/2pP4/8/8/5K2/8 w - c6 0 1",
            "7K/1k6/8/8/4pP2/8/8/7B b - f3 0 1",
            "7K/1k6/8/8/3pP3/8/8/6B1 b - e3 0 1",
            // EP capturing a checking pawn (legal and horizontally pinned illegal)
            "8/8/8/3pP3/5K2/8/8/7k w - d6 0 1",
            "8/8/8/r2pPK2/8/8/8/7k w - d6 0 1",
            "7K/8/8/2k5/3pP3/8/8/8 b - e3 0 1",
            "7K/8/8/8/2kpP2R/8/8/8 b - e3 0 1",
        ];

        for fen in ep_fens {
            let pos = parse_fen(fen, CastlingMode::Standard);
            assert_captures_exact(&pos, CastlingMode::Standard);
        }
    }

    #[test]
    fn pinned_promotions_knights_sliders_and_king_xray_captures_exact() {
        let edge_fens = [
            // White pawn on 7th rank pinned diagonally (can capture pinner with 4 promos, not other side)
            "2q1r2k/3P4/8/8/8/8/8/7K w - - 0 1",
            "2r1b2k/3P4/8/8/8/8/8/K7 w - - 0 1",
            // White pawn on 7th rank pinned vertically (no diagonal capture-promotions legal)
            "3r3k/2nP1n2/8/8/8/8/8/3K4 w - - 0 1",
            // Black pawn on 2nd rank pinned diagonally and vertically
            "7k/8/8/8/8/8/3p4/2Q1R2K b - - 0 1",
            "3k4/8/8/8/8/8/2Np1N2/3R3K b - - 0 1",
            // Pinned knights (orthogonally & diagonally) with enemy pieces in knight range
            "4r2k/2p3p1/8/4N3/8/8/8/4K3 w - - 0 1",
            "7b/8/4p3/4N3/3p4/8/1K6/7k w - - 0 1",
            // Pinned bishop, rook, queen capturing along vs off pin ray
            "3r3k/8/8/2pR1p2/8/8/8/3K4 w - - 0 1",
            "7b/8/4p3/4B3/3p4/8/1K6/7k w - - 0 1",
            "3r3k/8/8/2pQ1p2/8/8/8/3K4 w - - 0 1",
            "7b/8/2p3p1/4Q3/8/8/1K6/7k w - - 0 1",
            // King capturing defended pieces (by pawn, knight, bishop, rook, queen, king)
            "7k/8/8/3p4/2pKp3/3p4/8/8 w - - 0 1",
            "4r2k/8/3n4/4q3/3Kp3/8/8/8 w - - 0 1",
            "8/8/3k4/3p4/4K3/8/8/8 w - - 0 1",
            // King in check by slider with undefended enemy piece BEHIND king along slider ray (x-ray!)
            "4r2k/8/8/8/4K3/4p3/8/8 w - - 0 1",
            "7b/8/8/8/4K3/3p4/8/7k w - - 0 1",
            "8/8/8/8/r3Kp2/8/8/7k w - - 0 1",
            // Double check with adjacent enemy pieces (only safe king captures legal)
            "4r2k/8/5n2/8/3pKp2/4p3/8/8 w - - 0 1",
            "4r2k/7b/8/8/3pKp2/3pp3/8/8 w - - 0 1",
            // Single check capturable by pawn promotion, knight, bishop, rook, queen, and king
            "3n3k/2P1P3/5N2/8/3R4/8/1B3Q2/3K4 w - - 0 1",
            "3r3k/2P1P3/5N2/8/8/8/1B3Q2/3K4 w - - 0 1",
            // Single check where a pinned piece cannot capture the checker
            "4r2k/8/3n4/8/4K3/4R3/8/4q3 w - - 0 1",
        ];

        for fen in edge_fens {
            let pos = parse_fen(fen, CastlingMode::Standard);
            assert_captures_exact(&pos, CastlingMode::Standard);
            // Also verify 1 ply deeper from every edge position.
            let mut visited = 0usize;
            dfs_verify(&pos, 1, CastlingMode::Standard, &mut visited);
        }
    }

    #[test]
    fn chess960_positions_two_ply_dfs_exact() {
        let fens_960 = [
            "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1",
            "rkrnnqbb/pppppppp/8/8/8/8/PPPPPPPP/RKRNNQBB w CAca - 0 1",
            "r1k1r3/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R1K1R3 w EAea - 0 1",
            "rk1r2b1/ppp2ppp/2n1pn2/3pP3/3P4/2PB1N2/PP3PPP/RK1R2B1 w DAda d6 0 10",
        ];

        let mut visited = 0usize;
        for fen in fens_960 {
            let pos = parse_fen(fen, CastlingMode::Chess960);
            dfs_verify(&pos, 2, CastlingMode::Chess960, &mut visited);
        }
        assert!(visited > 2_000);
    }
}
