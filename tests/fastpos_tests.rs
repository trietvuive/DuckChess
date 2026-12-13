//! Comprehensive perft, Chess960, and randomized `shakmaty` differential fuzz tests
//! for `FastPos`, `FastMove`, make/unmake, null moves, Zobrist64, and movegen.

use duck_chess::engine::board::{FastMove, FastMoveList, FastPos, fast_perft};
use duck_chess::engine::position_hash;
use duck_chess::engine::tt::PackedMove;
use duck_chess::uci::debug::BENCH_FENS;
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move, Position};

fn parse_fen(fen: &str, mode: CastlingMode) -> Chess {
    fen.parse::<Fen>()
        .unwrap_or_else(|e| panic!("invalid FEN '{fen}': {e}"))
        .into_position(mode)
        .unwrap_or_else(|e| panic!("illegal position '{fen}': {e}"))
}

/// Snapshot of all mutable `FastPos` state for exact unmake restoration checks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PosSnapshot {
    hash: u64,
    pawn_hash: u64,
    non_pawn_hashes: [u64; 2],
    castling_rights: u8,
    ep_sq: Option<shakmaty::Square>,
    halfmoves: u32,
    checkers: shakmaty::Bitboard,
    turn: shakmaty::Color,
    pieces: [u64; 12],
    mailbox: [u8; 64],
}

impl PosSnapshot {
    fn capture(pos: &FastPos) -> Self {
        let mut mailbox = [0u8; 64];
        for (i, slot) in mailbox.iter_mut().enumerate() {
            *slot = pos.piece_code_at(shakmaty::Square::new(i as u32));
        }
        Self {
            hash: pos.hash(),
            pawn_hash: pos.pawn_hash(),
            non_pawn_hashes: pos.non_pawn_hashes(),
            castling_rights: pos.castling_rights(),
            ep_sq: pos.ep_square_raw(),
            halfmoves: pos.halfmoves(),
            checkers: pos.checkers(),
            turn: pos.turn(),
            pieces: pos.piece_bitboards(),
            mailbox,
        }
    }
}

struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn verify_position_invariants(fp: &mut FastPos, chess: &Chess, rng: &mut XorShift64) {
    let fen_dbg = || Fen::from_position(chess.clone(), EnPassantMode::Always).to_string();

    assert_eq!(fp.turn(), chess.turn(), "turn mismatch on {}", fen_dbg());
    assert_eq!(
        fp.hash(),
        position_hash(chess),
        "Zobrist64 mismatch on {}",
        fen_dbg()
    );
    assert_eq!(
        fp.checkers(),
        chess.checkers(),
        "checkers mismatch on {}",
        fen_dbg()
    );
    assert_eq!(
        fp.is_check(),
        chess.is_check(),
        "is_check mismatch on {}",
        fen_dbg()
    );
    assert_eq!(
        fp.is_insufficient_material(),
        chess.is_insufficient_material(),
        "insufficient material mismatch on {}",
        fen_dbg()
    );
    assert_eq!(
        fp.halfmoves(),
        chess.halfmoves(),
        "halfmoves mismatch on {}",
        fen_dbg()
    );
    assert_eq!(
        fp.ep_square_raw(),
        chess.ep_square(EnPassantMode::Always),
        "raw EP mismatch on {}",
        fen_dbg()
    );
    let fresh = FastPos::from_chess(chess);
    assert_eq!(
        fp.pawn_hash(),
        fresh.pawn_hash(),
        "incremental pawn_hash mismatch on {}",
        fen_dbg()
    );
    assert_eq!(
        fp.non_pawn_hashes(),
        fresh.non_pawn_hashes(),
        "incremental non_pawn_hashes mismatch on {}",
        fen_dbg()
    );

    // 1. Exact legal move list match (set AND canonical order).
    let expected_legals = chess.legal_moves();
    let mut actual_legals = FastMoveList::new();
    fp.generate_legal_moves(&mut actual_legals);
    let actual_sm: Vec<Move> = actual_legals.iter().map(|&m| m.to_shakmaty(fp)).collect();
    assert_eq!(
        actual_sm.as_slice(),
        expected_legals.as_slice(),
        "legal_moves mismatch on {}",
        fen_dbg()
    );

    // 2. Exact capture move list match + disjoint split (captures+qpromos U quiets+underpromos).
    let expected_caps = chess.capture_moves();
    let mut actual_caps = FastMoveList::new();
    fp.generate_captures(&mut actual_caps);
    let actual_caps_sm: Vec<Move> = actual_caps.iter().map(|&m| m.to_shakmaty(fp)).collect();
    assert_eq!(
        actual_caps_sm.as_slice(),
        expected_caps.as_slice(),
        "capture_moves mismatch on {}",
        fen_dbg()
    );

    if !fp.is_check() {
        let mut split_caps = FastMoveList::new();
        let mut split_quiets = FastMoveList::new();
        let pinned = fp.generate_legal_captures_and_qpromos(&mut split_caps);
        fp.generate_legal_quiets_and_underpromos_with_pinned(pinned, &mut split_quiets);
        let mut split_quiets_wrapper = FastMoveList::new();
        fp.generate_legal_quiets_and_underpromos(&mut split_quiets_wrapper);
        assert_eq!(
            split_quiets.as_slice(),
            split_quiets_wrapper.as_slice(),
            "split quiet movegen pinned vs wrapper mismatch on {}",
            fen_dbg()
        );
        let mut union: Vec<u16> = split_caps
            .iter()
            .chain(split_quiets.iter())
            .map(|m| m.raw())
            .collect();
        let union_len = union.len();
        union.sort_unstable();
        union.dedup();
        assert_eq!(
            union.len(),
            union_len,
            "split movegen overlap on {}",
            fen_dbg()
        );
        let mut full: Vec<u16> = actual_legals.iter().map(|m| m.raw()).collect();
        full.sort_unstable();
        assert_eq!(union, full, "split movegen union mismatch on {}", fen_dbg());
    }

    // 3. PackedMove + decode_legal_quiet round-trip for every legal move + random probe fuzzing.
    for &fmv in actual_legals.iter() {
        let pm = fmv.to_packed();
        assert_eq!(
            fp.decode_packed_move(pm),
            Some(fmv),
            "decode_packed_move failed for {fmv:?} on {}",
            fen_dbg()
        );
        let expected_quiet = fmv.is_quiet().then_some(fmv);
        assert_eq!(
            fp.decode_legal_quiet(pm),
            expected_quiet,
            "decode_legal_quiet mismatch for {fmv:?} on {}",
            fen_dbg()
        );
    }
    for _ in 0..8 {
        let raw = (rng.next() as u16) & 0x7FFF;
        let pm = PackedMove::from_raw(raw);
        let fast_dec = fp.decode_packed_move(pm).map(|m| m.to_shakmaty(fp));
        let ref_dec = pm.to_move(chess);
        assert_eq!(
            fast_dec,
            ref_dec,
            "decode_packed_move mismatch for raw={raw:#06x} on {}",
            fen_dbg()
        );
        assert_eq!(
            fp.decode_legal_quiet(pm),
            fp.decode_packed_move(pm).filter(|m| m.is_quiet()),
            "decode_legal_quiet random probe mismatch for raw={raw:#06x} on {}",
            fen_dbg()
        );
    }

    // 4. Null-move round-trip when not in check.
    if !fp.is_check()
        && let Ok(null_chess) = chess.clone().swap_turn()
    {
        let before = PosSnapshot::capture(fp);
        fp.make_null_move();
        assert_eq!(fp.turn(), null_chess.turn());
        assert_eq!(
            fp.hash(),
            position_hash(&null_chess),
            "null-move Zobrist mismatch on {}",
            fen_dbg()
        );
        assert_eq!(fp.ep_square_raw(), None);
        assert_eq!(
            fp.halfmoves(),
            null_chess.halfmoves(),
            "null-move halfmoves mismatch on {}",
            fen_dbg()
        );
        assert_eq!(fp.checkers(), null_chess.checkers());
        assert_eq!(fp.pawn_hash(), before.pawn_hash);
        assert_eq!(fp.non_pawn_hashes(), before.non_pawn_hashes);
        fp.unmake_null_move();
        assert_eq!(
            PosSnapshot::capture(fp),
            before,
            "unmake_null_move failed to restore state on {}",
            fen_dbg()
        );
    }
}

#[test]
fn fast_perft_standard_positions_exact() {
    // Classic CPW perft suite (depths sized so debug builds run in <2s while verifying
    // all castling, EP pins, promotions, double checks, and quiet moves).
    let cases = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            4,
            197_281u64,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            3,
            97_862,
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43_238),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            3,
            9_467,
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            3,
            62_379,
        ),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            3,
            89_890,
        ),
    ];

    for (fen, depth, expected) in cases {
        let chess = parse_fen(fen, CastlingMode::Standard);
        let mut fp = FastPos::from_chess(&chess);
        let snap = PosSnapshot::capture(&fp);
        let nodes = fast_perft(&mut fp, depth);
        assert_eq!(nodes, expected, "perft mismatch for '{fen}' depth {depth}");
        assert_eq!(
            PosSnapshot::capture(&fp),
            snap,
            "fast_perft mutated FastPos state for '{fen}'"
        );
    }
}

#[test]
fn fast_perft_chess960_matches_shakmaty() {
    let fens_960 = [
        // Standard Chess960 starting layouts and overlapping king/rook castling edge cases.
        (
            "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1",
            3,
        ),
        (
            "rkrnnqbb/pppppppp/8/8/8/8/PPPPPPPP/RKRNNQBB w CAca - 0 1",
            3,
        ),
        ("rk2r2q/pppppppp/8/8/8/8/PPPPPPPP/RK2R2Q w AEae - 0 1", 3),
        ("1rk1r3/8/8/8/8/8/8/1RK1R3 w BEbe - 0 1", 3),
        // Backrank enemy rook behind castling rook (O-O-O exposes c1!)
        ("6k1/8/8/8/8/8/8/rR3K1R w BH - 0 1", 3),
        // King starts on g1/f1 overlapping destination squares
        ("4k3/8/8/8/8/8/8/R5KR w AH - 0 1", 3),
        ("4k3/8/8/8/8/8/8/R4KR1 w AG - 0 1", 3),
    ];

    for (fen, depth) in fens_960 {
        let chess = parse_fen(fen, CastlingMode::Chess960);
        let expected = shakmaty::perft(&chess, depth);
        let mut fp = FastPos::from_chess(&chess);
        let snap = PosSnapshot::capture(&fp);
        let actual = fast_perft(&mut fp, depth);
        assert_eq!(
            actual, expected,
            "Chess960 perft mismatch for '{fen}' depth {depth}"
        );
        assert_eq!(PosSnapshot::capture(&fp), snap);
    }
}

#[test]
fn fastpos_differential_fuzz_against_shakmaty() {
    let mut rng = XorShift64::new(0xD0C4_FA57_9051_2026);
    let mut visited_positions = 0usize;
    let mut verified_moves = 0usize;

    let mut seeds: Vec<(&str, CastlingMode)> = BENCH_FENS
        .iter()
        .map(|&f| (f, CastlingMode::Standard))
        .collect();
    seeds.extend([
        // Tricky EP horizontal/diagonal pins, checks, promotions, castling, low-material endgames.
        ("8/8/8/KPp4r/8/8/8/7k w - c6 0 1", CastlingMode::Standard),
        ("7K/8/8/8/R4Ppk/8/8/8 b - f3 0 1", CastlingMode::Standard),
        ("8/8/8/3pP3/5K2/8/8/7k w - d6 0 1", CastlingMode::Standard),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            CastlingMode::Standard,
        ),
        ("4k3/8/8/8/8/8/8/4KB2 w - - 0 1", CastlingMode::Standard),
        ("4k3/8/8/2b5/8/8/8/4KB2 w - - 0 1", CastlingMode::Standard),
        ("4k3/8/8/2n5/8/8/8/4KB2 w - - 0 1", CastlingMode::Standard),
        (
            "rk2r2q/pppppppp/8/8/8/8/PPPPPPPP/RK2R2Q w AEae - 0 1",
            CastlingMode::Chess960,
        ),
        ("6k1/8/8/8/8/8/8/rR3K1R w BH - 0 1", CastlingMode::Chess960),
        ("4k3/8/8/8/8/8/8/R4KR1 w AG - 0 1", CastlingMode::Chess960),
    ]);

    let mut fp = FastPos::default();

    // Run 3 randomized playouts per seed FEN (each up to 50 plies), checking every ply
    // and verifying make_move_with_check + unmake_move restoration on sampled sibling moves.
    for &(fen, mode) in &seeds {
        for _ in 0..3 {
            let mut chess = parse_fen(fen, mode);
            fp.reset_from_chess(&chess);

            let mut played: Vec<FastMove> = Vec::with_capacity(50);
            let mut snapshots: Vec<PosSnapshot> = Vec::with_capacity(51);

            for _ply in 0..50 {
                verify_position_invariants(&mut fp, &chess, &mut rng);
                visited_positions += 1;

                let mut legals = FastMoveList::new();
                fp.generate_legal_moves(&mut legals);
                if legals.is_empty() {
                    break;
                }

                // Spot-check up to 4 moves at this ply for gives_check + make/unmake parity.
                let snap = PosSnapshot::capture(&fp);
                let sample_count = legals.len().min(4);
                for s in 0..sample_count {
                    let idx = if s == 0 {
                        (rng.next() as usize) % legals.len()
                    } else {
                        (s * 7) % legals.len()
                    };
                    let fmv = legals[idx];
                    let sm = fmv.to_shakmaty(&fp);
                    let mut child_chess = chess.clone();
                    child_chess.play_unchecked(&sm);

                    let gives_check = fp.gives_check(fmv);
                    assert_eq!(gives_check, child_chess.is_check());

                    fp.make_move_with_check(fmv, gives_check);
                    assert_eq!(fp.hash(), position_hash(&child_chess));
                    assert_eq!(fp.checkers(), child_chess.checkers());
                    assert_eq!(fp.halfmoves(), child_chess.halfmoves());
                    fp.unmake_move(fmv);
                    assert_eq!(PosSnapshot::capture(&fp), snap);
                    verified_moves += 1;
                }

                // Advance along one random legal move.
                let pick = (rng.next() as usize) % legals.len();
                let fmv = legals[pick];
                let sm = fmv.to_shakmaty(&fp);
                let gives_check = fp.gives_check(fmv);

                snapshots.push(snap);
                played.push(fmv);
                fp.make_move_with_check(fmv, gives_check);
                chess.play_unchecked(&sm);
            }

            // Unwind the entire playout back to ply 0 and confirm exact state at every step.
            while let Some(fmv) = played.pop() {
                fp.unmake_move(fmv);
                let expected_snap = snapshots.pop().unwrap();
                assert_eq!(PosSnapshot::capture(&fp), expected_snap);
            }
        }
    }

    assert!(
        visited_positions >= 2_500,
        "expected >=2500 fuzzed positions, got {visited_positions}"
    );
    assert!(
        verified_moves >= 8_000,
        "expected >=8000 make/unmake checks, got {verified_moves}"
    );
}

#[test]
fn decode_legal_quiet_exhaustive_64x64x8_matches_generate_legal_moves() {
    let fens = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            CastlingMode::Standard,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            CastlingMode::Standard,
        ),
        (
            "r1bq1rk1/ppp1b1pp/2n1p3/3pPp2/3P4/2N2N2/PPP1BPPP/R1BQ1RK1 w - f6 0 8",
            CastlingMode::Standard,
        ),
        ("1n1r3k/2P5/8/8/8/8/8/2K5 w - - 0 1", CastlingMode::Standard),
        ("4r2k/8/8/8/8/4N3/3R4/4K3 w - - 0 1", CastlingMode::Standard),
        ("4r2k/8/8/8/6b1/8/8/4K3 w - - 0 1", CastlingMode::Standard),
        (
            "r3k2r/8/8/8/8/2b5/8/R3K2R w KQkq - 0 1",
            CastlingMode::Standard,
        ),
        (
            "rk2r2q/pppppppp/8/8/8/8/PPPPPPPP/RK2R2Q w AEae - 0 1",
            CastlingMode::Chess960,
        ),
        ("6k1/8/8/8/8/8/8/rR3K1R w BH - 0 1", CastlingMode::Chess960),
        ("4k3/8/8/8/8/8/8/R4KR1 w AG - 0 1", CastlingMode::Chess960),
    ];

    for (fen, mode) in fens {
        let chess = parse_fen(fen, mode);
        let fp = FastPos::from_chess(&chess);
        let mut legals = FastMoveList::new();
        fp.generate_legal_moves(&mut legals);
        let expected_quiets = legals.iter().filter(|m| m.is_quiet()).count();

        let pinned_opt = if fp.is_check() {
            None
        } else {
            let mut tmp = FastMoveList::new();
            Some(fp.generate_legal_captures_and_qpromos(&mut tmp))
        };

        let mut found = 0usize;
        for promo in 0u16..8 {
            for from in 0u16..64 {
                for to in 0u16..64 {
                    let pm = PackedMove::from_raw(from | (to << 6) | (promo << 12));
                    let actual = fp.decode_legal_quiet(pm);
                    let expected = fp.decode_packed_move(pm).filter(|m| m.is_quiet());
                    assert_eq!(
                        actual, expected,
                        "decode_legal_quiet mismatch for from={from} to={to} promo={promo} on {fen}"
                    );
                    if let Some(pinned) = pinned_opt {
                        assert_eq!(
                            fp.decode_legal_quiet_with_pinned(pm, pinned),
                            expected,
                            "decode_legal_quiet_with_pinned mismatch for from={from} to={to} promo={promo} on {fen}"
                        );
                    }
                    if actual.is_some() {
                        found += 1;
                    }
                }
            }
        }
        assert_eq!(found, expected_quiets, "quiet count mismatch on {fen}");
    }
}

#[test]
#[ignore = "deeper release perft verification (startpos d5/d6, Kiwipete d4/d5, Pos3 d5, Pos4-6 d4)"]
fn fast_perft_deep_release_suite() {
    let cases = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            5,
            4_865_609u64,
        ),
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6,
            119_060_324,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            4,
            4_085_603,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            5,
            193_690_690,
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            4,
            422_333,
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            4,
            2_103_487,
        ),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            4,
            3_894_594,
        ),
    ];

    for (fen, depth, expected) in cases {
        let chess = parse_fen(fen, CastlingMode::Standard);
        let mut fp = FastPos::from_chess(&chess);
        assert_eq!(
            fast_perft(&mut fp, depth),
            expected,
            "deep perft mismatch for '{fen}' depth {depth}"
        );
    }
}
