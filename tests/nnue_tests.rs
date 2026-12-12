//! NNUE evaluation and accumulator integration tests.

use duck_chess::engine::eval::{EvalKind, Evaluator, MAX_EVAL, evaluate, nnue};
use duck_chess::engine::search::{SearchLimits, Searcher};
use shakmaty::{CastlingMode, Chess, Color, Move, Position, Role, Square, fen::Fen, uci::UciMove};

fn chess(fen: &str) -> Chess {
    let f: Fen = fen.parse().unwrap();
    f.into_position(CastlingMode::Standard).unwrap()
}

fn nnue_eval() -> Evaluator {
    Evaluator::with_backend(EvalKind::Nnue)
}

#[test]
fn default_evaluator_is_nnue_and_parses_uci() {
    assert_eq!(EvalKind::default(), EvalKind::Nnue);
    assert_eq!(Evaluator::new().backend(), EvalKind::Nnue);
    assert_eq!(Evaluator::default().backend(), EvalKind::Nnue);
    assert_eq!(
        Evaluator::from(EvalKind::Material).backend(),
        EvalKind::Material
    );

    assert_eq!(EvalKind::ALL, [EvalKind::Nnue, EvalKind::Material]);
    assert_eq!(EvalKind::Nnue.as_uci_str(), "NNUE");
    assert_eq!(EvalKind::Material.as_uci_str(), "Material");
    assert_eq!(EvalKind::Nnue.to_string(), "NNUE");
    assert_eq!(EvalKind::Material.to_string(), "Material");

    assert_eq!(EvalKind::parse_uci("nnue"), Some(EvalKind::Nnue));
    assert_eq!(EvalKind::parse_uci(" NNUE "), Some(EvalKind::Nnue));
    assert_eq!(EvalKind::parse_uci("material"), Some(EvalKind::Material));
    assert_eq!(EvalKind::parse_uci("Material"), Some(EvalKind::Material));
    assert_eq!(EvalKind::parse_uci("unknown"), None);
    assert_eq!("NNUE".parse::<EvalKind>(), Ok(EvalKind::Nnue));
    assert_eq!("Material".parse::<EvalKind>(), Ok(EvalKind::Material));
    assert!("invalid".parse::<EvalKind>().is_err());

    let pos = Chess::default();
    assert_eq!(evaluate(&pos), nnue_eval().evaluate(&pos));
}

#[test]
fn nnue_startpos_is_small_and_deterministic() {
    let pos = Chess::default();
    let score = nnue_eval().evaluate(&pos);
    assert_eq!(score, nnue_eval().evaluate(&pos));
    assert!(
        score.abs() < 150,
        "startpos NNUE eval {score} is unexpectedly large",
    );
}

#[test]
fn nnue_exact_mirror_symmetry() {
    let ev = nnue_eval();

    let white_e4 = chess("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    let black_e5 = chess("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    assert_eq!(ev.evaluate(&white_e4), ev.evaluate(&black_e5));

    let white_pawn_e4 = chess("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
    let black_pawn_e5 = chess("4k3/8/8/4p3/8/8/8/4K3 b - - 0 1");
    assert_eq!(ev.evaluate(&white_pawn_e4), ev.evaluate(&black_pawn_e5));
}

#[test]
fn nnue_distinguishes_material_imbalance() {
    let ev = nnue_eval();
    let start = ev.evaluate(&Chess::default());

    let missing_pieces = [
        (
            "knight",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1",
        ),
        (
            "bishop",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RN1QKBNR w KQkq - 0 1",
        ),
        (
            "rook",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1",
        ),
        (
            "queen",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
        ),
    ];

    for (name, fen) in missing_pieces {
        let pos_w = chess(fen);
        let pos_b = chess(&fen.replace(" w ", " b "));
        let score_w = ev.evaluate(&pos_w);
        let score_b = ev.evaluate(&pos_b);

        assert!(
            score_w < start - 200,
            "White missing {name} should score well below startpos ({start}): got {score_w}",
        );
        assert!(
            score_b > start + 200,
            "Black up a {name} should score well above startpos ({start}): got {score_b}",
        );
    }
}

#[test]
fn nnue_insufficient_material_returns_zero() {
    let ev = nnue_eval();
    for fen in [
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/4N3/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/4B3/8/8/4K3 w - - 0 1",
    ] {
        assert_eq!(ev.evaluate(&chess(fen)), 0);
    }
}

#[test]
fn nnue_scores_within_bounds_on_diverse_positions() {
    let ev = nnue_eval();
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppppppp/2n5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "4k3/8/8/8/8/8/QQQQ1QQQ/4K3 w - - 0 1",
    ];
    for fen in fens {
        let score = ev.evaluate(&chess(fen));
        assert!(
            score.abs() <= MAX_EVAL,
            "NNUE score {score} exceeded MAX_EVAL on {fen}",
        );
    }
}

#[test]
fn nnue_incremental_accumulator_matches_full_refresh() {
    // 1. Quiet move: 1. e2e4
    let start = Chess::default();
    let mut acc = nnue::Accumulator::from_position(&start);
    let e2e4 = Move::Normal {
        role: Role::Pawn,
        from: Square::E2,
        capture: None,
        to: Square::E4,
        promotion: None,
    };
    let after_e4 = start.clone().play(&e2e4).unwrap();
    acc.remove_piece(Role::Pawn, Color::White, Square::E2);
    acc.add_piece(Role::Pawn, Color::White, Square::E4);

    let refreshed = nnue::Accumulator::from_position(&after_e4);
    assert_eq!(acc, refreshed);
    assert_eq!(acc.evaluate(after_e4.turn()), nnue::evaluate(&after_e4));

    // 2. Capture + promotion: a7xb8=Q
    let promo_pos = chess("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    let mut promo_acc = nnue::Accumulator::from_position(&promo_pos);
    let axb8q = Move::Normal {
        role: Role::Pawn,
        from: Square::A7,
        capture: Some(Role::Knight),
        to: Square::B8,
        promotion: Some(Role::Queen),
    };
    let after_promo = promo_pos.clone().play(&axb8q).unwrap();
    promo_acc.remove_piece(Role::Pawn, Color::White, Square::A7);
    promo_acc.remove_piece(Role::Knight, Color::Black, Square::B8);
    promo_acc.add_piece(Role::Queen, Color::White, Square::B8);

    let promo_refreshed = nnue::Accumulator::from_position(&after_promo);
    assert_eq!(promo_acc, promo_refreshed);
    assert_eq!(
        promo_acc.evaluate(after_promo.turn()),
        nnue::evaluate(&after_promo),
    );
}

#[test]
fn evaluator_backend_switch() {
    let pos = Chess::default();

    let mut ev = Evaluator::new();
    assert_eq!(ev.backend(), EvalKind::Nnue);
    let nnue_score = ev.evaluate(&pos);

    ev.set_backend(EvalKind::Material);
    assert_eq!(ev.backend(), EvalKind::Material);
    let mat_score = ev.evaluate(&pos);

    assert!(nnue_score.abs() < 150);
    assert!(mat_score.abs() < 100);
}

#[test]
fn accumulator_stack_matches_full_eval_for_all_move_types() {
    let ev = nnue_eval();

    // Helper: run every legal move from `fen`, verify exact equivalence with and
    // without intermediate evaluation, and return the tested moves.
    let verify_all_legal_moves = |fen: &str| {
        let root = chess(fen);
        let mut stack = nnue::AccumulatorStack::new(&root);
        assert_eq!(stack.evaluate(&root), ev.evaluate(&root));

        let moves = root.legal_moves();
        assert!(!moves.is_empty(), "expected legal moves for {fen}");
        for mv in &moves {
            let next = root.clone().play(mv).unwrap();
            stack.push_move(&root, mv);
            assert_eq!(
                stack.evaluate(&next),
                ev.evaluate(&next),
                "mismatch after {mv:?} from {fen}",
            );
            stack.pop();
        }
        assert_eq!(stack.evaluate(&root), ev.evaluate(&root));
    };

    // Quiet moves, captures, and startpos transitions.
    verify_all_legal_moves("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

    // White quiet promotions and capture-promotions (all 4 roles).
    verify_all_legal_moves("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    // Black quiet promotions and capture-promotions (all 4 roles).
    verify_all_legal_moves("4k3/8/8/8/8/8/p7/1N2K3 b - - 0 1");

    // En passant for White (e5xd6) and Black (d4xe3).
    let white_ep = chess("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    let ep_moves_w: Vec<_> = white_ep
        .legal_moves()
        .into_iter()
        .filter(|m| matches!(m, Move::EnPassant { .. }))
        .collect();
    assert_eq!(ep_moves_w.len(), 1);
    verify_all_legal_moves("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");

    let black_ep = chess("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1");
    let ep_moves_b: Vec<_> = black_ep
        .legal_moves()
        .into_iter()
        .filter(|m| matches!(m, Move::EnPassant { .. }))
        .collect();
    assert_eq!(ep_moves_b.len(), 1);
    verify_all_legal_moves("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1");

    // Kingside & queenside castling for White and Black.
    let white_castle = chess("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    let castle_moves_w: Vec<_> = white_castle
        .legal_moves()
        .into_iter()
        .filter(|m| matches!(m, Move::Castle { .. }))
        .collect();
    assert_eq!(castle_moves_w.len(), 2);
    verify_all_legal_moves("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");

    let black_castle = chess("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1");
    let castle_moves_b: Vec<_> = black_castle
        .legal_moves()
        .into_iter()
        .filter(|m| matches!(m, Move::Castle { .. }))
        .collect();
    assert_eq!(castle_moves_b.len(), 2);
    verify_all_legal_moves("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1");
}

#[test]
fn accumulator_stack_null_moves_reset_and_insufficient_material() {
    let ev = nnue_eval();

    // Null moves interleaved with real moves (both lazy and materialized).
    let pos0 = chess("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    let mut stack = nnue::AccumulatorStack::new(&pos0);

    let m1 = pos0
        .legal_moves()
        .into_iter()
        .find(|m| matches!(m, Move::Castle { .. }))
        .expect("Kiwipete should have castling");
    let pos1 = pos0.clone().play(&m1).unwrap();
    stack.push_move(&pos0, &m1);

    // Null move while ply 1 is still dirty.
    let pos2 = pos1.clone().swap_turn().unwrap();
    stack.push_null();
    // Second consecutive null move.
    let pos3 = pos2.clone().swap_turn().unwrap();
    stack.push_null();

    // Real move after consecutive null moves, still without any prior evaluate().
    let m4 = pos3
        .legal_moves()
        .into_iter()
        .find(Move::is_capture)
        .expect("capture after null moves");
    let pos4 = pos3.clone().play(&m4).unwrap();
    stack.push_move(&pos3, &m4);

    assert_eq!(stack.evaluate(&pos4), ev.evaluate(&pos4));
    stack.pop();
    assert_eq!(stack.evaluate(&pos3), ev.evaluate(&pos3));
    stack.pop();
    assert_eq!(stack.evaluate(&pos2), ev.evaluate(&pos2));
    stack.pop();
    assert_eq!(stack.evaluate(&pos1), ev.evaluate(&pos1));
    stack.pop();
    assert_eq!(stack.evaluate(&pos0), ev.evaluate(&pos0));

    // Reset mid-tree to a capture-into-insufficient-material position.
    stack.push_move(&pos0, &m1);
    let endgame = chess("4k3/8/8/8/4p3/3K4/8/8 w - - 0 1");
    stack.reset(&endgame);
    assert_eq!(stack.evaluate(&endgame), ev.evaluate(&endgame));

    let kxe4 = Move::Normal {
        role: Role::King,
        from: Square::D3,
        capture: Some(Role::Pawn),
        to: Square::E4,
        promotion: None,
    };
    let kvsk = endgame.clone().play(&kxe4).unwrap();
    stack.push_move(&endgame, &kxe4);
    assert_eq!(stack.evaluate(&kvsk), 0);
    assert_eq!(ev.evaluate(&kvsk), 0);
    stack.pop();
    assert_eq!(stack.evaluate(&endgame), ev.evaluate(&endgame));
}

#[test]
fn accumulator_stack_kiwipete_three_ply_dfs_matches_full_eval() {
    let ev = nnue_eval();
    let root = chess("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    let mut stack = nnue::AccumulatorStack::new(&root);
    assert_eq!(stack.evaluate(&root), ev.evaluate(&root));

    let mut visited = 0usize;
    let mut evaluated = 0usize;
    let mut saw_castle = false;
    let mut saw_ep = false;
    let mut saw_capture = false;

    // 3-ply DFS from Kiwipete: explore every root move (48), a representative set
    // of ply-2 responses (including all special moves), and ply-3 replies.
    // Deliberately skip evaluating some interior nodes so multi-ply lazy
    // materialization and un-evaluated cut-node pops are exercised too.
    let ply1_moves = root.legal_moves();
    for (i1, m1) in ply1_moves.iter().enumerate() {
        let p1 = root.clone().play(m1).unwrap();
        stack.push_move(&root, m1);
        visited += 1;

        if matches!(m1, Move::Castle { .. }) {
            saw_castle = true;
        }
        if m1.is_capture() {
            saw_capture = true;
        }

        // Only evaluate even ply-1 nodes so odd ply-1 nodes stay lazy until ply 2/3.
        if i1 % 2 == 0 {
            assert_eq!(
                stack.evaluate(&p1),
                ev.evaluate(&p1),
                "ply 1 mismatch after {m1:?}",
            );
            evaluated += 1;
        }

        // Occasionally test a null-move branch from ply 1 (when not in check).
        if i1 % 11 == 0
            && !p1.is_check()
            && let Ok(p1_null) = p1.clone().swap_turn()
        {
            stack.push_null();
            assert_eq!(
                stack.evaluate(&p1_null),
                ev.evaluate(&p1_null),
                "null-move mismatch after {m1:?}",
            );
            evaluated += 1;
            stack.pop();
        }

        let ply2_moves = p1.legal_moves();
        for (i2, m2) in ply2_moves.iter().enumerate() {
            let is_special = matches!(m2, Move::Castle { .. } | Move::EnPassant { .. })
                || m2.promotion().is_some();
            // Always walk all special moves and the first 6 replies at ply 2,
            // plus every 7th reply, keeping debug runtime fast while covering
            // hundreds of 3-ply transitions across all move types.
            if !is_special && i2 >= 6 && i2 % 7 != 0 {
                continue;
            }

            let p2 = p1.clone().play(m2).unwrap();
            stack.push_move(&p1, m2);
            visited += 1;

            if matches!(m2, Move::Castle { .. }) {
                saw_castle = true;
            }
            if matches!(m2, Move::EnPassant { .. }) {
                saw_ep = true;
            }

            // Skip evaluating some ply-2 nodes so ply-3 triggers multi-ply materialization.
            if i2 % 3 == 0 {
                assert_eq!(
                    stack.evaluate(&p2),
                    ev.evaluate(&p2),
                    "ply 2 mismatch after {m1:?} -> {m2:?}",
                );
                evaluated += 1;
            }

            let ply3_moves = p2.legal_moves();
            for (i3, m3) in ply3_moves.iter().enumerate() {
                let is_special3 = matches!(m3, Move::Castle { .. } | Move::EnPassant { .. })
                    || m3.promotion().is_some();
                if !is_special3 && i3 >= 4 && i3 % 11 != 0 {
                    continue;
                }

                let p3 = p2.clone().play(m3).unwrap();
                stack.push_move(&p2, m3);
                visited += 1;

                if matches!(m3, Move::EnPassant { .. }) {
                    saw_ep = true;
                }

                // Leave 1 in 5 leaves un-evaluated to test un-materialized pops.
                if i3 % 5 != 4 {
                    assert_eq!(
                        stack.evaluate(&p3),
                        ev.evaluate(&p3),
                        "ply 3 mismatch after {m1:?} -> {m2:?} -> {m3:?}",
                    );
                    evaluated += 1;
                }

                stack.pop();
            }

            stack.pop();
        }

        stack.pop();
    }

    assert!(visited > 1_000, "expected >1000 transitions, got {visited}");
    assert!(
        evaluated > 1_000,
        "expected >1000 evaluated nodes, got {evaluated}",
    );
    assert!(saw_castle, "Kiwipete 3-ply DFS should cover castling");
    assert!(saw_ep, "Kiwipete 3-ply DFS should cover en passant");
    assert!(saw_capture, "Kiwipete 3-ply DFS should cover captures");
    assert_eq!(stack.evaluate(&root), ev.evaluate(&root));

    // Also run a 2-ply DFS from a promotion-rich Perft position (position 5)
    // to exercise lazy multi-ply transitions through quiet & capture promotions.
    let promo_root = chess("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8");
    stack.reset(&promo_root);
    let mut saw_promo = false;
    for m1 in promo_root.legal_moves() {
        if m1.promotion().is_none() {
            continue;
        }
        saw_promo = true;
        let p1 = promo_root.clone().play(&m1).unwrap();
        stack.push_move(&promo_root, &m1);
        for m2 in p1.legal_moves() {
            let p2 = p1.clone().play(&m2).unwrap();
            stack.push_move(&p1, &m2);
            assert_eq!(
                stack.evaluate(&p2),
                ev.evaluate(&p2),
                "promo 2-ply mismatch after {m1:?} -> {m2:?}",
            );
            stack.pop();
        }
        assert_eq!(stack.evaluate(&p1), ev.evaluate(&p1));
        stack.pop();
    }
    assert!(saw_promo, "expected promotions in Perft position 5");
    assert_eq!(stack.evaluate(&promo_root), ev.evaluate(&promo_root));
}

#[test]
fn endgame_draw_scaling_and_winning_endgames() {
    let ev = nnue_eval();

    // 1. mtsp9liZ wrong-color bishop + h-pawn vs lone K (White and Black to move, plus a-file & Black side).
    let wrong_bishop_fens = [
        "7k/8/5K2/5B2/7P/8/8/8 w - - 0 1",
        "7k/7P/5K2/5B2/8/8/8/8 b - - 0 1",
        "8/6k1/4K3/5B2/7P/8/8/8 w - - 0 1",
        "k7/8/1K6/P7/8/8/8/2B5 w - - 0 1",
        "k7/P1K5/8/8/8/2B5/8/8 w - - 0 1",
        "8/8/8/7p/5b2/5k2/8/7K b - - 0 1",
    ];
    for fen in wrong_bishop_fens {
        let pos = chess(fen);
        let score = ev.evaluate(&pos);
        let mut stack = nnue::AccumulatorStack::new(&pos);
        assert_eq!(stack.evaluate(&pos), score, "stack mismatch on {fen}");
        assert!(
            score.abs() < 30,
            "wrong-bishop rook-pawn draw should evaluate near 0 (<30 cp), got {score} on {fen}",
        );
    }

    // Right-color bishop + h-pawn (dark-squared bishop controls h8) remains winning.
    let right_bishop = chess("7k/8/5K2/4B3/7P/8/8/8 w - - 0 1");
    let right_score = ev.evaluate(&right_bishop);
    assert!(
        right_score > 150,
        "right-color bishop + rook pawn should remain winning, got {right_score}",
    );

    // Wrong-color bishop + h-pawn where defending king is shouldered / cut off by the attacking
    // king (f7 cuts off d8 from h8) must NOT be scaled down to a draw.
    for fen in [
        "3k4/5K2/8/5B2/7P/8/8/8 w - - 0 1",
        "3k4/5K2/8/5B2/7P/8/8/8 b - - 0 1",
    ] {
        let shouldered = chess(fen);
        let raw = nnue::evaluate(&shouldered);
        let score = ev.evaluate(&shouldered);
        assert_eq!(
            nnue::AccumulatorStack::new(&shouldered).evaluate(&shouldered),
            score
        );
        assert_eq!(
            score, raw,
            "shouldered wrong-bishop endgame should not be scaled down on {fen}"
        );
        assert!(
            score.abs() > 150,
            "shouldered wrong-bishop endgame should stay clearly winning, got {score} on {fen}",
        );
    }

    // Wrong-color bishop + h-pawn where defending king clearly beats both pawn and attacking
    // king to the corner is still scaled down.
    let clear_race_draw = chess("5k2/8/8/5B2/7P/2K5/8/8 w - - 0 1");
    let clear_race_score = ev.evaluate(&clear_race_draw);
    assert!(
        clear_race_score.abs() < 30,
        "unobstructed wrong-bishop corner race should scale near 0, got {clear_race_score}",
    );

    // 2. KNNvK evaluates near 0 (< 35 cp), while KBNvK, KBBvK, KBBvKN, and KRvK stay winning (> 250 cp).
    let knnvsk = chess("4k3/8/4K3/8/3NN3/8/8/8 w - - 0 1");
    let knnvsk_score = ev.evaluate(&knnvsk);
    assert_eq!(
        nnue::AccumulatorStack::new(&knnvsk).evaluate(&knnvsk),
        knnvsk_score
    );
    assert!(
        knnvsk_score.abs() < 35,
        "KNNvK should evaluate near 0 (<35 cp), got {knnvsk_score}",
    );

    for (name, fen) in [
        ("KBNvK", "4k3/8/4K3/8/3BN3/8/8/8 w - - 0 1"),
        ("KBBvK", "4k3/8/4K3/8/3BB3/8/8/8 w - - 0 1"),
        ("KBBvKN", "4k3/5n2/4K3/8/3BB3/8/8/8 w - - 0 1"),
        ("KRvK", "4k3/8/4K3/8/3R4/8/8/8 w - - 0 1"),
    ] {
        let pos = chess(fen);
        let score = ev.evaluate(&pos);
        assert_eq!(nnue::AccumulatorStack::new(&pos).evaluate(&pos), score);
        assert!(
            score > 250,
            "{name} should remain clearly winning (>250 cp), got {score}",
        );
    }

    // 3. Pawnless minor-piece draws (KBNvKB, KBBvKB) are heavily dampened, while KBBvKN is unscaled.
    for (name, fen) in [
        ("KBNvKB", "4k3/5b2/4K3/8/3BN3/8/8/8 w - - 0 1"),
        ("KBBvKB", "4k3/5b2/4K3/8/3BB3/8/8/8 w - - 0 1"),
    ] {
        let pos = chess(fen);
        let score = ev.evaluate(&pos);
        assert_eq!(nnue::AccumulatorStack::new(&pos).evaluate(&pos), score);
        assert!(
            score.abs() < 60,
            "{name} should be heavily dampened, got {score}",
        );
    }

    // Weak side with a pawn must not trigger the pawnless minor-piece draw scaler.
    let kbb_vs_knp = chess("4k3/5np1/4K3/8/3BB3/8/8/8 w - - 0 1");
    assert_eq!(ev.evaluate(&kbb_vs_knp), nnue::evaluate(&kbb_vs_knp));

    // 4. Pawnless KRvKB and KRBvKR are scaled down by 1/6.
    for (name, fen) in [
        ("KRvKB", "8/8/8/3kb3/8/3K4/3R4/8 w - - 0 1"),
        ("KRBvKR", "3rk3/8/8/8/3B4/3K4/3R4/8 w - - 0 1"),
    ] {
        let pos = chess(fen);
        let raw = nnue::evaluate(&pos);
        let scaled = ev.evaluate(&pos);
        assert_eq!(nnue::AccumulatorStack::new(&pos).evaluate(&pos), scaled);
        assert_eq!(
            scaled,
            raw / 6,
            "{name} should scale by 1/6 (raw={raw}, scaled={scaled})",
        );
    }

    // 5. Opposite-colored bishops with pawns scale by 5/8, whereas same-colored bishops do not.
    let ocb = chess("4k3/4b3/8/4P3/3P4/3B4/4K3/8 w - - 0 1");
    let ocb_raw = nnue::evaluate(&ocb);
    let ocb_scaled = ev.evaluate(&ocb);
    assert_eq!(nnue::AccumulatorStack::new(&ocb).evaluate(&ocb), ocb_scaled);
    assert_eq!(ocb_scaled, (ocb_raw * 5) / 8);

    let scb = chess("4k3/3b4/8/4P3/3P4/3B4/4K3/8 w - - 0 1");
    assert_eq!(ev.evaluate(&scb), nnue::evaluate(&scb));
}

#[test]
fn rule50_dampening_scales_monotonically_and_matches_accumulator_stack() {
    let ev = nnue_eval();
    let base_fen = "4k3/8/4K3/8/3R4/8/8/8 w - -";

    let halfmoves = [0u32, 19, 20, 30, 40, 50, 75, 90, 100];
    let mut scores = Vec::with_capacity(halfmoves.len());
    for hm in halfmoves {
        let pos = chess(&format!("{base_fen} {hm} 40"));
        let full = ev.evaluate(&pos);
        let mut stack = nnue::AccumulatorStack::new(&pos);
        assert_eq!(
            stack.evaluate(&pos),
            full,
            "AccumulatorStack mismatch at halfmoves={hm}",
        );
        scores.push(full);
    }

    assert!(
        scores[0] > 300,
        "KRvK at hm=0 should be winning: {}",
        scores[0]
    );
    // hm < 20 is untouched (fast-path with zero division) and hm == 20 is continuous at 100%.
    assert_eq!(scores[1], scores[0], "hm=19 must remain untouched");
    assert_eq!(scores[2], scores[0], "hm=20 must be continuous at 100%");
    assert_eq!(scores[3], (scores[0] * 90) / 100, "hm=30 must be 90%");
    for pair in scores.windows(2) {
        assert!(
            pair[1] <= pair[0],
            "rule50 dampening must be monotonically non-increasing: {scores:?}",
        );
    }
    assert!(scores[5] < scores[0], "hm=50 should be strictly below hm=0");
    assert!(
        scores[7] < scores[5],
        "hm=90 should be strictly below hm=50"
    );
    assert_eq!(*scores.last().unwrap(), 0, "hm=100 must evaluate to 0");

    // Verify continuity at hm=40 (80% of hm=0) and symmetry when Black is winning (negative score).
    assert_eq!(scores[4], (scores[0] * 80) / 100);
    let black_win_0 = chess("4k3/8/4K3/8/3r4/8/8/8 w - - 0 40");
    let black_win_50 = chess("4k3/8/4K3/8/3r4/8/8/8 w - - 50 40");
    let black_win_100 = chess("4k3/8/4K3/8/3r4/8/8/8 w - - 100 40");
    let s0 = ev.evaluate(&black_win_0);
    let s50 = ev.evaluate(&black_win_50);
    let s100 = ev.evaluate(&black_win_100);
    assert!(s0 < -300);
    assert!(s50 > s0 && s50 < 0);
    assert_eq!(s100, 0);
    assert_eq!(
        nnue::AccumulatorStack::new(&black_win_50).evaluate(&black_win_50),
        s50
    );
    assert_eq!(
        nnue::AccumulatorStack::new(&black_win_100).evaluate(&black_win_100),
        s100
    );
}

#[test]
fn tt_static_eval_is_rule50_invariant() {
    // Verify that TT-cached static evaluations store rule-50-unscaled scores and apply
    // rule-50 dampening after probing: searching at hm=50 then hm=0 (and hm=0 then hm=50)
    // along a single forced PV move at depth 1 must match cold-TT searches bit-for-bit.
    let pos_hm0 = chess("4k3/8/4K3/8/3R4/8/8/8 w - - 0 40");
    let pos_hm50 = chess("4k3/8/4K3/8/3R4/8/8/8 w - - 50 65");
    let quiet_mv = "d4d3"
        .parse::<UciMove>()
        .unwrap()
        .to_move(&pos_hm0)
        .unwrap();

    let limits = SearchLimits {
        depth: Some(1),
        searchmoves: vec![quiet_mv],
        ..Default::default()
    };

    let mut cold0 = Searcher::with_hash_mb(1);
    let expected_hm0 = cold0.search_simple(&pos_hm0, &limits).score;

    let mut cold50 = Searcher::with_hash_mb(1);
    let expected_hm50 = cold50.search_simple(&pos_hm50, &limits).score;
    assert!(
        expected_hm50 < expected_hm0,
        "hm=50 score ({expected_hm50}) must be strictly dampened vs hm=0 ({expected_hm0})",
    );

    // Warm TT at hm=50, then probe same board at hm=0 (must NOT inherit hm=50 dampening).
    let mut shared = Searcher::with_hash_mb(1);
    assert_eq!(
        shared.search_simple(&pos_hm50, &limits).score,
        expected_hm50
    );
    assert_eq!(shared.search_simple(&pos_hm0, &limits).score, expected_hm0);

    // Warm TT at hm=0, then probe same board at hm=50 (must apply hm=50 dampening after probe).
    let mut shared_rev = Searcher::with_hash_mb(1);
    assert_eq!(
        shared_rev.search_simple(&pos_hm0, &limits).score,
        expected_hm0
    );
    assert_eq!(
        shared_rev.search_simple(&pos_hm50, &limits).score,
        expected_hm50
    );
}
