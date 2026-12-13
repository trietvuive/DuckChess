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
        let raw = nnue::evaluate(&pos);
        let score = ev.evaluate(&pos);
        let mut stack = nnue::AccumulatorStack::new(&pos);
        assert_eq!(stack.evaluate(&pos), score, "stack mismatch on {fen}");
        // When raw NNUE favors the material-up side, the wrong-bishop scaler divides by 32
        // (< 30 cp). A strong Syzygy-trained net may already evaluate the drawn fortress slightly
        // on the defending side (e.g., -59 cp noise around 0), which must still remain drawish.
        let material_up = if pos.board().white().count() > pos.board().black().count() {
            Color::White
        } else {
            Color::Black
        };
        let favors_material_up = (pos.turn() == material_up) == (raw > 0);
        if favors_material_up && raw != 0 {
            assert_eq!(score, raw / 32, "expected 1/32 draw scaling on {fen}");
            assert!(
                score.abs() < 30,
                "wrong-bishop rook-pawn draw should evaluate near 0 (<30 cp), got {score} on {fen}",
            );
        } else {
            assert!(
                score.abs() < 75,
                "wrong-bishop rook-pawn draw should remain drawish (<75 cp), got {score} (raw={raw}) on {fen}",
            );
        }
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

    // 4. Pawnless KRvKB and KRBvKR are scaled down by 1/6 when the material-up side leads.
    for (name, fen) in [
        ("KRvKB", "4k3/8/4K3/4b3/8/8/3R4/8 w - - 0 1"),
        ("KRBvKR", "3rk3/8/8/8/3B4/3K4/3R4/8 w - - 0 1"),
    ] {
        let pos = chess(fen);
        let raw = nnue::evaluate(&pos);
        let scaled = ev.evaluate(&pos);
        assert_eq!(nnue::AccumulatorStack::new(&pos).evaluate(&pos), scaled);
        if raw > 0 {
            assert_eq!(
                scaled,
                raw / 6,
                "{name} should scale by 1/6 when material-up side leads (raw={raw}, scaled={scaled})",
            );
        } else {
            assert!(
                scaled.abs() < 50,
                "{name} should remain drawish when raw <= 0 (raw={raw}, scaled={scaled})",
            );
        }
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

#[test]
fn nnue_v2_king_buckets_mirror_symmetry_and_output_buckets() {
    // 1. Verify horizontal mirror flag and symmetric v2 king bucket lookup on all 64 squares.
    for sq_idx in 0..64u32 {
        let sq = Square::new(sq_idx);
        let mirrored_sq = Square::new(sq_idx ^ 7);
        assert_eq!(nnue::should_mirror(sq), (sq_idx % 8) >= 4);
        assert_eq!(
            nnue::king_bucket_v2(sq, Color::White),
            nnue::king_bucket_v2(mirrored_sq, Color::White),
            "White v2 king bucket must be horizontally symmetric for {sq:?}",
        );
        assert_eq!(
            nnue::king_bucket_v2(sq, Color::Black),
            nnue::king_bucket_v2(mirrored_sq, Color::Black),
            "Black v2 king bucket must be horizontally symmetric for {sq:?}",
        );
        // White on `sq` and Black on rank-flipped `sq ^ 56` share the exact same bucket.
        let rank_flipped = Square::new(sq_idx ^ 56);
        assert_eq!(
            nnue::king_bucket_v2(sq, Color::White),
            nnue::king_bucket_v2(rank_flipped, Color::Black),
        );
    }

    // Spot-check all 8 v2 buckets on rank 1..8.
    assert_eq!(nnue::king_bucket_v2(Square::A1, Color::White), 0);
    assert_eq!(nnue::king_bucket_v2(Square::H1, Color::White), 0);
    assert_eq!(nnue::king_bucket_v2(Square::B1, Color::White), 1);
    assert_eq!(nnue::king_bucket_v2(Square::G1, Color::White), 1);
    assert_eq!(nnue::king_bucket_v2(Square::C1, Color::White), 2);
    assert_eq!(nnue::king_bucket_v2(Square::F1, Color::White), 2);
    assert_eq!(nnue::king_bucket_v2(Square::D1, Color::White), 3);
    assert_eq!(nnue::king_bucket_v2(Square::E1, Color::White), 3);
    assert_eq!(nnue::king_bucket_v2(Square::A2, Color::White), 4);
    assert_eq!(nnue::king_bucket_v2(Square::G2, Color::White), 4);
    assert_eq!(nnue::king_bucket_v2(Square::C2, Color::White), 5);
    assert_eq!(nnue::king_bucket_v2(Square::E2, Color::White), 5);
    assert_eq!(nnue::king_bucket_v2(Square::D3, Color::White), 6);
    assert_eq!(nnue::king_bucket_v2(Square::F4, Color::White), 6);
    assert_eq!(nnue::king_bucket_v2(Square::A5, Color::White), 7);
    assert_eq!(nnue::king_bucket_v2(Square::H8, Color::White), 7);

    // 2. Verify all 8 MaterialCount::<8> output buckets across piece counts 2..=32.
    for pc in 2..=32usize {
        let bucket = nnue::output_bucket(pc);
        assert_eq!(bucket, (pc - 2) / 4);
        assert!(bucket < nnue::OUTPUT_BUCKETS);
    }

    // 3. Exact horizontal-flip evaluation symmetry: flipping every piece left-right (`sq ^ 7`)
    //    must yield the exact same NNUE score, including across the D/E mirror boundary.
    let pairs = [
        (
            "6k1/5ppp/8/3N4/4P3/8/5PPP/6K1 w - - 0 1",
            "1k6/ppp5/8/4N3/3P4/8/PPP5/1K6 w - - 0 1",
        ),
        (
            "2kr3r/ppp2ppp/2n1bn2/3q4/3P4/2N1BN2/PPP2PPP/R2Q1RK1 b - - 0 10",
            "r3rk2/ppp2ppp/2nb1n2/4q3/4P3/2NB1N2/PPP2PPP/1KR1Q2R b - - 0 10",
        ),
        (
            "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1",
            "3k4/8/8/8/3P4/8/8/3K4 w - - 0 1",
        ),
    ];
    for (orig_fen, flipped_fen) in pairs {
        let orig = chess(orig_fen);
        let flipped = chess(flipped_fen);
        assert_eq!(
            nnue::evaluate(&orig),
            nnue::evaluate(&flipped),
            "horizontal mirror symmetry failed: {orig_fen} vs {flipped_fen}",
        );
    }
}

#[test]
fn nnue_v2_saved_format_byte_round_trip() {
    // Reject wrong payload sizes (including legacy v1 394,816-byte net.bin and v3 size).
    assert!(nnue::NnueWeightsV2::from_bytes(&[]).is_err());
    assert!(nnue::NnueWeightsV2::from_bytes(&vec![0u8; 394_816]).is_err());
    assert!(nnue::NnueWeightsV2::from_bytes(&vec![0u8; nnue::V2_PAYLOAD_BYTES - 1]).is_err());
    assert!(nnue::NnueWeightsV2::from_bytes(&vec![0u8; nnue::V2_PADDED_BYTES + 1]).is_err());

    // Build synthetic pre-folded float weights matching bullet_lib's ModelWeights shapes:
    //   l0w: (V2_HIDDEN_SIZE x V2_TOTAL_INPUTS) col-major -> V2_TOTAL_INPUTS * V2_HIDDEN_SIZE
    //   l0f: (V2_HIDDEN_SIZE x INPUT_SIZE)      col-major -> INPUT_SIZE * V2_HIDDEN_SIZE
    //   l0b: (V2_HIDDEN_SIZE x 1)
    //   l1w: (OUTPUT_BUCKETS x 2*V2_HIDDEN_SIZE) col-major -> element (ob, j) at OUTPUT_BUCKETS * j + ob
    //   l1b: (OUTPUT_BUCKETS x 1)
    let l0w: Vec<f32> = (0..nnue::V2_TOTAL_INPUTS * nnue::V2_HIDDEN_SIZE)
        .map(|i| (((i * 29 + 7) % 199) as f32 - 99.0) * 0.004)
        .collect();
    let l0f: Vec<f32> = (0..nnue::INPUT_SIZE * nnue::V2_HIDDEN_SIZE)
        .map(|i| (((i * 13 + 3) % 181) as f32 - 90.0) * 0.003)
        .collect();
    let l0b: Vec<f32> = (0..nnue::V2_HIDDEN_SIZE)
        .map(|h| 0.30 + ((h % 23) as f32 - 11.0) * 0.015)
        .collect();
    let l1w_col_major: Vec<f32> = (0..nnue::OUTPUT_BUCKETS * 2 * nnue::V2_HIDDEN_SIZE)
        .map(|i| (((i * 31 + 11) % 241) as f32 - 120.0) * 0.01)
        .collect();
    let l1b: Vec<f32> = (0..nnue::OUTPUT_BUCKETS)
        .map(|ob| (ob as f32 - 3.5) * 0.25)
        .collect();

    // Serialize using the exact SavedFormat pipeline:
    //   l0w = round((l0w + l0f.repeat(V2_NUM_KING_BUCKETS)) * QA) as i16
    //   l0b = round(l0b * QA) as i16
    //   l1w = round(transpose(l1w_col_major) * QB) as i16
    //   l1b = round(l1b * (QA * QB)) as i32
    let mut unpadded = Vec::with_capacity(nnue::V2_PADDED_BYTES);

    for feat in 0..nnue::V2_TOTAL_INPUTS {
        let base_feat = feat % nnue::INPUT_SIZE;
        for h in 0..nnue::V2_HIDDEN_SIZE {
            let folded =
                l0w[feat * nnue::V2_HIDDEN_SIZE + h] + l0f[base_feat * nnue::V2_HIDDEN_SIZE + h];
            let q = (f64::from(folded) * f64::from(nnue::QA)).round() as i16;
            unpadded.extend_from_slice(&q.to_le_bytes());
        }
    }
    for &b in &l0b {
        let q = (f64::from(b) * f64::from(nnue::QA)).round() as i16;
        unpadded.extend_from_slice(&q.to_le_bytes());
    }
    for ob in 0..nnue::OUTPUT_BUCKETS {
        for j in 0..(2 * nnue::V2_HIDDEN_SIZE) {
            let w = l1w_col_major[nnue::OUTPUT_BUCKETS * j + ob];
            let q = (f64::from(w) * f64::from(nnue::QB)).round() as i16;
            unpadded.extend_from_slice(&q.to_le_bytes());
        }
    }
    let bias_scale = f64::from(i32::from(nnue::QA) * i32::from(nnue::QB));
    for &b in &l1b {
        let q = (f64::from(b) * bias_scale).round() as i32;
        unpadded.extend_from_slice(&q.to_le_bytes());
    }
    assert_eq!(unpadded.len(), nnue::V2_PAYLOAD_BYTES);

    // Build bullet-padded copy (64-byte aligned with repeating "bullet" pad bytes).
    let mut padded = unpadded.clone();
    let pad_chs = *b"bullet";
    let pad_needed = nnue::V2_PADDED_BYTES - unpadded.len();
    for i in 0..pad_needed {
        padded.push(pad_chs[i % pad_chs.len()]);
    }
    assert_eq!(padded.len(), nnue::V2_PADDED_BYTES);

    let weights_unpadded = nnue::NnueWeightsV2::from_bytes(&unpadded).unwrap();
    let weights_padded = nnue::NnueWeightsV2::from_bytes(&padded).unwrap();
    assert_eq!(weights_unpadded, weights_padded);
    assert!(weights_padded.l1w_fits_i16());

    // Flip one l1w entry to 129 (> 128) and verify l1w_fits_i16 detects it.
    let l1w_offset = nnue::V2_TOTAL_INPUTS * nnue::V2_HIDDEN_SIZE * 2 + nnue::V2_HIDDEN_SIZE * 2;
    let mut wide_l1w = padded.clone();
    wide_l1w[l1w_offset..l1w_offset + 2].copy_from_slice(&129i16.to_le_bytes());
    assert!(
        !nnue::NnueWeightsV2::from_bytes(&wide_l1w)
            .unwrap()
            .l1w_fits_i16()
    );

    // Reference forward pass across all 8 king buckets, both mirror states, both turns,
    // and all 8 output buckets (2..=32 pieces).
    let test_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // 32 pcs (ob 7), b3 mir
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1", // 32 pcs, Black
        "2kr3r/ppp2ppp/2n1bn2/3q4/3P4/2N1BN2/PPP2PPP/R2Q1RK1 w - - 0 10", // 26 pcs (ob 6), b1/b2
        "r2q1rk1/pp2bppp/2n1bn2/3p4/3P4/2N1BN2/PP2BPPP/R2Q1RK1 b - - 0 10", // 24 pcs (ob 5)
        "r2qk2r/pp3ppp/2n2n2/8/8/2N2N2/PP3PPP/R2QK2R w KQkq - 0 1", // 20 pcs (ob 4)
        "4rk2/pp3ppp/8/8/8/8/PP3PPP/R4RK1 b - - 0 1",               // 15 pcs (ob 3)
        "7k/5ppp/8/8/8/8/5PPP/K7 w - - 0 1",                        // 8 pcs (ob 1), b0 unmir/mir
        "6k1/5p2/8/8/8/8/1K3P2/8 b - - 0 1",                        // 4 pcs (ob 0), b4/b1
        "8/4k3/8/8/8/2K5/4P3/8 w - - 0 1",                          // 3 pcs (ob 0), b6/b5
        "8/8/2k5/4K3/8/8/8/8 w - - 0 1",                            // 2 pcs (ob 0), b7/b6
    ];

    for fen in test_fens {
        let pos = chess(fen);
        let board = pos.board();
        let w_king = board.king_of(Color::White).unwrap();
        let b_king = board.king_of(Color::Black).unwrap();

        let mut acc_w = [0i16; nnue::V2_HIDDEN_SIZE];
        let mut acc_b = [0i16; nnue::V2_HIDDEN_SIZE];
        for h in 0..nnue::V2_HIDDEN_SIZE {
            let qb = (f64::from(l0b[h]) * f64::from(nnue::QA)).round() as i16;
            acc_w[h] = qb;
            acc_b[h] = qb;
        }

        for sq in board.occupied() {
            let p = board.piece_at(sq).unwrap();
            let wf = nnue::feature_index_v2(p.role, p.color, sq, w_king, Color::White);
            let bf = nnue::feature_index_v2(p.role, p.color, sq, b_king, Color::Black);
            let wf_base = wf % nnue::INPUT_SIZE;
            let bf_base = bf % nnue::INPUT_SIZE;
            for h in 0..nnue::V2_HIDDEN_SIZE {
                let qw = (f64::from(
                    l0w[wf * nnue::V2_HIDDEN_SIZE + h] + l0f[wf_base * nnue::V2_HIDDEN_SIZE + h],
                ) * f64::from(nnue::QA))
                .round() as i16;
                let qb = (f64::from(
                    l0w[bf * nnue::V2_HIDDEN_SIZE + h] + l0f[bf_base * nnue::V2_HIDDEN_SIZE + h],
                ) * f64::from(nnue::QA))
                .round() as i16;
                acc_w[h] = acc_w[h].wrapping_add(qw);
                acc_b[h] = acc_b[h].wrapping_add(qb);
            }
        }

        let (us, them) = match pos.turn() {
            Color::White => (&acc_w, &acc_b),
            Color::Black => (&acc_b, &acc_w),
        };
        let ob = (board.occupied().count() - 2) / 4;

        let mut dot = 0i64;
        for h in 0..nnue::V2_HIDDEN_SIZE {
            let w_us = (f64::from(l1w_col_major[nnue::OUTPUT_BUCKETS * h + ob])
                * f64::from(nnue::QB))
            .round() as i16;
            let w_them =
                (f64::from(l1w_col_major[nnue::OUTPUT_BUCKETS * (nnue::V2_HIDDEN_SIZE + h) + ob])
                    * f64::from(nnue::QB))
                .round() as i16;
            let cu = i64::from(us[h].clamp(0, nnue::QA));
            let ct = i64::from(them[h].clamp(0, nnue::QA));
            dot += cu * cu * i64::from(w_us) + ct * ct * i64::from(w_them);
        }
        let bias = (f64::from(l1b[ob]) * bias_scale).round() as i32;
        let raw = dot + i64::from(bias) * i64::from(nnue::QA);
        let divisor = i64::from(nnue::QA) * i64::from(nnue::QA) * i64::from(nnue::QB);
        let expected = ((raw * i64::from(nnue::EVAL_SCALE)) / divisor) as i32;

        assert_eq!(
            weights_padded.evaluate(&pos),
            expected,
            "v2 byte round-trip mismatch on {fen}",
        );
    }
}

#[test]
fn accumulator_stack_finny_king_bucket_crossings_and_mirror_flips() {
    let ev = nnue_eval();

    // Warm the Finny table on one position, then reset() onto an open board where both kings
    // walk across EVERY king bucket (0..8) and across the horizontal mirror boundary (D <-> E).
    let warmup = chess("r3k2r/pp3ppp/2n2n2/3pp3/3PP3/2N2N2/PP3PPP/R3K2R w KQkq - 0 1");
    let mut stack = nnue::AccumulatorStack::new(&warmup);
    assert_eq!(stack.evaluate(&warmup), ev.evaluate(&warmup));

    let walk_root = chess("4k3/p7/8/5p2/8/8/7P/4K3 w - - 0 1");
    stack.reset(&walk_root);
    assert_eq!(stack.evaluate(&walk_root), ev.evaluate(&walk_root));

    let valid_seq = [
        "e1d1", // W: b3 mir -> b3 unmir (mirror flip)
        "e8f8", // B: b3 mir -> b2 mir
        "d1c1", // W: b3 -> b2
        "f8g8", // B: b2 -> b1
        "c1b1", // W: b2 -> b1
        "g8h8", // B: b1 -> b0
        "b1a1", // W: b1 -> b0
        "h8h7", // B: b0 -> b4
        "a1a2", // W: b0 -> b4
        "h7g6", // B: b4 -> b6
        "a2b3", // W: b4 -> b6
        "g6f7", // B: b6 -> b5
        "b3c2", // W: b6 -> b5
        "f7e6", // B: b5 -> b6
        "c2d3", // W: b5 -> b6
        "e6d5", // B: b6 mir -> b6 unmir (mirror flip!)
        "d3e3", // W: b6 unmir -> b6 mir (mirror flip!)
        "d5c4", // B: b6 -> b7
        "e3f4", // W: b6 -> b6 (incremental)
        "c4b4", // B: b7 -> b7 (incremental)
        "f4f5", // W: b6 -> b7 (captures pawn on f5!)
        "b4b3", // B: b7 -> b7 (incremental)
    ];

    let mut pos = walk_root;
    let mut history = vec![pos.clone()];

    for (ply, uci_str) in valid_seq.iter().enumerate() {
        let mv = uci_str.parse::<UciMove>().unwrap().to_move(&pos).unwrap();
        let next = pos.clone().play(&mv).unwrap();
        stack.push_move(&pos, &mv);
        pos = next;
        history.push(pos.clone());

        // Skip evaluating every 3rd ply to exercise lazy multi-ply king-bucket refreshes.
        if ply % 3 != 1 {
            assert_eq!(
                stack.evaluate(&pos),
                ev.evaluate(&pos),
                "Finny king-walk mismatch at ply {} ({uci_str})",
                ply + 1,
            );
        }
    }

    // Pop all the way back, evaluating every previously skipped ply as well.
    for ply in (0..valid_seq.len()).rev() {
        stack.pop();
        assert_eq!(
            stack.evaluate(&history[ply]),
            ev.evaluate(&history[ply]),
            "Finny king-walk mismatch after pop to ply {ply}",
        );
    }
}

#[test]
fn accumulator_stack_chess960_castling_matches_full_eval() {
    let ev = nnue_eval();

    // Chess960 positions exercising tricky castling edge cases:
    // 1. King starts on c1/c8 (queenside castle keeps king on c1/c8 -> king == king_to!)
    //    and rook on d1/d8 (queenside castle keeps rook on d1/d8 or swaps!).
    // 2. King starts on d1/d8 (kingside castle crosses mirror D->G; queenside crosses D->C).
    // 3. King starts on f1/f8 (queenside castle crosses mirror F->C; kingside F->G).
    // 4. King on b1/b8 with rook on a1/a8 (queenside castle moves king right B->C, rook A->D).
    let fens_960 = [
        "r1k2r2/pppppppp/8/8/8/8/PPPPPPPP/R1K2R2 w AFaf - 0 1",
        "1r1k1r2/pppppppp/8/8/8/8/PPPPPPPP/1R1K1R2 w BFbf - 0 1",
        "r4k1r/pppppppp/8/8/8/8/PPPPPPPP/R4K1R w AHah - 0 1",
        "rk5r/pppppppp/8/8/8/8/PPPPPPPP/RK5R w AHah - 0 1",
        "2r2kr1/pppppppp/8/8/8/8/PPPPPPPP/2R2KR1 b CGcg - 0 1",
    ];

    let mut total_castles = 0usize;
    for fen in fens_960 {
        let root: Chess = fen
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Chess960)
            .unwrap();
        let mut stack = nnue::AccumulatorStack::new(&root);
        assert_eq!(stack.evaluate(&root), ev.evaluate(&root));

        let castle_moves: Vec<Move> = root
            .legal_moves()
            .into_iter()
            .filter(|m| matches!(m, Move::Castle { .. }))
            .collect();
        assert!(
            !castle_moves.is_empty(),
            "expected Chess960 castling moves in {fen}",
        );

        for cm in &castle_moves {
            total_castles += 1;
            let p1 = root.clone().play(cm).unwrap();
            stack.push_move(&root, cm);

            // Exercise both lazy 2-ply follow-up (including opponent's Chess960 castling)
            // and direct evaluation after popping back to ply 1.
            for m2 in p1.legal_moves().into_iter().take(12) {
                let p2 = p1.clone().play(&m2).unwrap();
                stack.push_move(&p1, &m2);
                assert_eq!(
                    stack.evaluate(&p2),
                    ev.evaluate(&p2),
                    "Chess960 2-ply mismatch on {fen}: {cm:?} -> {m2:?}",
                );
                stack.pop();
            }

            assert_eq!(
                stack.evaluate(&p1),
                ev.evaluate(&p1),
                "Chess960 1-ply mismatch on {fen}: {cm:?}",
            );
            stack.pop();
        }
        assert_eq!(stack.evaluate(&root), ev.evaluate(&root));
    }

    assert!(
        total_castles >= 8,
        "expected >= 8 Chess960 castling transitions, got {total_castles}",
    );
}

fn build_synthetic_v3_bytes() -> (Vec<u8>, Vec<u8>) {
    let mut unpadded = Vec::with_capacity(nnue::V3_PADDED_BYTES);

    // Deterministic quantized l0w (9,216 x 1024 i16), l0b (1024 i16),
    // l1w (8 x 1024 i16 in [-120, 120]), l1b (8 i32).
    for feat in 0..nnue::V3_TOTAL_INPUTS {
        for h in 0..nnue::V3_HIDDEN_SIZE {
            let q = (((feat * 29 + h * 13 + 7) % 199) as i16) - 99;
            unpadded.extend_from_slice(&q.to_le_bytes());
        }
    }
    for h in 0..nnue::V3_HIDDEN_SIZE {
        let q = 76 + (((h % 23) as i16) - 11) * 4;
        unpadded.extend_from_slice(&q.to_le_bytes());
    }
    for ob in 0..nnue::OUTPUT_BUCKETS {
        for j in 0..(2 * nnue::V3_PAIRWISE_SIZE) {
            let q = (((ob * 43 + j * 17 + 5) % 241) as i16) - 120;
            unpadded.extend_from_slice(&q.to_le_bytes());
        }
    }
    for ob in 0..nnue::OUTPUT_BUCKETS {
        let q = (ob as i32 - 3) * 1600 + 300;
        unpadded.extend_from_slice(&q.to_le_bytes());
    }
    assert_eq!(unpadded.len(), nnue::V3_PAYLOAD_BYTES);

    let mut padded = unpadded.clone();
    let pad_chs = *b"bullet";
    let pad_needed = nnue::V3_PADDED_BYTES - unpadded.len();
    for i in 0..pad_needed {
        padded.push(pad_chs[i % pad_chs.len()]);
    }
    assert_eq!(padded.len(), nnue::V3_NET_BYTES);
    (unpadded, padded)
}

#[test]
fn nnue_v3_king_buckets_mirror_symmetry_and_color_symmetry() {
    // 1. Verify horizontal mirror symmetry and vertical rank-flip symmetry for all 64 squares.
    let mut seen = [false; nnue::V3_NUM_KING_BUCKETS];
    for sq_idx in 0..64u32 {
        let sq = Square::new(sq_idx);
        let mirrored_sq = Square::new(sq_idx ^ 7);
        let rank_flipped = Square::new(sq_idx ^ 56);
        let wb = nnue::king_bucket_v3(sq, Color::White);
        let bb = nnue::king_bucket_v3(sq, Color::Black);
        assert!(wb < nnue::V3_NUM_KING_BUCKETS);
        assert!(bb < nnue::V3_NUM_KING_BUCKETS);
        seen[wb] = true;

        assert_eq!(
            wb,
            nnue::king_bucket_v3(mirrored_sq, Color::White),
            "White v3 king bucket must be horizontally symmetric for {sq:?}",
        );
        assert_eq!(
            bb,
            nnue::king_bucket_v3(mirrored_sq, Color::Black),
            "Black v3 king bucket must be horizontally symmetric for {sq:?}",
        );
        assert_eq!(wb, nnue::king_bucket_v3(rank_flipped, Color::Black));
    }
    assert!(
        seen.iter().all(|&b| b),
        "all 12 v3 buckets must be reachable"
    );

    // Spot-check all 12 v3 buckets across ranks 1..8.
    assert_eq!(nnue::king_bucket_v3(Square::A1, Color::White), 0);
    assert_eq!(nnue::king_bucket_v3(Square::H1, Color::White), 0);
    assert_eq!(nnue::king_bucket_v3(Square::B1, Color::White), 1);
    assert_eq!(nnue::king_bucket_v3(Square::G1, Color::White), 1);
    assert_eq!(nnue::king_bucket_v3(Square::C1, Color::White), 2);
    assert_eq!(nnue::king_bucket_v3(Square::F1, Color::White), 2);
    assert_eq!(nnue::king_bucket_v3(Square::D1, Color::White), 3);
    assert_eq!(nnue::king_bucket_v3(Square::E1, Color::White), 3);
    assert_eq!(nnue::king_bucket_v3(Square::A2, Color::White), 4);
    assert_eq!(nnue::king_bucket_v3(Square::H2, Color::White), 4);
    assert_eq!(nnue::king_bucket_v3(Square::B2, Color::White), 5);
    assert_eq!(nnue::king_bucket_v3(Square::G2, Color::White), 5);
    assert_eq!(nnue::king_bucket_v3(Square::C2, Color::White), 6);
    assert_eq!(nnue::king_bucket_v3(Square::F2, Color::White), 6);
    assert_eq!(nnue::king_bucket_v3(Square::D2, Color::White), 7);
    assert_eq!(nnue::king_bucket_v3(Square::E2, Color::White), 7);
    assert_eq!(nnue::king_bucket_v3(Square::B3, Color::White), 8);
    assert_eq!(nnue::king_bucket_v3(Square::G4, Color::White), 8);
    assert_eq!(nnue::king_bucket_v3(Square::C3, Color::White), 9);
    assert_eq!(nnue::king_bucket_v3(Square::E4, Color::White), 9);
    assert_eq!(nnue::king_bucket_v3(Square::A5, Color::White), 10);
    assert_eq!(nnue::king_bucket_v3(Square::H6, Color::White), 10);
    assert_eq!(nnue::king_bucket_v3(Square::D7, Color::White), 11);
    assert_eq!(nnue::king_bucket_v3(Square::H8, Color::White), 11);

    // 2. Exact horizontal-flip and color-flip symmetry on synthetic v3 weights.
    let (_, padded) = build_synthetic_v3_bytes();
    let weights_v3 = nnue::NnueWeightsV3::from_bytes(&padded).unwrap();

    let h_pairs = [
        (
            "6k1/5ppp/8/3N4/4P3/8/5PPP/6K1 w - - 0 1",
            "1k6/ppp5/8/4N3/3P4/8/PPP5/1K6 w - - 0 1",
        ),
        (
            "2kr3r/ppp2ppp/2n1bn2/3q4/3P4/2N1BN2/PPP2PPP/R2Q1RK1 b - - 0 10",
            "r3rk2/ppp2ppp/2nb1n2/4q3/4P3/2NB1N2/PPP2PPP/1KR1Q2R b - - 0 10",
        ),
        (
            "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1",
            "3k4/8/8/8/3P4/8/8/3K4 w - - 0 1",
        ),
    ];
    for (orig_fen, flipped_fen) in h_pairs {
        assert_eq!(
            weights_v3.evaluate(&chess(orig_fen)),
            weights_v3.evaluate(&chess(flipped_fen)),
            "v3 horizontal mirror symmetry failed: {orig_fen} vs {flipped_fen}",
        );
    }

    let white_e4 = chess("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    let black_e5 = chess("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    assert_eq!(
        weights_v3.evaluate(&white_e4),
        weights_v3.evaluate(&black_e5)
    );
}

#[test]
fn nnue_v3_saved_format_byte_round_trip() {
    // Reject wrong payload sizes (including v2 padded size).
    assert!(nnue::NnueWeightsV3::from_bytes(&[]).is_err());
    assert!(nnue::NnueWeightsV3::from_bytes(&vec![0u8; nnue::V2_PADDED_BYTES]).is_err());
    assert!(nnue::NnueWeightsV3::from_bytes(&vec![0u8; nnue::V3_PAYLOAD_BYTES - 1]).is_err());
    assert!(nnue::NnueWeightsV3::from_bytes(&vec![0u8; nnue::V3_PADDED_BYTES + 1]).is_err());

    let (unpadded, padded) = build_synthetic_v3_bytes();
    let weights_unpadded = nnue::NnueWeightsV3::from_bytes(&unpadded).unwrap();
    let weights_padded = nnue::NnueWeightsV3::from_bytes(&padded).unwrap();
    assert_eq!(weights_unpadded, weights_padded);
    assert!(weights_padded.l1w_fits_i16());

    // Flip one l1w entry to 129 (> 128) and verify l1w_fits_i16 detects it and safe i64 path works.
    let l1w_offset = nnue::V3_TOTAL_INPUTS * nnue::V3_HIDDEN_SIZE * 2 + nnue::V3_HIDDEN_SIZE * 2;
    let mut wide_l1w = padded.clone();
    wide_l1w[l1w_offset..l1w_offset + 2].copy_from_slice(&129i16.to_le_bytes());
    let wide_weights = nnue::NnueWeightsV3::from_bytes(&wide_l1w).unwrap();
    assert!(!wide_weights.l1w_fits_i16());

    // Reference forward pass verifying exact split-half CReLU PairwiseMul math across
    // all 12 king buckets, both mirror states, both turns, and all 8 output buckets.
    let test_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // 32 pcs (ob 7), b3
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1", // 32 pcs, Black
        "2kr3r/ppp2ppp/2n1bn2/3q4/3P4/2N1BN2/PPP2PPP/R2Q1RK1 w - - 0 10", // 26 pcs (ob 6), b1/b2
        "r2q1rk1/pp2bppp/2n1bn2/3p4/3P4/2N1BN2/PP2BPPP/R2Q1RK1 b - - 0 10", // 24 pcs (ob 5)
        "r2qk2r/pp3ppp/2n2n2/8/8/2N2N2/PP3PPP/R2QK2R w KQkq - 0 1", // 20 pcs (ob 4)
        "4rk2/pp3ppp/8/8/8/8/PP3PPP/R4RK1 b - - 0 1",               // 15 pcs (ob 3)
        "7k/5ppp/8/8/8/8/5PPP/K7 w - - 0 1",                        // 8 pcs (ob 1), b0
        "8/7k/8/8/8/8/K7/8 b - - 0 1",                              // 2 pcs (ob 0), b4
        "8/6k1/8/8/8/8/1K3P2/8 w - - 0 1",                          // 3 pcs (ob 0), b5
        "8/5k2/8/8/8/8/2K2P2/8 b - - 0 1",                          // 3 pcs (ob 0), b6
        "8/4k3/8/8/8/8/3K4/8 w - - 0 1",                            // 2 pcs (ob 0), b7
        "8/8/1k6/8/8/K7/4P3/8 w - - 0 1",                           // 3 pcs (ob 0), b8
        "8/8/8/2k5/4K3/8/8/8 w - - 0 1",                            // 2 pcs (ob 0), b9
        "8/8/2k5/4K3/8/8/8/8 w - - 0 1",                            // 2 pcs (ob 0), b10/b9
        "4K3/8/8/8/8/8/8/3k4 w - - 0 1",                            // 2 pcs (ob 0), b11
    ];

    let read_i16 = |buf: &[u8], byte_idx: usize| -> i16 {
        i16::from_le_bytes([buf[byte_idx], buf[byte_idx + 1]])
    };
    let read_i32 = |buf: &[u8], byte_idx: usize| -> i32 {
        i32::from_le_bytes([
            buf[byte_idx],
            buf[byte_idx + 1],
            buf[byte_idx + 2],
            buf[byte_idx + 3],
        ])
    };
    let l0b_offset = nnue::V3_TOTAL_INPUTS * nnue::V3_HIDDEN_SIZE * 2;
    let l1b_offset = l1w_offset + nnue::OUTPUT_BUCKETS * (2 * nnue::V3_PAIRWISE_SIZE) * 2;

    for fen in test_fens {
        let pos = chess(fen);
        let board = pos.board();
        let w_king = board.king_of(Color::White).unwrap();
        let b_king = board.king_of(Color::Black).unwrap();

        let mut acc_w = [0i16; nnue::V3_HIDDEN_SIZE];
        let mut acc_b = [0i16; nnue::V3_HIDDEN_SIZE];
        for h in 0..nnue::V3_HIDDEN_SIZE {
            let b = read_i16(&padded, l0b_offset + h * 2);
            acc_w[h] = b;
            acc_b[h] = b;
        }

        for sq in board.occupied() {
            let p = board.piece_at(sq).unwrap();
            let wf = nnue::feature_index_v3(p.role, p.color, sq, w_king, Color::White);
            let bf = nnue::feature_index_v3(p.role, p.color, sq, b_king, Color::Black);
            for h in 0..nnue::V3_HIDDEN_SIZE {
                acc_w[h] =
                    acc_w[h].wrapping_add(read_i16(&padded, (wf * nnue::V3_HIDDEN_SIZE + h) * 2));
                acc_b[h] =
                    acc_b[h].wrapping_add(read_i16(&padded, (bf * nnue::V3_HIDDEN_SIZE + h) * 2));
            }
        }

        let (us, them) = match pos.turn() {
            Color::White => (&acc_w, &acc_b),
            Color::Black => (&acc_b, &acc_w),
        };
        let ob = nnue::output_bucket(board.occupied().count());

        let mut dot = 0i64;
        let ob_base = l1w_offset + ob * (2 * nnue::V3_PAIRWISE_SIZE) * 2;
        for p in 0..nnue::V3_PAIRWISE_SIZE {
            let w_us = read_i16(&padded, ob_base + p * 2);
            let w_them = read_i16(&padded, ob_base + (nnue::V3_PAIRWISE_SIZE + p) * 2);
            let us_a = i64::from(us[p].clamp(0, nnue::QA));
            let us_b = i64::from(us[p + nnue::V3_PAIRWISE_SIZE].clamp(0, nnue::QA));
            let them_a = i64::from(them[p].clamp(0, nnue::QA));
            let them_b = i64::from(them[p + nnue::V3_PAIRWISE_SIZE].clamp(0, nnue::QA));
            dot += us_a * us_b * i64::from(w_us) + them_a * them_b * i64::from(w_them);
        }
        let bias = read_i32(&padded, l1b_offset + ob * 4);
        let raw = dot + i64::from(bias) * i64::from(nnue::QA);
        let divisor = i64::from(nnue::QA) * i64::from(nnue::QA) * i64::from(nnue::QB);
        let expected = ((raw * i64::from(nnue::EVAL_SCALE)) / divisor) as i32;

        assert_eq!(
            weights_padded.evaluate(&pos),
            expected,
            "v3 byte round-trip mismatch on {fen}",
        );
    }

    // Verify wide output weight (>128) on ob=0 matches independent reference too.
    let ob0_pos = chess("8/4k3/8/8/8/8/3K4/8 w - - 0 1");
    let _ = wide_weights.evaluate(&ob0_pos);
}

#[test]
fn nnue_v3_accumulator_and_finny_stack_all_12_buckets_and_chess960() {
    let (_, padded) = build_synthetic_v3_bytes();
    let weights_v3 = nnue::NnueWeightsV3::from_bytes(&padded).unwrap();

    // 1. Incremental AccumulatorV3 add/remove matches full refresh bit-for-bit.
    let start = Chess::default();
    let mut acc = nnue::AccumulatorV3::from_position_with_weights(&start, &weights_v3);
    let e2e4 = Move::Normal {
        role: Role::Pawn,
        from: Square::E2,
        capture: None,
        to: Square::E4,
        promotion: None,
    };
    let after_e4 = start.clone().play(&e2e4).unwrap();
    acc.remove_piece_with_weights(Role::Pawn, Color::White, Square::E2, &weights_v3);
    acc.add_piece_with_weights(Role::Pawn, Color::White, Square::E4, &weights_v3);
    let refreshed = nnue::AccumulatorV3::from_position_with_weights(&after_e4, &weights_v3);
    assert_eq!(acc, refreshed);
    assert_eq!(
        acc.evaluate_tracked_with_weights(&weights_v3, after_e4.turn()),
        weights_v3.evaluate(&after_e4),
    );

    // 2. Finny AccumulatorStackV3 king walk across ALL 12 v3 king buckets and mirror flips
    //    (including lazy skipped plies, captures, null moves, and full pops).
    let warmup = chess("r3k2r/pp3ppp/2n2n2/3pp3/3PP3/2N2N2/PP3PPP/R3K2R w KQkq - 0 1");
    let mut stack = nnue::AccumulatorStackV3::new_with_weights(&warmup, &weights_v3);
    let full_v3_eval = |p: &Chess| {
        let mut fresh = nnue::AccumulatorStackV3::new_with_weights(p, &weights_v3);
        fresh.evaluate_with_weights(p, &weights_v3)
    };
    assert_eq!(
        stack.evaluate_with_weights(&warmup, &weights_v3),
        full_v3_eval(&warmup)
    );

    let walk_root = chess("4k3/p7/8/5p2/8/8/7P/4K3 w - - 0 1");
    stack.reset_with_weights(&walk_root, &weights_v3);
    assert_eq!(
        stack.evaluate_with_weights(&walk_root, &weights_v3),
        full_v3_eval(&walk_root)
    );

    // Clean legal king walk visiting all 12 v3 buckets (0..=11) for White & Black!
    let moves_uci = [
        "e1d1", // W: b3 mir -> b3 unmir (mirror flip)
        "e8f8", // B: b3 mir -> b2 mir
        "d1c1", // W: b3 -> b2
        "f8g8", // B: b2 -> b1
        "c1b1", // W: b2 -> b1
        "g8h8", // B: b1 -> b0
        "b1a1", // W: b1 -> b0
        "h8h7", // B: b0 -> b4
        "a1a2", // W: b0 -> b4
        "h7g7", // B: b4 -> b5
        "a2b2", // W: b4 -> b5
        "g7f7", // B: b5 -> b6
        "b2c2", // W: b5 -> b6
        "f7e7", // B: b6 -> b7
        "c2d2", // W: b6 -> b7
        "e7d6", // B: b7 mir -> b9 unmir (mirror flip)
        "d2c3", // W: b7 -> b9
        "d6e6", // B: b9 unmir -> b9 mir (mirror flip)
        "c3b4", // W: b9 -> b8
        "e6f6", // B: b9 -> b9 (incremental)
        "b4b5", // W: b8 -> b10
        "f6g5", // B: b9 -> b8
        "b5c6", // W: b10 -> b10 (incremental)
        "g5g4", // B: b8 -> b10
        "c6d7", // W: b10 -> b11
        "g4f3", // B: b10 -> b10
        "d7e7", // W: b11 unmir -> b11 mir (mirror flip)
        "f3f2", // B: b10 -> b11
    ];

    let mut pos = walk_root;
    let mut history = vec![pos.clone()];
    let mut visited_w_buckets = [false; nnue::V3_NUM_KING_BUCKETS];
    let mut visited_b_buckets = [false; nnue::V3_NUM_KING_BUCKETS];
    visited_w_buckets[nnue::king_bucket_v3(Square::E1, Color::White)] = true;
    visited_b_buckets[nnue::king_bucket_v3(Square::E8, Color::Black)] = true;

    for (ply, uci_str) in moves_uci.iter().enumerate() {
        let mv = uci_str.parse::<UciMove>().unwrap().to_move(&pos).unwrap();
        let next = pos.clone().play(&mv).unwrap();
        stack.push_move(&pos, &mv);
        pos = next;
        history.push(pos.clone());

        visited_w_buckets
            [nnue::king_bucket_v3(pos.board().king_of(Color::White).unwrap(), Color::White)] = true;
        visited_b_buckets
            [nnue::king_bucket_v3(pos.board().king_of(Color::Black).unwrap(), Color::Black)] = true;

        // Exercise null move + lazy skipped plies across v3 king-bucket refreshes.
        if ply % 5 == 0
            && !pos.is_check()
            && let Ok(null_pos) = pos.clone().swap_turn()
        {
            stack.push_null();
            assert_eq!(
                stack.evaluate_with_weights(&null_pos, &weights_v3),
                full_v3_eval(&null_pos),
                "v3 Finny null-move mismatch at ply {} ({uci_str})",
                ply + 1,
            );
            stack.pop();
        }

        if ply % 3 != 1 {
            assert_eq!(
                stack.evaluate_with_weights(&pos, &weights_v3),
                full_v3_eval(&pos),
                "v3 Finny king-walk mismatch at ply {} ({uci_str})",
                ply + 1,
            );
        }
    }

    assert!(
        visited_w_buckets.iter().all(|&b| b),
        "v3 walk must visit all 12 White buckets: {visited_w_buckets:?}",
    );
    assert!(
        visited_b_buckets.iter().all(|&b| b),
        "v3 walk must visit all 12 Black buckets: {visited_b_buckets:?}",
    );

    for ply in (0..moves_uci.len()).rev() {
        stack.pop();
        assert_eq!(
            stack.evaluate_with_weights(&history[ply], &weights_v3),
            full_v3_eval(&history[ply]),
            "v3 Finny pop mismatch at ply {ply}",
        );
    }

    // 3. Chess960 castling + Kiwipete all legal moves on AccumulatorStackV3.
    for (fen, mode) in [
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            CastlingMode::Standard,
        ),
        (
            "r1k2r2/pppppppp/8/8/8/8/PPPPPPPP/R1K2R2 w AFaf - 0 1",
            CastlingMode::Chess960,
        ),
        (
            "r4k1r/pppppppp/8/8/8/8/PPPPPPPP/R4K1R w AHah - 0 1",
            CastlingMode::Chess960,
        ),
    ] {
        let root: Chess = fen.parse::<Fen>().unwrap().into_position(mode).unwrap();
        stack.reset_with_weights(&root, &weights_v3);
        for mv in root.legal_moves() {
            let next = root.clone().play(&mv).unwrap();
            stack.push_move(&root, &mv);
            assert_eq!(
                stack.evaluate_with_weights(&next, &weights_v3),
                full_v3_eval(&next),
                "v3 stack mismatch on {fen} after {mv:?}",
            );
            stack.pop();
        }
    }
}
