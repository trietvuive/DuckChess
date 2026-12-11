//! NNUE evaluation and accumulator integration tests.

use duck_chess::engine::eval::{EvalKind, Evaluator, MAX_EVAL, evaluate, nnue};
use shakmaty::{CastlingMode, Chess, Color, Move, Position, Role, Square, fen::Fen};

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
