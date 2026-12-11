//! Classical material evaluation and insufficient-material tests.

use duck_chess::engine::eval::{
    EvalKind, Evaluator, MAX_EVAL, is_insufficient_material, material, piece_value,
};
use shakmaty::{CastlingMode, Chess, Role, fen::Fen};

fn chess(fen: &str) -> Chess {
    let f: Fen = fen.parse().unwrap();
    f.into_position(CastlingMode::Standard).unwrap()
}

fn material_eval() -> Evaluator {
    Evaluator::with_backend(EvalKind::Material)
}

#[test]
fn startpos_equals_tempo_bonus() {
    let score = material_eval().evaluate(&Chess::default());
    assert_eq!(score, material::TEMPO_CP);
}

#[test]
fn material_advantage_tracks_side_to_move() {
    let ev = material_eval();
    let white_up_bishop_w = chess("rn1qkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    let white_up_bishop_b = chess("rn1qkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");

    let score_w = ev.evaluate(&white_up_bishop_w);
    let score_b = ev.evaluate(&white_up_bishop_b);

    assert!(
        score_w > 200,
        "White up a bishop should be > 200: {score_w}"
    );
    assert!(
        score_b < -200,
        "Black down a bishop should be < -200: {score_b}"
    );
    // Exact STM symmetry around TEMPO_CP: (score_w - TEMPO) == -(score_b - TEMPO).
    assert_eq!(
        score_w - material::TEMPO_CP,
        -(score_b - material::TEMPO_CP)
    );
}

#[test]
fn mirror_symmetry_is_exact() {
    let ev = material_eval();
    let white_moved = chess("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    let black_moved = chess("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    assert_eq!(ev.evaluate(&white_moved), ev.evaluate(&black_moved));
}

#[test]
fn mobility_rewards_developed_pieces() {
    let ev = material_eval();
    let knight_corner = chess("4k3/8/8/8/8/8/8/N3K3 w - - 0 1");
    let knight_center = chess("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1");
    // Use raw material::evaluate directly since K+N vs K is insufficient material.
    assert!(material::evaluate(&knight_center) > material::evaluate(&knight_corner));

    // With pawns on the board, Evaluator also reflects mobility.
    let active_bishop = chess("4k3/p7/8/8/3B4/8/P7/4K3 w - - 0 1");
    let passive_bishop = chess("4k3/p7/8/8/8/8/P7/B3K3 w - - 0 1");
    assert!(ev.evaluate(&active_bishop) > ev.evaluate(&passive_bishop));
}

#[test]
fn insufficient_material_detection_and_zero_score() {
    let ev = material_eval();

    let dead_draws = [
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",      // K vs K
        "4k3/8/8/8/8/8/8/4K1N1 w - - 0 1",    // K+N vs K
        "4k3/8/8/8/8/8/8/4K1B1 w - - 0 1",    // K+B vs K
        "4k1b1/8/8/8/8/8/8/3BK3 w - - 0 1",   // K+B vs K+B (same square color)
        "4k3/8/8/8/8/8/2B5/3BK3 w - - 0 1",   // K+2B (same square color) vs K
        "4k3/8/8/8/8/1B6/2B5/3BK3 w - - 0 1", // K+3B (same square color) vs K
    ];
    for fen in dead_draws {
        let pos = chess(fen);
        assert!(
            is_insufficient_material(&pos),
            "expected insufficient material for {fen}",
        );
        assert_eq!(ev.evaluate(&pos), 0, "expected 0 score for {fen}");
    }

    let sufficient = [
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",   // K+P vs K
        "4k3/8/8/8/8/8/8/4K2R w - - 0 1",    // K+R vs K
        "4k1b1/8/8/8/8/8/8/4K1B1 w - - 0 1", // K+B vs K+B (opposite square color)
        "4k3/8/8/8/8/8/3B4/3BK3 w - - 0 1",  // K+2B (opposite square color) vs K
    ];
    for fen in sufficient {
        let pos = chess(fen);
        assert!(
            !is_insufficient_material(&pos),
            "expected sufficient material for {fen}",
        );
    }
}

#[test]
fn piece_value_ordering_and_bounds() {
    assert_eq!(piece_value(Role::King), 0);
    assert!(piece_value(Role::Pawn) > 0);
    assert!(piece_value(Role::Pawn) < piece_value(Role::Knight));
    assert!(piece_value(Role::Knight) <= piece_value(Role::Bishop));
    assert!(piece_value(Role::Bishop) < piece_value(Role::Rook));
    assert!(piece_value(Role::Rook) < piece_value(Role::Queen));

    let score = material_eval().evaluate(&Chess::default());
    assert!(score.abs() <= MAX_EVAL);
}
