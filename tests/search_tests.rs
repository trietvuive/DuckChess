//! Search and transposition table correctness tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use duck_chess::engine::eval::EvalKind;
use duck_chess::engine::position_hash;
use duck_chess::engine::search::{
    DEFAULT_MOVE_OVERHEAD_MS, MATE_SCORE, MAX_MOVE_OVERHEAD_MS, MIN_HASH_MB, MIN_MOVE_OVERHEAD_MS,
    PonderControl, Score, SearchInfo, SearchLimits, Searcher, ThreadVoteCandidate, see_ge,
    select_best_thread,
};
use duck_chess::engine::tt::{PackedMove, TTFlag, TranspositionTable};
use shakmaty::{CastlingMode, Chess, Color, Position, fen::Fen, uci::UciMove};

fn from_fen(fen: &str) -> Chess {
    let f: Fen = fen.parse().unwrap();
    f.into_position(CastlingMode::Standard).unwrap()
}

fn uci_move(pos: &Chess, s: &str) -> shakmaty::Move {
    s.parse::<UciMove>().unwrap().to_move(pos).unwrap()
}

fn assert_legal(pos: &Chess, mv: &shakmaty::Move) {
    assert!(
        pos.legal_moves().iter().any(|m| m == mv),
        "search returned illegal move: {mv:?}"
    );
}

#[test]
fn search_finds_legal_move_from_startpos() {
    let pos = Chess::default();
    let mut s = Searcher::with_hash_mb(1);
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(3),
            ..Default::default()
        },
    );
    let mv = res.best_move.expect("expected a best move");
    assert_legal(&pos, &mv);
    assert_eq!(res.depth, 3);
    assert!(res.nodes > 0);
    assert!(!res.pv.is_empty());
    assert_eq!(res.pv[0], mv);
}

#[test]
fn search_finds_mate_in_1() {
    let pos = from_fen("6k1/5ppp/8/8/8/8/8/4Q2K w - - 0 1");
    let mut s = Searcher::with_hash_mb(1);
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(3),
            ..Default::default()
        },
    );
    let mv = res.best_move.expect("expected mating move");
    assert_eq!(mv, uci_move(&pos, "e1e8"));
    assert_eq!(Score::from_raw(res.score), Score::Mate(1));
}

#[test]
fn search_finds_mate_in_2() {
    // 1. Re8+ Rxe8 2. Rxe8#
    let pos = from_fen("3r2k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1");
    let mut s = Searcher::with_hash_mb(1);
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    let mv = res.best_move.expect("expected mate-in-2 move");
    assert_eq!(mv, uci_move(&pos, "e2e8"));
    assert_eq!(Score::from_raw(res.score), Score::Mate(2));
}

#[test]
fn search_captures_hanging_queen() {
    let pos = from_fen("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1");
    let mut s = Searcher::with_hash_mb(1);
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(3),
            ..Default::default()
        },
    );
    let mv = res.best_move.expect("expected queen capture");
    assert_eq!(mv, uci_move(&pos, "d2d5"));
}

#[test]
fn search_avoids_threefold_repetition_when_winning() {
    // White is up a full queen and can either repeat with Qa1-a2 or win easily.
    let base = from_fen("7k/8/8/8/8/8/Q7/6K1 w - - 0 1");
    let mut cur = base.clone();
    let mut history = vec![position_hash(&cur)];

    // Play a repetition cycle twice so repeating again is a 3-fold draw:
    // 1. Qa1 Kg8 2. Qa2 Kh8 3. Qa1 Kg8 4. Qa2 Kh8 -> cur == base (3rd time if Qa1-a2 repeated).
    for uci in ["a2a1", "h8g8", "a1a2", "g8h8", "a2a1", "h8g8"] {
        let mv = uci_move(&cur, uci);
        cur = cur.play(&mv).unwrap();
        history.push(position_hash(&cur));
    }
    // Now Black is on g8, White rook/queen on a1; playing a1a2 lets Black play g8h8 (3-fold!).
    // Wait: White to move from Qa1, Kg1 vs Kg8: a1a2 followed by g8h8 repeats `base` for the 3rd time.
    let mut s = Searcher::with_hash_mb(1);
    let stop = Arc::new(AtomicBool::new(false));
    let res = s.search(
        &cur,
        &history,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
        stop,
        |_| {},
    );
    let mv = res.best_move.expect("expected move");
    assert_legal(&cur, &mv);
    assert_ne!(
        mv,
        uci_move(&cur, "a1a2"),
        "winning side should not allow threefold repetition draw"
    );
}

#[test]
fn search_prefers_checkmate_over_50_move_draw_at_halfmove_99() {
    // Halfmove clock is 99: Qe1-e8# delivers checkmate on halfmove 100 (checkmate wins!).
    let pos = from_fen("6k1/5ppp/8/8/8/8/8/4Q2K w - - 99 60");
    let mut s = Searcher::with_hash_mb(1);
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(2),
            ..Default::default()
        },
    );
    assert_eq!(res.best_move, Some(uci_move(&pos, "e1e8")));
    assert_eq!(Score::from_raw(res.score), Score::Mate(1));
}

#[test]
fn search_handles_terminal_positions_without_panic() {
    let checkmate = from_fen("6k1/5ppp/8/8/8/8/8/4Q2K w - - 0 1")
        .play(&uci_move(
            &from_fen("6k1/5ppp/8/8/8/8/8/4Q2K w - - 0 1"),
            "e1e8",
        ))
        .unwrap();
    let stalemate = from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");

    let mut s = Searcher::with_hash_mb(1);
    s.set_multi_pv(3);
    s.set_randomness(50);

    let mate_res = s.search_simple(
        &checkmate,
        &SearchLimits {
            depth: Some(3),
            ..Default::default()
        },
    );
    assert!(mate_res.best_move.is_none());
    assert_eq!(mate_res.score, -MATE_SCORE);

    let stale_res = s.search_simple(
        &stalemate,
        &SearchLimits {
            depth: Some(3),
            ..Default::default()
        },
    );
    assert!(stale_res.best_move.is_none());
    assert_eq!(stale_res.score, 0);
}

#[test]
fn search_respects_searchmoves() {
    let pos = Chess::default();
    let forced = uci_move(&pos, "a2a3");
    let mut s = Searcher::with_hash_mb(1);
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(2),
            searchmoves: vec![forced.clone()],
            ..Default::default()
        },
    );
    assert_eq!(res.best_move, Some(forced));
}

#[test]
fn search_respects_node_cap_single_and_multithreaded() {
    let pos = Chess::default();
    for threads in [1, 2] {
        let mut s = Searcher::with_hash_mb(1);
        s.set_threads(threads);
        let res = s.search_simple(
            &pos,
            &SearchLimits {
                nodes: Some(1500),
                ..Default::default()
            },
        );
        let mv = res.best_move.expect("expected move");
        assert_legal(&pos, &mv);
        assert!(res.nodes > 0);
    }
}

#[test]
fn search_respects_pre_set_stop_without_resetting_flag() {
    let pos = Chess::default();
    let mut s = Searcher::with_hash_mb(1);
    let stop = Arc::new(AtomicBool::new(true));
    let res = s.search(
        &pos,
        &[],
        &SearchLimits {
            depth: Some(10),
            ..Default::default()
        },
        Arc::clone(&stop),
        |_| {},
    );
    assert!(stop.load(Ordering::Relaxed), "Searcher must not reset stop");
    let mv = res.best_move.expect("fallback legal move");
    assert_legal(&pos, &mv);
    assert_eq!(res.depth, 0);
}

#[test]
fn search_emits_valid_multipv_info_lines() {
    let pos = Chess::default();
    let mut s = Searcher::with_hash_mb(1);
    s.set_multi_pv(3);

    let mut infos: Vec<SearchInfo> = Vec::new();
    let stop = Arc::new(AtomicBool::new(false));
    let res = s.search(
        &pos,
        &[],
        &SearchLimits {
            depth: Some(2),
            ..Default::default()
        },
        stop,
        |info| infos.push(info.clone()),
    );
    assert_legal(&pos, &res.best_move.expect("best move"));

    let depth2_infos: Vec<&SearchInfo> = infos.iter().filter(|i| i.depth == 2).collect();
    assert_eq!(depth2_infos.len(), 3);
    assert_eq!(depth2_infos[0].multipv, 1);
    assert_eq!(depth2_infos[1].multipv, 2);
    assert_eq!(depth2_infos[2].multipv, 3);
    assert!(depth2_infos[0].to_uci_string().contains("multipv 1"));
    assert!(depth2_infos[1].to_uci_string().contains("multipv 2"));
    assert!(depth2_infos[2].to_uci_string().contains("multipv 3"));

    for info in depth2_infos {
        let mut cur = pos.clone();
        for mv in &info.pv {
            assert_legal(&cur, mv);
            cur = cur.play(mv).unwrap();
        }
    }
}

#[test]
fn search_multithreaded_and_randomness_work() {
    let pos = Chess::default();
    let mut s = Searcher::with_hash_mb(1);
    s.set_threads(4);
    s.set_randomness(30);
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(3),
            ..Default::default()
        },
    );
    let mv = res.best_move.expect("move");
    assert_legal(&pos, &mv);

    s.clear();
    s.set_hash_mb(2);
    assert_eq!(s.hash_mb(), 2);
    let res2 = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(2),
            ..Default::default()
        },
    );
    assert_legal(&pos, &res2.best_move.expect("move"));
}

#[test]
fn tt_handles_zero_size_zero_key_and_best_move_preservation() {
    let tt = TranspositionTable::new(0);
    assert_eq!(tt.size_mb(), MIN_HASH_MB);
    assert!(!tt.is_empty());

    // Empty slot does not match key 0.
    assert!(tt.probe(0).is_none());

    let pos = Chess::default();
    let mv = uci_move(&pos, "e2e4");
    let packed = PackedMove::from_move(&mv);
    assert!(packed.matches(&mv));

    // Store and probe key 0 with cached static eval.
    tt.store(0, packed, 4, 42, Some(135), TTFlag::Exact);
    tt.prefetch(0);
    let entry = tt.probe(0).expect("key 0 entry");
    assert_eq!(entry.best_move, packed);
    assert_eq!(entry.depth, 4);
    assert_eq!(entry.score, 42);
    assert_eq!(entry.static_eval, Some(135));
    assert_eq!(entry.flag, TTFlag::Exact);

    // Storing a fail-low with PackedMove::NONE and static_eval: None preserves both for same key.
    tt.store(0, PackedMove::NONE, 5, 10, None, TTFlag::UpperBound);
    let updated = tt.probe(0).expect("updated entry");
    assert_eq!(updated.best_move, packed);
    assert_eq!(updated.depth, 5);
    assert_eq!(updated.static_eval, Some(135));
    assert_eq!(updated.flag, TTFlag::UpperBound);

    // Storing negative static eval and None sentinel clamping work accurately.
    tt.store(1, packed, 3, -25, Some(-450), TTFlag::LowerBound);
    assert_eq!(tt.probe(1).unwrap().static_eval, Some(-450));
    tt.store(2, packed, 3, 0, None, TTFlag::Exact);
    assert_eq!(tt.probe(2).unwrap().static_eval, None);
    tt.store(3, packed, 3, 0, Some(i16::MIN), TTFlag::Exact);
    assert_eq!(tt.probe(3).unwrap().static_eval, Some(i16::MIN + 1));

    // Advancing search generation drops stale entries from hashfull.
    tt.new_search();
    assert_eq!(tt.hashfull(), 0);

    tt.clear();
    assert!(tt.probe(0).is_none());
}

#[test]
fn packed_move_roundtrip_all_move_types() {
    // Normal, capture, castling (K & Q), en passant, promotions (quiet & capture).
    let cases = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "e2e4",
        ),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8n"),
    ];

    for (fen, uci) in cases {
        let pos = from_fen(fen);
        let mv = uci_move(&pos, uci);
        let packed = PackedMove::from_move(&mv);
        assert_eq!(
            packed.to_move(&pos),
            Some(mv),
            "PackedMove::to_move roundtrip failed for {uci} in {fen}"
        );
    }

    // Illegal / hash-collision packed moves are rejected safely.
    let start = Chess::default();
    assert_eq!(PackedMove::NONE.to_move(&start), None);
    let foreign_pos = from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    let promo = PackedMove::from_move(&uci_move(&foreign_pos, "a7b8q"));
    assert_eq!(promo.to_move(&start), None);
}

#[test]
fn see_winning_equal_losing_and_defended_chains() {
    // Undefended queen capture: PxQ = +900.
    let hanging_q = from_fen("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1");
    let pxq = uci_move(&hanging_q, "e4d5");
    assert!(see_ge(&hanging_q, &pxq, 900));
    assert!(!see_ge(&hanging_q, &pxq, 901));

    // Equal pawn trade: PxP defended by pawn = 0.
    let eq_p = from_fen("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1");
    let pxp = uci_move(&eq_p, "e4d5");
    assert!(see_ge(&eq_p, &pxp, 0));
    assert!(!see_ge(&eq_p, &pxp, 1));

    // Losing capture: QxP defended by pawn = +100 - 900 = -800.
    let qxp_pos = from_fen("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1");
    let qxp = uci_move(&qxp_pos, "d2d5");
    assert!(!see_ge(&qxp_pos, &qxp, 0));
    assert!(see_ge(&qxp_pos, &qxp, -800));
    assert!(!see_ge(&qxp_pos, &qxp, -799));

    // Defended chain: QxR (+500), RxQ (-400), PxR (+100) => exact SEE = +100.
    let chain = from_fen("3rk3/8/8/3r4/4P3/8/3Q4/4K3 w - - 0 1");
    let qxr = uci_move(&chain, "d2d5");
    assert!(see_ge(&chain, &qxr, 100));
    assert!(!see_ge(&chain, &qxr, 101));

    // Same chain with an extra black queen defending d5: QxR, RxQ, PxR, QxP => exact SEE = 0.
    let chain_q = from_fen("3rk3/8/8/3r2q1/4P3/8/3Q4/4K3 w - - 0 1");
    let qxr2 = uci_move(&chain_q, "d2d5");
    assert!(see_ge(&chain_q, &qxr2, 0));
    assert!(!see_ge(&chain_q, &qxr2, 1));
}

#[test]
fn see_xray_batteries_king_legality_ep_and_promotions() {
    // Orthogonal x-ray battery: White R on d2 + Q on d1 vs Black R on d5 defended by R on d8.
    // RxR (+500), RxR (0), QxR (+500) => SEE = +500.
    let ortho_xray = from_fen("3rk3/8/8/3r4/8/8/3R4/3QK3 w - - 0 1");
    let rxr = uci_move(&ortho_xray, "d2d5");
    assert!(see_ge(&ortho_xray, &rxr, 500));
    assert!(!see_ge(&ortho_xray, &rxr, 501));

    // Diagonal x-ray battery: White B on c4 + Q on b3 vs Black P on f7 defended by N on d8.
    // Bxf7 (+100), Nxf7 (-230), Qxf7 (+90) => SEE = +90 (without x-ray Q it would be -230).
    let diag_xray = from_fen("3n3k/5p2/8/8/2B5/1Q6/8/4K3 w - - 0 1");
    let bxp = uci_move(&diag_xray, "c4f7");
    assert!(see_ge(&diag_xray, &bxp, 90));
    assert!(!see_ge(&diag_xray, &bxp, 91));

    // Same diagonal battery with Black King on g8 defending f7:
    // Bxf7 (+100), Nxf7 (-230), (Qxf7 would lose Q to Kxf7) => SEE = -230.
    let diag_xray_king = from_fen("3n2k1/5p2/8/8/2B5/1Q6/8/4K3 w - - 0 1");
    let bxp_king = uci_move(&diag_xray_king, "c4f7");
    assert!(!see_ge(&diag_xray_king, &bxp_king, 0));
    assert!(see_ge(&diag_xray_king, &bxp_king, -230));
    assert!(!see_ge(&diag_xray_king, &bxp_king, -229));

    // King legality: White QxP defended ONLY by Black King, while White R defends Q.
    // Black King cannot legally recapture => SEE = +100.
    let king_blocked = from_fen("4k3/4p3/8/8/4Q3/8/4R3/4K3 w - - 0 1");
    let qxp_safe = uci_move(&king_blocked, "e4e7");
    assert!(see_ge(&king_blocked, &qxp_safe, 100));
    assert!(!see_ge(&king_blocked, &qxp_safe, 101));

    // Without White Rook defending Q, Black King CAN recapture => SEE = -800.
    let king_takes = from_fen("4k3/4p3/8/8/4Q3/8/8/4K3 w - - 0 1");
    let qxp_unsafe = uci_move(&king_takes, "e4e7");
    assert!(!see_ge(&king_takes, &qxp_unsafe, 0));
    assert!(see_ge(&king_takes, &qxp_unsafe, -800));

    // En passant capture uncovering a diagonal x-ray defender on d6? Even simpler:
    // White pawn e5 takes d5 en passant onto d6, defended by Black pawn c7 => SEE = 0.
    let ep_def = from_fen("4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1");
    let ep_mv = uci_move(&ep_def, "e5d6");
    assert!(see_ge(&ep_def, &ep_mv, 0));
    assert!(!see_ge(&ep_def, &ep_mv, 1));

    // Undefended en passant capture => SEE = +100.
    let ep_free = from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    let ep_free_mv = uci_move(&ep_free, "e5d6");
    assert!(see_ge(&ep_free, &ep_free_mv, 100));
    assert!(!see_ge(&ep_free, &ep_free_mv, 101));

    // En passant uncovering an orthogonal x-ray Rook on d1 behind the captured d5 pawn:
    // e5xd6 (+100), c7xd6 (0), Rd1xd6 (+100) => SEE = +100.
    let ep_xray = from_fen("4k3/2p5/8/3pP3/8/8/8/3RK3 w - d6 0 1");
    let ep_xray_mv = uci_move(&ep_xray, "e5d6");
    assert!(see_ge(&ep_xray, &ep_xray_mv, 100));
    assert!(!see_ge(&ep_xray, &ep_xray_mv, 101));

    // Quiet promotion undefended: +800 (Q - P).
    let promo_free = from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    let a8q = uci_move(&promo_free, "a7a8q");
    assert!(see_ge(&promo_free, &a8q, 800));
    assert!(!see_ge(&promo_free, &a8q, 801));

    // Quiet promotion defended by Rook: +800 - 900 = -100.
    let promo_def = from_fen("3rk3/P7/8/8/8/8/8/4K3 w - - 0 1");
    let a8q_def = uci_move(&promo_def, "a7a8q");
    assert!(!see_ge(&promo_def, &a8q_def, 0));
    assert!(see_ge(&promo_def, &a8q_def, -100));
    assert!(!see_ge(&promo_def, &a8q_def, -99));

    // Capture-promotion (a7xb8=Q taking Knight, undefended): +320 + 800 = +1120.
    let cap_promo = from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    let axb8q = uci_move(&cap_promo, "a7b8q");
    assert!(see_ge(&cap_promo, &axb8q, 1120));
    assert!(!see_ge(&cap_promo, &axb8q, 1121));
}

#[test]
fn search_finds_mate_in_3_both_backends() {
    // 1. Rxc8+ Rxc8 2. Re8+ Rxe8 3. Qxe8#
    let pos = from_fen("r1r3k1/5ppp/8/8/Q7/8/5PPP/2R1R1K1 w - - 0 1");
    for backend in EvalKind::ALL {
        let mut s = Searcher::with_hash_mb(1);
        s.set_eval_kind(backend);
        let res = s.search_simple(
            &pos,
            &SearchLimits {
                depth: Some(6),
                ..Default::default()
            },
        );
        assert_eq!(
            res.best_move,
            Some(uci_move(&pos, "c1c8")),
            "failed to find mate-in-3 with {backend}"
        );
        assert_eq!(
            Score::from_raw(res.score),
            Score::Mate(3),
            "wrong mate score with {backend}"
        );
    }
}

#[test]
fn search_stops_immediately_on_single_legal_move_and_respects_soft_time() {
    // Black King on h8 has only one legal move: Kg8.
    let forced_pos = from_fen("7k/4Q3/6K1/8/8/8/8/8 b - - 0 1");
    assert_eq!(forced_pos.legal_moves().len(), 1);

    let mut s = Searcher::with_hash_mb(1);
    let start = std::time::Instant::now();
    let res = s.search_simple(
        &forced_pos,
        &SearchLimits {
            btime: Some(Duration::from_secs(30)),
            ..Default::default()
        },
    );
    let elapsed = start.elapsed();
    assert_eq!(res.best_move, Some(uci_move(&forced_pos, "h8g8")));
    assert_eq!(res.depth, 1);
    assert!(
        elapsed < Duration::from_millis(500),
        "single legal move took unexpectedly long: {elapsed:?}"
    );

    // Clock-based time control stops cleanly within budget.
    let startpos = Chess::default();
    let t0 = std::time::Instant::now();
    let timed = s.search_simple(
        &startpos,
        &SearchLimits {
            wtime: Some(Duration::from_millis(1500)),
            ..Default::default()
        },
    );
    let dt = t0.elapsed();
    assert_legal(&startpos, &timed.best_move.expect("timed move"));
    assert!(timed.depth >= 1);
    assert!(
        dt < Duration::from_millis(1200),
        "soft/hard time limit exceeded unexpectedly: {dt:?}"
    );
}

#[test]
fn search_randomness_stays_fast_and_returns_legal_move() {
    let pos = Chess::default();
    let mut s0 = Searcher::with_hash_mb(1);
    let base = s0.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );

    let mut sr = Searcher::with_hash_mb(1);
    sr.set_randomness(25);
    let rand_res = sr.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    let mv = rand_res.best_move.expect("randomness move");
    assert_legal(&pos, &mv);
    assert_eq!(rand_res.depth, 4);
    assert!(
        rand_res.nodes < base.nodes.saturating_mul(6).max(5000),
        "randomness search explored excessive nodes: {} vs base {}",
        rand_res.nodes,
        base.nodes
    );
}

#[test]
fn score_formatting_and_time_calculation_edge_cases() {
    assert_eq!(Score::from_raw(125).to_string(), "cp 125");
    assert_eq!(Score::from_raw(-50).to_string(), "cp -50");
    assert_eq!(Score::from_raw(MATE_SCORE - 1).to_string(), "mate 1");
    assert_eq!(Score::from_raw(MATE_SCORE - 3).to_string(), "mate 2");
    assert_eq!(Score::from_raw(-MATE_SCORE + 2).to_string(), "mate -1");
    assert_eq!(Score::from_raw(-MATE_SCORE + 4).to_string(), "mate -2");
    assert_eq!(Score::from_raw(-MATE_SCORE).to_string(), "mate 0");

    // Infinite and depth-only searches must not invent a time limit.
    let inf_limits = SearchLimits {
        infinite: true,
        wtime: Some(Duration::from_secs(10)),
        ..Default::default()
    };
    assert!(Searcher::calculate_time(&inf_limits, Color::White).is_none());

    let depth_limits = SearchLimits {
        depth: Some(8),
        ..Default::default()
    };
    assert!(Searcher::calculate_time(&depth_limits, Color::White).is_none());

    // movestogo = 0 must not panic.
    let zero_mtg = SearchLimits {
        wtime: Some(Duration::from_secs(60)),
        movestogo: Some(0),
        ..Default::default()
    };
    let alloc = Searcher::calculate_time(&zero_mtg, Color::White).expect("time alloc");
    assert!(alloc >= Duration::from_millis(1));
    assert!(alloc <= Duration::from_secs(30));

    // movetime is returned directly.
    let mt = SearchLimits {
        movetime: Some(Duration::from_millis(250)),
        ..Default::default()
    };
    assert_eq!(
        Searcher::calculate_time(&mt, Color::Black),
        Some(Duration::from_millis(250))
    );
}

#[test]
fn time_budget_80_move_schedules_never_flag() {
    let overhead_ms = DEFAULT_MOVE_OVERHEAD_MS;

    // Helper: simulate an 80-move game under both realistic (optimal) and worst-case (hard) spend.
    let simulate_sudden_death = |initial_ms: u64, min_end_optimal_ms: u64| {
        for use_hard in [false, true] {
            let mut clock_ms = initial_ms;
            for mv_idx in 0..80 {
                let limits = SearchLimits {
                    wtime: Some(Duration::from_millis(clock_ms)),
                    winc: Some(Duration::ZERO),
                    ..Default::default()
                };
                let budget = Searcher::calculate_time_budget_with_overhead(
                    &limits,
                    Color::White,
                    overhead_ms,
                    0,
                )
                .expect("budget");
                let usable = Duration::from_millis(clock_ms.saturating_sub(overhead_ms));
                assert!(
                    budget.hard <= usable,
                    "move {}: hard {:?} > usable {:?} (clock {}ms)",
                    mv_idx + 1,
                    budget.hard,
                    usable,
                    clock_ms
                );
                assert!(budget.soft <= budget.hard);
                if !budget.emergency {
                    assert!(
                        budget.hard <= Duration::from_millis(usable.as_millis() as u64 / 4),
                        "move {}: sudden-death hard {:?} exceeded 25% of usable {:?}",
                        mv_idx + 1,
                        budget.hard,
                        usable
                    );
                }

                let spend_ms = if use_hard {
                    budget.hard.as_millis() as u64
                } else {
                    budget.optimal.as_millis() as u64
                };
                assert!(
                    spend_ms < clock_ms,
                    "move {}: spend {spend_ms}ms flagged clock {clock_ms}ms",
                    mv_idx + 1
                );
                clock_ms -= spend_ms;
            }
            assert!(clock_ms > 0, "flagged after 80 moves (use_hard={use_hard})");
            if !use_hard {
                assert!(
                    clock_ms >= min_end_optimal_ms,
                    "remaining clock too low after 80 moves: {clock_ms}ms < {min_end_optimal_ms}ms"
                );
            }
        }
    };

    // 5+0 (300s sudden death) and 1+0 (60s bullet sudden death).
    simulate_sudden_death(300_000, 12_000);
    simulate_sudden_death(60_000, 3_000);

    // 3+2 (180s + 2s increment) for 80 moves under both optimal and hard-limit spend.
    for use_hard in [false, true] {
        let mut clock_ms = 180_000u64;
        let inc_ms = 2_000u64;
        for mv_idx in 0..80 {
            let limits = SearchLimits {
                wtime: Some(Duration::from_millis(clock_ms)),
                winc: Some(Duration::from_millis(inc_ms)),
                ..Default::default()
            };
            let budget = Searcher::calculate_time_budget_with_overhead(
                &limits,
                Color::White,
                overhead_ms,
                0,
            )
            .expect("budget");
            let usable = Duration::from_millis(clock_ms.saturating_sub(overhead_ms));
            assert!(
                budget.hard <= usable,
                "3+2 move {}: hard {:?} > usable {:?}",
                mv_idx + 1,
                budget.hard,
                usable
            );
            assert!(budget.soft <= budget.hard);

            let spend_ms = if use_hard {
                budget.hard.as_millis() as u64
            } else {
                budget.optimal.as_millis() as u64
            };
            // Increment is awarded only AFTER the move completes.
            assert!(
                spend_ms < clock_ms,
                "3+2 move {}: spend {spend_ms}ms flagged clock {clock_ms}ms",
                mv_idx + 1
            );
            clock_ms = clock_ms - spend_ms + inc_ms;
        }
        assert!(clock_ms > 2_000, "3+2 clock degraded too far: {clock_ms}ms");
    }

    // 40/5m tournament control (two repeating 40-move periods of 300s each = 80 moves).
    for use_hard in [false, true] {
        let mut clock_ms = 300_000u64;
        for mv_idx in 0..80u32 {
            let mtg = 40 - (mv_idx % 40);
            let limits = SearchLimits {
                btime: Some(Duration::from_millis(clock_ms)),
                movestogo: Some(mtg),
                ..Default::default()
            };
            let budget = Searcher::calculate_time_budget_with_overhead(
                &limits,
                Color::Black,
                overhead_ms,
                0,
            )
            .expect("budget");
            let usable = Duration::from_millis(clock_ms.saturating_sub(overhead_ms));
            assert!(
                budget.hard <= usable,
                "40/5m move {}: hard {:?} > usable {:?}",
                mv_idx + 1,
                budget.hard,
                usable
            );
            let spend_ms = if use_hard {
                budget.hard.as_millis() as u64
            } else {
                budget.optimal.as_millis() as u64
            };
            assert!(
                spend_ms < clock_ms,
                "40/5m move {} (mtg={mtg}): spend {spend_ms}ms flagged clock {clock_ms}ms",
                mv_idx + 1
            );
            clock_ms -= spend_ms;
            if mtg == 1 {
                clock_ms += 300_000;
            }
        }
        assert!(clock_ms > 0);
    }
}

#[test]
fn time_budget_emergency_low_clock_and_overhead_clamping() {
    let mut s = Searcher::with_hash_mb(1);
    assert_eq!(s.move_overhead_ms(), DEFAULT_MOVE_OVERHEAD_MS);
    s.set_move_overhead_ms(99_999);
    assert_eq!(s.move_overhead_ms(), MAX_MOVE_OVERHEAD_MS);
    s.set_move_overhead_ms(0);
    assert_eq!(s.move_overhead_ms(), MIN_MOVE_OVERHEAD_MS);
    s.set_move_overhead_ms(DEFAULT_MOVE_OVERHEAD_MS);

    // Emergency cases: wtime <= overhead + 20ms (including wtime = 20ms, 1ms, 0ms).
    for wtime_ms in [
        0u64,
        1,
        20,
        DEFAULT_MOVE_OVERHEAD_MS,
        DEFAULT_MOVE_OVERHEAD_MS + 15,
        DEFAULT_MOVE_OVERHEAD_MS + 20,
    ] {
        let limits = SearchLimits {
            wtime: Some(Duration::from_millis(wtime_ms)),
            ..Default::default()
        };
        let budget = s
            .calculate_time_budget(&limits, Color::White)
            .expect("budget");
        let usable = Duration::from_millis(wtime_ms.saturating_sub(DEFAULT_MOVE_OVERHEAD_MS));
        assert!(
            budget.emergency,
            "expected emergency mode for wtime={wtime_ms}ms (usable={usable:?})"
        );
        assert_eq!(budget.soft, Duration::ZERO);
        assert!(
            budget.hard <= usable,
            "emergency hard {:?} > usable {:?} for wtime={wtime_ms}ms",
            budget.hard,
            usable
        );
    }

    // Real wall-clock emergency search (single and multithreaded) completes depth 1 immediately.
    let pos = Chess::default();
    for threads in [1, 2] {
        let mut searcher = Searcher::with_hash_mb(1);
        searcher.set_threads(threads);
        let t0 = std::time::Instant::now();
        let res = searcher.search_simple(
            &pos,
            &SearchLimits {
                wtime: Some(Duration::from_millis(20)),
                ..Default::default()
            },
        );
        let elapsed = t0.elapsed();
        assert_legal(&pos, &res.best_move.expect("emergency move"));
        assert_eq!(
            res.depth, 1,
            "emergency search must complete depth 1 and stop immediately (threads={threads})"
        );
        assert!(
            elapsed < Duration::from_millis(250),
            "emergency wtime=20ms took too long: {elapsed:?} (threads={threads})"
        );
    }
}

#[test]
fn search_respects_wtime_and_movetime_wall_clock() {
    let pos = Chess::default();

    // movetime wall-clock check (1 and 2 threads).
    for threads in [1, 2] {
        let mut s = Searcher::with_hash_mb(1);
        s.set_threads(threads);
        let t0 = std::time::Instant::now();
        let res = s.search_simple(
            &pos,
            &SearchLimits {
                movetime: Some(Duration::from_millis(80)),
                ..Default::default()
            },
        );
        let elapsed = t0.elapsed();
        assert_legal(&pos, &res.best_move.expect("movetime move"));
        assert!(res.depth >= 1);
        assert!(
            elapsed < Duration::from_millis(350),
            "movetime=80ms overshot excessively: {elapsed:?} (threads={threads})"
        );
    }

    // Tight wtime wall-clock check with Lazy SMP (2 threads): must finish well below usable clock.
    let mut s = Searcher::with_hash_mb(1);
    s.set_threads(2);
    s.set_move_overhead_ms(100);
    let t0 = std::time::Instant::now();
    let res = s.search_simple(
        &pos,
        &SearchLimits {
            wtime: Some(Duration::from_millis(1_000)),
            ..Default::default()
        },
    );
    let elapsed = t0.elapsed();
    assert_legal(&pos, &res.best_move.expect("wtime move"));
    assert!(res.depth >= 1);
    assert!(
        elapsed < Duration::from_millis(450),
        "wtime=1000ms (hard_limit<=180ms) overshot excessively: {elapsed:?}"
    );
}

#[test]
fn search_detects_stalemate_in_1_at_depth_1_and_avoids_blundering() {
    // 1. Queen stalemate-in-1: g2g6 stalemates Black immediately; depth 1 must score g2g6 as 0
    //    and avoid playing it when winning moves (like g2g7#) exist.
    let queen_pos = from_fen("7k/8/5K2/8/8/8/6Q1/8 w - - 0 1");
    let g2g6 = uci_move(&queen_pos, "g2g6");

    let mut s = Searcher::with_hash_mb(1);
    let forced_stale = s.search_simple(
        &queen_pos,
        &SearchLimits {
            depth: Some(1),
            searchmoves: vec![g2g6.clone()],
            ..Default::default()
        },
    );
    assert_eq!(
        forced_stale.score, 0,
        "depth-1 search of stalemate-in-1 g2g6 must return 0, got {}",
        forced_stale.score,
    );

    s.clear();
    let best_d1 = s.search_simple(
        &queen_pos,
        &SearchLimits {
            depth: Some(1),
            ..Default::default()
        },
    );
    assert_ne!(
        best_d1.best_move,
        Some(g2g6),
        "depth-1 search must not blunder into stalemate g2g6",
    );

    // 2. mtsp9liZ wrong-bishop stalemate-in-1: h6h7 stalemates Black immediately; depth 1 must score 0.
    let bishop_pos = from_fen("7k/8/5K1P/5B2/8/8/8/8 w - - 0 1");
    let h6h7 = uci_move(&bishop_pos, "h6h7");

    s.clear();
    let bishop_stale = s.search_simple(
        &bishop_pos,
        &SearchLimits {
            depth: Some(1),
            searchmoves: vec![h6h7],
            ..Default::default()
        },
    );
    assert_eq!(
        bishop_stale.score, 0,
        "depth-1 search of stalemate-in-1 h6h7 must return 0, got {}",
        bishop_stale.score,
    );
}

#[test]
fn search_qsearch_detects_stalemate_when_stand_pat_ge_beta_ge_zero() {
    // Black has Ka1 + Pa2 (own=2, occupied=3 <= 6) and is up a pawn (stand_pat > 0).
    // White's c3c2 stalemates Black immediately; every other White king move loses the pawn
    // race, setting root alpha < 0 so child qsearch sees beta = -alpha > 0 and stand_pat >= beta.
    // Previously `&& beta < 0` skipped stalemate detection here and returned stand_pat.
    let pos = from_fen("8/8/8/8/8/2K5/p7/k7 w - - 0 1");
    let c3c2 = uci_move(&pos, "c3c2");

    for backend in EvalKind::ALL {
        let mut s = Searcher::with_hash_mb(1);
        s.set_eval_kind(backend);
        let res = s.search_simple(
            &pos,
            &SearchLimits {
                depth: Some(1),
                ..Default::default()
            },
        );
        assert_eq!(
            res.best_move,
            Some(c3c2.clone()),
            "depth-1 search with {backend} must find saving stalemate c3c2, got {:?}",
            res.best_move,
        );
        assert_eq!(
            res.score, 0,
            "depth-1 stalemate save with {backend} must score 0, got {}",
            res.score,
        );
    }
}

#[test]
fn search_evaluates_mtsp9liz_wrong_bishop_and_knnvsk_near_zero_at_depth_8() {
    let mut s = Searcher::with_hash_mb(4);

    // mtsp9liZ wrong-color light-squared bishop + h-pawn vs lone King.
    for fen in [
        "7k/8/5K2/5B2/7P/8/8/8 w - - 0 1",
        "7k/7P/5K2/5B2/8/8/8/8 b - - 0 1",
    ] {
        let pos = from_fen(fen);
        s.clear();
        let res = s.search_simple(
            &pos,
            &SearchLimits {
                depth: Some(8),
                ..Default::default()
            },
        );
        assert!(
            res.score.abs() < 30,
            "depth-8 search on mtsp9liZ draw ({fen}) must stay near 0 (<30 cp), got {}",
            res.score,
        );
    }

    // KNNvK at depth 8 stays near 0.
    let knnvsk = from_fen("4k3/8/4K3/8/3NN3/8/8/8 w - - 0 1");
    s.clear();
    let knnvsk_res = s.search_simple(
        &knnvsk,
        &SearchLimits {
            depth: Some(8),
            ..Default::default()
        },
    );
    assert!(
        knnvsk_res.score.abs() < 35,
        "depth-8 search on KNNvK must stay near 0 (<35 cp), got {}",
        knnvsk_res.score,
    );
}

#[test]
fn search_tt_guard_respects_high_halfmove_clock() {
    // 1. 0 -> 98: Populate TT at halfmoves=0 with a high winning score for KRvK, then search
    //    the exact same board at halfmoves=98: stale low-halfmove TT entries must not mask the
    //    impending 50-move draw.
    let mut s = Searcher::with_hash_mb(4);
    let low_hm = from_fen("4k3/8/4K3/8/3R4/8/8/8 w - - 0 40");
    let high_hm = from_fen("4k3/8/4K3/8/3R4/8/8/8 w - - 98 89");

    let low_res = s.search_simple(
        &low_hm,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    assert!(
        low_res.score > 300,
        "KRvK at halfmoves=0 should be clearly winning, got {}",
        low_res.score,
    );

    let high_res = s.search_simple(
        &high_hm,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    assert!(
        high_res.score.abs() < 80,
        "KRvK at halfmoves=98 must not reuse stale low-halfmove TT score (got {} vs low_hm {})",
        high_res.score,
        low_res.score,
    );

    // 2. 98 -> 0: Search at halfmoves=98 first (reaching 50-move DRAW_SCORE leaves), then
    //    search the exact same board at halfmoves=0 with the SAME warm TT: high-halfmove
    //    searches must never write draw-poisoned scores into TT.
    let mut s_rev = Searcher::with_hash_mb(4);
    let high_first = s_rev.search_simple(
        &high_hm,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    assert!(
        high_first.score.abs() < 80,
        "KRvK at halfmoves=98 should score near 0, got {}",
        high_first.score,
    );

    let low_after_high = s_rev.search_simple(
        &low_hm,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    assert!(
        low_after_high.score > 300,
        "KRvK at halfmoves=0 must not be poisoned by prior halfmoves=98 TT writes (got {})",
        low_after_high.score,
    );
}

#[test]
fn search_populates_ponder_move_from_pv_and_tt_fallback() {
    let pos = Chess::default();
    let mut s = Searcher::with_hash_mb(4);

    // Multi-ply search populates a legal ponder_move from PV (and warms child TT entries).
    let deep = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    let bm = deep.best_move.expect("expected depth-4 best move");
    assert_legal(&pos, &bm);
    let pm = deep
        .ponder_move
        .expect("expected ponder_move from depth-4 search");
    let after_bm = pos.clone().play(&bm).unwrap();
    assert_legal(&after_bm, &pm);

    // Depth-1 search of `bm` produces a 1-move PV (`pv.len() == 1`), so `ponder_move`
    // must be recovered from the warm TT entry for `after_bm`.
    let shallow = s.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(1),
            searchmoves: vec![bm.clone()],
            ..Default::default()
        },
    );
    assert_eq!(shallow.best_move, Some(bm));
    assert_eq!(
        shallow.pv.len(),
        1,
        "depth-1 quiet search should have a 1-move PV so TT fallback is exercised"
    );
    let recovered = shallow
        .ponder_move
        .expect("expected TT fallback to populate ponder_move");
    assert_legal(&after_bm, &recovered);
}

#[test]
fn search_with_ponder_suspends_clock_until_hit_including_emergency_and_smp() {
    let pos = Chess::default();

    // 1. Emergency low-clock ponder: deepens past depth 1 while pondering, then stops
    //    immediately on `ponder_control.hit()`.
    let mut s_emg = Searcher::with_hash_mb(1);
    let stop_emg = Arc::new(AtomicBool::new(false));
    let ponder_emg = Arc::new(PonderControl::new());
    let hit_trigger = Arc::clone(&ponder_emg);

    let res_emg = s_emg.search_with_ponder(
        &pos,
        &[],
        &SearchLimits {
            wtime: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        stop_emg,
        Some(ponder_emg),
        |info| {
            if info.depth >= 3 && !hit_trigger.is_hit() {
                hit_trigger.hit();
            }
        },
    );
    assert_legal(&pos, &res_emg.best_move.expect("emergency ponder move"));
    assert!(
        res_emg.depth >= 3,
        "expected ponder search to deepen past depth 1 before hit, got depth {}",
        res_emg.depth
    );

    // 2. Multithreaded timed ponderhit: deepens while pondering, then finishes within budget after hit.
    let mut s_smp = Searcher::with_hash_mb(1);
    s_smp.set_threads(2);
    let stop_smp = Arc::new(AtomicBool::new(false));
    let ponder_smp = Arc::new(PonderControl::new());
    let hit_smp = Arc::clone(&ponder_smp);

    let res_smp = s_smp.search_with_ponder(
        &pos,
        &[],
        &SearchLimits {
            wtime: Some(Duration::from_millis(600)),
            ..Default::default()
        },
        stop_smp,
        Some(ponder_smp),
        |info| {
            if info.depth >= 3 && !hit_smp.is_hit() {
                hit_smp.hit();
            }
        },
    );
    let hit_at = hit_smp.hit_time().expect("ponderhit should have fired");
    assert_legal(&pos, &res_smp.best_move.expect("smp ponder move"));
    assert!(res_smp.depth >= 3);
    assert!(
        hit_at.elapsed() < Duration::from_millis(500),
        "multithreaded ponderhit overshot post-hit budget: {:?}",
        hit_at.elapsed()
    );
}

#[test]
fn search_singular_extensions_keep_pv_tt_and_nnue_sound_on_deep_tactics() {
    // Deep tactical mate-in-3 and a forcing middlegame position searched to depth 10
    // (exceeding the depth >= 8 singular extension threshold at interior nodes).
    let mate3 = from_fen("r1r3k1/5ppp/8/8/Q7/8/5PPP/2R1R1K1 w - - 0 1");
    for backend in EvalKind::ALL {
        let mut s = Searcher::with_hash_mb(4);
        s.set_eval_kind(backend);
        let res = s.search_simple(
            &mate3,
            &SearchLimits {
                depth: Some(10),
                ..Default::default()
            },
        );
        assert_eq!(
            res.best_move,
            Some(uci_move(&mate3, "c1c8")),
            "singular search failed mate-in-3 with {backend}"
        );
        assert_eq!(Score::from_raw(res.score), Score::Mate(3));
        assert!(!res.pv.is_empty());
        let mut cur = mate3.clone();
        for mv in &res.pv {
            assert_legal(&cur, mv);
            cur = cur.play(mv).unwrap();
        }
    }

    // Tactical middlegame (KiwiPete) searched to depth 10 on both backends:
    // verifies singular extensions + multi-cut + negative extensions produce a legal PV and
    // leave NNUE incremental evaluation consistent with fresh evaluation.
    let sharp = from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    for backend in EvalKind::ALL {
        let mut s = Searcher::with_hash_mb(4);
        s.set_eval_kind(backend);
        let eval_before = s.evaluate(&sharp);
        let res = s.search_simple(
            &sharp,
            &SearchLimits {
                depth: Some(10),
                ..Default::default()
            },
        );
        let bm = res.best_move.expect("expected best move at depth 10");
        assert_legal(&sharp, &bm);
        assert_eq!(res.depth, 10);
        assert!(!res.pv.is_empty());
        assert_eq!(res.pv[0], bm);
        let mut cur = sharp.clone();
        for mv in &res.pv {
            assert_legal(&cur, mv);
            cur = cur.play(mv).unwrap();
        }
        assert_eq!(s.evaluate(&sharp), eval_before);
    }
}

#[test]
fn search_persistent_history_consecutive_moves_and_clear_determinism() {
    let pos = from_fen("r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7");

    // Fresh baseline search at depth 6.
    let mut fresh = Searcher::with_hash_mb(4);
    let baseline = fresh.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(6),
            ..Default::default()
        },
    );
    let base_mv = baseline.best_move.clone().expect("baseline best move");
    assert_legal(&pos, &base_mv);

    // Run several consecutive moves on a persistent searcher without clearing
    // (warming and aging History, CaptureHistory, ContHistory, CounterMove, CorrHist, and TT).
    let mut cur = pos.clone();
    let mut history = vec![position_hash(&cur)];
    let mut persistent = Searcher::with_hash_mb(4);
    for _ in 0..4 {
        let stop = Arc::new(AtomicBool::new(false));
        let res = persistent.search(
            &cur,
            &history,
            &SearchLimits {
                depth: Some(5),
                ..Default::default()
            },
            stop,
            |_| {},
        );
        let mv = res.best_move.expect("consecutive move");
        assert_legal(&cur, &mv);
        cur = cur.play(&mv).unwrap();
        history.push(position_hash(&cur));
    }

    // After clear(), every persistent table must be completely zeroed, reproducing the
    // exact deterministic node count, score, best move, and PV of a fresh Searcher.
    persistent.clear();
    let after_clear = persistent.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(6),
            ..Default::default()
        },
    );
    assert_eq!(after_clear.nodes, baseline.nodes);
    assert_eq!(after_clear.score, baseline.score);
    assert_eq!(after_clear.best_move, baseline.best_move);
    assert_eq!(after_clear.pv, baseline.pv);

    // Switching EvalKind back and forth + clear() must also stay 100% deterministic.
    persistent.set_eval_kind(EvalKind::Material);
    let mat_res = persistent.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(4),
            ..Default::default()
        },
    );
    assert_legal(&pos, &mat_res.best_move.expect("material move"));
    persistent.set_eval_kind(EvalKind::Nnue);
    persistent.clear();
    let after_switch = persistent.search_simple(
        &pos,
        &SearchLimits {
            depth: Some(6),
            ..Default::default()
        },
    );
    assert_eq!(after_switch.nodes, baseline.nodes);
    assert_eq!(after_switch.best_move, baseline.best_move);
}

#[test]
fn search_persistent_thread_pool_rapid_lifecycle_no_deadlock() {
    let start = Chess::default();
    let mid = from_fen("r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7");
    let forced = from_fen("7k/4Q3/6K1/8/8/8/8/8 b - - 0 1");

    let t0 = std::time::Instant::now();
    {
        let mut s = Searcher::with_hash_mb(2);
        s.set_threads(4);

        // 1. Multiple consecutive SMP searches reusing persistent helper pool.
        for _ in 0..5 {
            let res = s.search_simple(
                &mid,
                &SearchLimits {
                    depth: Some(4),
                    ..Default::default()
                },
            );
            assert_legal(&mid, &res.best_move.expect("smp depth-4 move"));
            assert!(res.nodes > 0);
        }

        // 2. Rapid external stop cycles on persistent helpers.
        for _ in 0..4 {
            let stop = Arc::new(AtomicBool::new(false));
            let stopper = Arc::clone(&stop);
            let stopper_thread = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(5));
                stopper.store(true, Ordering::Relaxed);
            });
            let res = s.search(
                &start,
                &[],
                &SearchLimits {
                    infinite: true,
                    ..Default::default()
                },
                stop,
                |_| {},
            );
            stopper_thread.join().unwrap();
            assert_legal(&start, &res.best_move.expect("stopped smp move"));
        }

        // 3. Emergency ponder with SMP helpers enabled (must not hang and must deepen before hit).
        let ponder = Arc::new(PonderControl::new());
        let hit_trigger = Arc::clone(&ponder);
        let mut max_info_depth = 0u32;
        let res_ponder = s.search_with_ponder(
            &start,
            &[],
            &SearchLimits {
                wtime: Some(Duration::from_millis(15)),
                ..Default::default()
            },
            Arc::new(AtomicBool::new(false)),
            Some(ponder),
            |info| {
                max_info_depth = max_info_depth.max(info.depth);
                if info.depth >= 3 && !hit_trigger.is_hit() {
                    hit_trigger.hit();
                }
            },
        );
        assert_legal(&start, &res_ponder.best_move.expect("smp emergency ponder"));
        assert!(
            hit_trigger.is_hit(),
            "ponderhit should have fired at depth >= 3"
        );
        assert!(max_info_depth >= 3);
        assert!(res_ponder.depth >= 2);

        // 4. Single legal move guard skips helpers cleanly.
        let res_forced = s.search_simple(
            &forced,
            &SearchLimits {
                btime: Some(Duration::from_secs(30)),
                ..Default::default()
            },
        );
        assert_eq!(res_forced.best_move, Some(uci_move(&forced, "h8g8")));
        assert_eq!(res_forced.depth, 1);

        // 5. Dynamic thread count changes, clear(), hash resize, and eval kind switch.
        s.set_threads(2);
        s.clear();
        let res_2t = s.search_simple(
            &mid,
            &SearchLimits {
                nodes: Some(2_000),
                ..Default::default()
            },
        );
        assert_legal(&mid, &res_2t.best_move.expect("2t node-capped move"));

        s.set_threads(6);
        s.set_hash_mb(1);
        let res_6t = s.search_simple(
            &mid,
            &SearchLimits {
                depth: Some(3),
                ..Default::default()
            },
        );
        assert_legal(&mid, &res_6t.best_move.expect("6t move after hash resize"));

        s.set_eval_kind(EvalKind::Material);
        let res_mat = s.search_simple(
            &mid,
            &SearchLimits {
                depth: Some(3),
                ..Default::default()
            },
        );
        assert_legal(&mid, &res_mat.best_move.expect("6t material move"));

        s.set_eval_kind(EvalKind::Nnue);
        s.set_threads(1);
        let res_1t = s.search_simple(
            &start,
            &SearchLimits {
                depth: Some(3),
                ..Default::default()
            },
        );
        assert_legal(&start, &res_1t.best_move.expect("1t move after shrink"));

        s.set_threads(4);
        let res_final = s.search_simple(
            &start,
            &SearchLimits {
                depth: Some(3),
                ..Default::default()
            },
        );
        assert_legal(&start, &res_final.best_move.expect("final 4t move"));
        // Drop of `s` here joins all persistent helper threads cleanly.
    }

    assert!(
        t0.elapsed() < Duration::from_secs(10),
        "persistent pool lifecycle took unexpectedly long: {:?}",
        t0.elapsed()
    );
}

#[test]
fn best_thread_voting_prefers_shortest_mate_and_higher_voted_helper() {
    let pos = Chess::default();
    let e2e4 = uci_move(&pos, "e2e4");
    let d2d4 = uci_move(&pos, "d2d4");
    let g1f3 = uci_move(&pos, "g1f3");

    let cand = |depth: u32, score: i32, mv: &shakmaty::Move| ThreadVoteCandidate {
        completed_depth: depth,
        seldepth: depth,
        score,
        best_move: mv.clone(),
        pv: vec![mv.clone()],
    };

    // Empty or depth-0 candidates yield None.
    assert_eq!(select_best_thread(&[], 2), None);
    assert_eq!(select_best_thread(&[cand(0, 100, &e2e4)], 2), None);

    // Winning mate preference: shortest mate (highest mate score) beats non-mate and longer mates.
    let mate_candidates = [
        cand(12, 500, &e2e4),            // main: +500 cp
        cand(10, MATE_SCORE - 5, &d2d4), // helper 1: mate in 3
        cand(9, MATE_SCORE - 3, &g1f3),  // helper 2: mate in 2 (shortest!)
        cand(11, MATE_SCORE - 5, &d2d4), // helper 3: deeper mate in 3 (still slower than mate in 2)
    ];
    assert_eq!(select_best_thread(&mate_candidates, 2), Some(2));

    // Exact mate-distance tie prefers deeper thread, and full tie keeps main (index 0).
    let mate_tie = [
        cand(10, MATE_SCORE - 3, &e2e4),
        cand(10, MATE_SCORE - 3, &d2d4),
    ];
    assert_eq!(select_best_thread(&mate_tie, 2), Some(0));

    // Deeper / higher-voted helpers beat main thread's move.
    let vote_candidates = [
        cand(10, 40, &e2e4), // main: vote = (0 + 28) * 10 = 280
        cand(11, 60, &d2d4), // helper 1: vote = (20 + 28) * 11 = 528
        cand(10, 55, &d2d4), // helper 2: vote = (15 + 28) * 10 = 430 -> total d2d4 = 958
    ];
    // Winning move is d2d4; among d2d4 threads, helper 1 has highest depth (11 > 10).
    assert_eq!(select_best_thread(&vote_candidates, 2), Some(1));

    // When main and a helper agree on the winning move, deeper helper wins to report deeper PV.
    let deeper_same_move = [cand(10, 45, &e2e4), cand(12, 50, &e2e4)];
    assert_eq!(select_best_thread(&deeper_same_move, 2), Some(1));

    // Exact vote tie keeps main thread (index 0).
    let exact_tie = [cand(10, 50, &e2e4), cand(10, 50, &d2d4)];
    assert_eq!(select_best_thread(&exact_tie, 2), Some(0));

    // Avoiding forced mate against us: non-mate helper overwhelms getting-mated main thread.
    let avoid_mate = [
        cand(10, -MATE_SCORE + 5, &e2e4), // getting mated in 3
        cand(10, -250, &d2d4),            // down a minor piece, not mated
    ];
    assert_eq!(select_best_thread(&avoid_mate, 2), Some(1));

    // Severely lagging depth-1 helpers must not override a much deeper main thread with horizon noise.
    let lagging_helpers = [cand(4, 20, &e2e4), cand(1, 250, &d2d4), cand(1, 250, &d2d4)];
    assert_eq!(select_best_thread(&lagging_helpers, 2), Some(0));
}
