//! Search and transposition table correctness tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use duck_chess::engine::position_hash;
use duck_chess::engine::search::{
    MATE_SCORE, MIN_HASH_MB, Score, SearchInfo, SearchLimits, Searcher,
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

    // Store and probe key 0.
    tt.store(0, packed, 4, 42, TTFlag::Exact);
    let entry = tt.probe(0).expect("key 0 entry");
    assert_eq!(entry.best_move, packed);
    assert_eq!(entry.depth, 4);
    assert_eq!(entry.score, 42);
    assert_eq!(entry.flag, TTFlag::Exact);

    // Storing a fail-low with PackedMove::NONE preserves the existing best move for the same key.
    tt.store(0, PackedMove::NONE, 5, 10, TTFlag::UpperBound);
    let updated = tt.probe(0).expect("updated entry");
    assert_eq!(updated.best_move, packed);
    assert_eq!(updated.depth, 5);
    assert_eq!(updated.flag, TTFlag::UpperBound);

    // Advancing search generation drops stale entries from hashfull.
    tt.new_search();
    assert_eq!(tt.hashfull(), 0);

    tt.clear();
    assert!(tt.probe(0).is_none());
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
