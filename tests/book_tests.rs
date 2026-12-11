//! Opening book tests covering PGN and EPD parsing, weighting, and probing.

use std::path::PathBuf;

use duck_chess::OpeningBook;
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Position};

fn from_fen(fen: &str) -> Chess {
    let f: Fen = fen.parse().unwrap();
    f.into_position(CastlingMode::Standard).unwrap()
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[test]
fn empty_book_behavior() {
    let book = OpeningBook::new();
    assert!(book.is_empty());
    assert_eq!(book.len(), 0);
    let pos = Chess::default();
    assert!(!book.contains(&pos));
    assert!(book.moves(&pos).is_empty());
    assert!(book.probe(&pos).is_none());
}

#[test]
fn load_epd_fixture_and_auto_detect() {
    let book_direct = OpeningBook::load_epd(fixture("test_book.epd")).expect("load epd");
    let book_auto = OpeningBook::load(fixture("test_book.epd")).expect("load auto epd");
    assert!(!book_direct.is_empty());
    assert_eq!(book_direct.len(), book_auto.len());

    let pos = from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3");
    assert!(book_direct.contains(&pos));
    assert!(book_auto.contains(&pos));
}

#[test]
fn load_pgn_fixture_and_auto_detect() {
    let book_direct = OpeningBook::load_pgn(fixture("test_book.pgn")).expect("load pgn");
    let book_auto = OpeningBook::load(fixture("test_book.pgn")).expect("load auto pgn");
    assert!(!book_direct.is_empty());
    assert_eq!(book_direct.len(), book_auto.len());

    let pos = Chess::default();
    let mv = book_direct.probe(&pos).expect("book move");
    assert!(pos.is_legal(&mv));
}

#[test]
fn load_rejects_unsupported_extension_and_missing_file() {
    assert!(OpeningBook::load("nonexistent.pgn").is_err());
    assert!(OpeningBook::load("opening.bin").is_err());
    assert!(OpeningBook::load("opening.txt").is_err());
}

#[test]
fn pgn_handles_comments_variations_nags_and_compact_move_numbers() {
    let pgn = "\u{feff}[Event \"Test 1\"]\n\
        [Result \"1-0\"]\n\
        \n\
        1.e4! {e5 or c5 are main replies;\n\
        \n\
        Be5 is mentioned in comment} 1...e5? (1... c5 {Sicilian (nested)}) 2.Nf3$1 Nc6$2 ; line comment d4\n\
        3.Bb5 a6 1-0\n\
        [Event \"Back-to-back without blank line\"]\n\
        1. d4 Nf6 2. c4 e6 *\n";

    let book = OpeningBook::from_pgn_str(pgn);
    let start = Chess::default();
    let start_moves = book.moves(&start);
    assert_eq!(start_moves.len(), 2);

    let uci_moves: Vec<String> = start_moves
        .iter()
        .map(|(m, _)| m.to_uci(CastlingMode::Standard).to_string())
        .collect();
    assert!(uci_moves.contains(&"e2e4".to_string()));
    assert!(uci_moves.contains(&"d2d4".to_string()));

    // Verify moves after 1. e4 e5 2. Nf3 Nc6 3. Bb5 were ingested despite comments/variations.
    let after_e4_e5 = from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
    let reply = book.moves(&after_e4_e5);
    assert_eq!(reply.len(), 1);
    assert_eq!(
        reply[0].0.to_uci(CastlingMode::Standard).to_string(),
        "g1f3"
    );

    // Verify 1... c5 from the variation was NOT ingested as a main-line move.
    let after_e4 = from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    let black_replies = book.moves(&after_e4);
    assert_eq!(black_replies.len(), 1);
    assert_eq!(
        black_replies[0]
            .0
            .to_uci(CastlingMode::Standard)
            .to_string(),
        "e7e5"
    );
}

#[test]
fn pgn_handles_custom_fen_and_zero_castling() {
    let pgn = "\
        [Event \"Custom FEN\"]\n\
        [SetUp \"1\"]\n\
        [FEN \"r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1\"]\n\
        \n\
        1. 0-0 0-0-0 *\n\
        \n\
        [Event \"Empty FEN game\"]\n\
        [FEN \"8/8/8/8/8/8/4K3/4k3 w - - 0 1\"]\n\
        \n\
        [Event \"Normal game after empty FEN game\"]\n\
        \n\
        1. c4 *\n";

    let book = OpeningBook::from_pgn_str(pgn);

    let castle_pos = from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1");
    let castle_moves = book.moves(&castle_pos);
    assert_eq!(castle_moves.len(), 1);
    assert_eq!(
        castle_moves[0].0.to_uci(CastlingMode::Standard).to_string(),
        "e1g1"
    );

    let start_moves = book.moves(&Chess::default());
    assert_eq!(start_moves.len(), 1);
    assert_eq!(
        start_moves[0].0.to_uci(CastlingMode::Standard).to_string(),
        "c2c4"
    );
}

#[test]
fn pgn_tracks_weighted_frequencies() {
    let pgn = "\
        1. e4 e5 *\n\n\
        1. e4 c5 *\n\n\
        1. e4 e6 *\n\n\
        1. d4 d5 *\n";

    let book = OpeningBook::from_pgn_str(pgn);
    let moves = book.moves(&Chess::default());
    assert_eq!(moves.len(), 2);
    assert_eq!(
        moves[0].0.to_uci(CastlingMode::Standard).to_string(),
        "e2e4"
    );
    assert_eq!(moves[0].1, 3);
    assert_eq!(
        moves[1].0.to_uci(CastlingMode::Standard).to_string(),
        "d2d4"
    );
    assert_eq!(moves[1].1, 1);
}

#[test]
fn epd_parses_standard_4_field_opcodes_and_best_moves() {
    let epd = "\u{feff}# Comment line\n\
        rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - bm e4! d4; id \"start\"; c0 \"note; semi\";\n\
        r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - bm 0-0;\n\
        rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3\n";

    let book = OpeningBook::from_epd_str(epd);
    assert_eq!(book.len(), 3);

    let start = Chess::default();
    assert!(book.contains(&start));
    let start_moves: Vec<String> = book
        .moves(&start)
        .iter()
        .map(|(m, _)| m.to_uci(CastlingMode::Standard).to_string())
        .collect();
    assert_eq!(start_moves.len(), 2);
    assert!(start_moves.contains(&"e2e4".to_string()));
    assert!(start_moves.contains(&"d2d4".to_string()));
    let probed = book.probe(&start).expect("probe should return bm");
    assert!(start.is_legal(&probed));

    let castle_pos = from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1");
    let castle_mv = book.probe(&castle_pos).expect("castle bm");
    assert_eq!(castle_mv.to_uci(CastlingMode::Standard).to_string(), "e1g1");

    let after_e4 = from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
    assert!(book.contains(&after_e4));
    assert!(book.probe(&after_e4).is_none());
}
