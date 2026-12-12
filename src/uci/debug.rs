//! Non-standard UCI debug and benchmark commands (`d`/`display`, `eval`, `perft`, `bench`).

use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, File, Position, Rank, Square};

use crate::engine::search::{SearchLimits, Searcher};
use crate::engine::{perft, position_hash};

/// Default search depth for the `bench` command.
pub const DEFAULT_BENCH_DEPTH: u32 = 14;

/// Fixed transposition table size (MB) used by `bench` for deterministic node counts.
pub const BENCH_HASH_MB: usize = 16;

/// Fixed suite of 20 diverse standard chess positions for deterministic benchmarking.
///
/// Covers openings, middlegames, tactics, castling, en passant, promotions, and endgames.
pub const BENCH_FENS: [&str; 20] = [
    // 1. Starting position
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    // 2. Kiwipete: complex castling, captures, pins, and promotions
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    // 3. Sicilian Najdorf opening
    "r1bqkb1r/1p2pppp/p1np1n2/8/3NP3/2N1B3/PPP2PPP/R2QKB1R w KQkq - 0 7",
    // 4. Ruy Lopez Chigorin closed structure
    "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 0 9",
    // 5. Queen's Gambit Declined middlegame
    "r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8",
    // 6. King's Indian Defense opposite-wing middlegame
    "r1b2rk1/pp2npbp/1qn1p1p1/2ppP3/3P4/2P2NP1/PP1N1PBP/R1BQ1RK1 b - - 0 10",
    // 7. Legal en passant target (e5xf6)
    "r1bq1rk1/ppp1b1pp/2n1p3/3pPp2/3P4/2N2N2/PPP1BPPP/R1BQ1RK1 w - f6 0 8",
    // 8. Promotion and castling tactics (Perft position 5)
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    // 9. Symmetrical sharp middlegame (Perft position 6)
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    // 10. Opposite-side castling middlegame
    "2kr1b1r/ppp1qppp/2n1bn2/3pp3/4P3/1NN1B3/PPP1BPPP/R2Q1RK1 w - - 0 10",
    // 11. Sharp tactical attack on f7 with full castling rights
    "r1bqk2r/ppp2ppp/2n5/3np1N1/2B5/8/PPPP1PPP/RNBQK2R w KQkq - 0 6",
    // 12. Complex queen + rooks middlegame (Black to move)
    "r2q1rk1/1b1nbppp/p2ppn2/1p4B1/3NP3/1BN2Q2/PPP2PPP/3RR1K1 b - - 0 12",
    // 13. Promotion race with rooks and knight
    "8/1P3pk1/5n1p/4p3/8/1r4P1/1R3P1P/6K1 w - - 0 36",
    // 14. Heavy-piece central tension (Black to move)
    "3r2k1/p1rq1ppp/1p2p3/3pP3/3P4/P1R2Q2/1P3PPP/2R3K1 b - - 0 22",
    // 15. Minor-piece and rooks transition (Black to move)
    "3r2k1/pp3ppp/2n1pn2/2bp4/3P4/2PB1N2/PP3PPP/R1B2RK1 b - - 0 14",
    // 16. Rook endgame with passed/connected pawns
    "8/5pk1/R5pp/2p5/2P5/6PP/5PK1/r7 w - - 0 38",
    // 17. Rook endgame with active rook (Black to move)
    "8/1p3k2/p4p2/3R4/P4P2/1P6/6K1/3r4 b - - 0 42",
    // 18. Opposite-colored bishops endgame
    "8/5pk1/3p2p1/2pP1b1p/2P4P/4B1P1/5PK1/8 w - - 0 40",
    // 19. Knight vs bishop endgame (Black to move)
    "8/pp3pk1/2p3p1/4n2p/2P1P2P/1P4P1/P3B1K1/8 b - - 0 35",
    // 20. King and pawn endgame
    "8/5pk1/p2p2p1/1p1P3p/1P5P/P5P1/5PK1/8 w - - 0 40",
];

const RANKS_DESC: [Rank; 8] = [
    Rank::Eighth,
    Rank::Seventh,
    Rank::Sixth,
    Rank::Fifth,
    Rank::Fourth,
    Rank::Third,
    Rank::Second,
    Rank::First,
];

const FILES_ASC: [File; 8] = [
    File::A,
    File::B,
    File::C,
    File::D,
    File::E,
    File::F,
    File::G,
    File::H,
];

/// Writes a human-readable ASCII board, FEN string, and Zobrist key.
pub fn cmd_display(board: &Chess, out: &mut impl Write) -> io::Result<()> {
    writeln!(out, " +---+---+---+---+---+---+---+---+")?;
    for rank in RANKS_DESC {
        write!(out, " |")?;
        for file in FILES_ASC {
            let sq = Square::from_coords(file, rank);
            let ch = board.board().piece_at(sq).map_or('.', |p| p.char());
            write!(out, " {ch} |")?;
        }
        writeln!(out, " {}", rank.char())?;
        writeln!(out, " +---+---+---+---+---+---+---+---+")?;
    }
    writeln!(out, "   a   b   c   d   e   f   g   h")?;
    writeln!(out)?;
    let fen = Fen::from_position(board.clone(), EnPassantMode::Legal);
    writeln!(out, "Fen: {fen}")?;
    writeln!(out, "Key: {:016X}", position_hash(board))?;
    Ok(())
}

/// Writes the static evaluation of `board` from the side-to-move perspective.
pub fn cmd_eval(searcher: &Searcher, board: &Chess, out: &mut impl Write) -> io::Result<()> {
    let score = searcher.evaluate(board);
    let side = match board.turn() {
        Color::White => "White",
        Color::Black => "Black",
    };
    writeln!(
        out,
        "Evaluation ({}): {score} cp (positive = {side} advantage)",
        searcher.eval_kind().as_uci_str()
    )
}

/// Runs perft (with divide output when `depth > 0`) and prints node count, time, and NPS.
pub fn cmd_perft(board: &Chess, depth: u32, out: &mut impl Write) -> io::Result<()> {
    let start = Instant::now();
    let total = if depth == 0 {
        1
    } else {
        let mut sum = 0u64;
        for mv in board.legal_moves() {
            let child = board.clone().play(&mv).expect("legal move");
            let nodes = perft(&child, depth - 1);
            writeln!(out, "{}: {nodes}", mv.to_uci(CastlingMode::Standard))?;
            sum += nodes;
        }
        sum
    };
    let elapsed = start.elapsed();
    let nanos = elapsed.as_nanos();
    let nps = (u128::from(total) * 1_000_000_000)
        .checked_div(nanos)
        .unwrap_or(0);
    writeln!(
        out,
        "Nodes: {total} ({} ms, {nps} nps)",
        elapsed.as_millis()
    )
}

/// Runs a deterministic fixed-depth search benchmark over [`BENCH_FENS`].
///
/// Uses fixed `Hash=16`, `Threads=1`, `MultiPV=1`, `Randomness=0`, clearing the
/// transposition table between positions, and ends with an OpenBench-compatible
/// `<total_nodes> nodes <nps> nps` summary line.
pub fn cmd_bench(depth: u32, out: &mut impl Write) -> io::Result<()> {
    let depth = depth.max(1);
    let mut searcher = Searcher::with_hash_mb(BENCH_HASH_MB);
    searcher.set_threads(1);
    searcher.set_multi_pv(1);
    searcher.set_randomness(0);

    let limits = SearchLimits {
        depth: Some(depth),
        ..SearchLimits::default()
    };

    let start = Instant::now();
    let mut total_nodes = 0u64;

    for (idx, fen_str) in BENCH_FENS.iter().enumerate() {
        let board = fen_str
            .parse::<Fen>()
            .expect("valid bench FEN")
            .into_position::<Chess>(CastlingMode::Standard)
            .expect("legal bench position");
        let history = [position_hash(&board)];

        searcher.clear();
        let stop = Arc::new(AtomicBool::new(false));
        let pos_start = Instant::now();
        let result = searcher.search(&board, &history, &limits, stop, |_| {});
        let pos_ms = pos_start.elapsed().as_millis();
        total_nodes = total_nodes.saturating_add(result.nodes);

        let best = result.best_move.map_or_else(
            || "0000".to_string(),
            |mv| mv.to_uci(CastlingMode::Standard).to_string(),
        );
        writeln!(
            out,
            "info string bench [{}/{}] depth {depth} bestmove {best} nodes {} time {pos_ms} ms",
            idx + 1,
            BENCH_FENS.len(),
            result.nodes,
        )?;
        out.flush()?;
    }

    let elapsed = start.elapsed();
    let nanos = elapsed.as_nanos();
    let nps = (u128::from(total_nodes) * 1_000_000_000)
        .checked_div(nanos)
        .unwrap_or(0);

    writeln!(out, "{total_nodes} nodes {nps} nps")?;
    out.flush()
}
