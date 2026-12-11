//! Non-standard UCI debug commands (`d`/`display`, `eval`, `perft`).

use std::io::{self, Write};
use std::time::Instant;

use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, File, Position, Rank, Square};

use crate::engine::search::Searcher;
use crate::engine::{perft, position_hash};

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
