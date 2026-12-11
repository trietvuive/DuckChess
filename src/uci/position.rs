//! UCI `position` command application and move parsing.

use shakmaty::fen::{Epd, Fen};
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Move, Position};

use crate::engine::position_hash;

/// Parses a single UCI coordinate move (e.g. `"e2e4"`, `"e1g1"`, `"a7a8q"`) and verifies legality.
#[must_use]
pub fn parse_uci_move(board: &Chess, move_str: &str) -> Option<Move> {
    let uci: UciMove = move_str.parse().ok()?;
    let mv = uci.to_move(board).ok()?;
    board.is_legal(&mv).then_some(mv)
}

/// Builds a [`Chess`] position and its full position hash history from a UCI `position` command.
///
/// Returns an error if the FEN/EPD is invalid or any move in `moves` is illegal, leaving the
/// caller's existing board untouched.
pub fn build_position(
    startpos: bool,
    fen: Option<&str>,
    moves: &[String],
) -> Result<(Chess, Vec<u64>), String> {
    let mut board = if startpos {
        Chess::default()
    } else if let Some(fen_str) = fen {
        parse_fen_or_epd(fen_str).ok_or_else(|| format!("invalid FEN: {fen_str}"))?
    } else {
        return Err("position command missing startpos or fen".to_string());
    };

    let mut history = Vec::with_capacity(moves.len() + 1);
    history.push(position_hash(&board));

    for move_str in moves {
        let mv = parse_uci_move(&board, move_str)
            .ok_or_else(|| format!("illegal or invalid move: {move_str}"))?;
        let next = board
            .clone()
            .play(&mv)
            .map_err(|err| format!("failed to play move {move_str}: {err}"))?;
        board = next;
        history.push(position_hash(&board));
    }

    Ok((board, history))
}

fn parse_fen_or_epd(s: &str) -> Option<Chess> {
    s.parse::<Fen>()
        .ok()
        .and_then(|f| f.into_position::<Chess>(CastlingMode::Standard).ok())
        .or_else(|| {
            s.parse::<Epd>()
                .ok()
                .and_then(|e| e.into_position::<Chess>(CastlingMode::Standard).ok())
        })
}
