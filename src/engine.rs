pub mod book;
pub mod eval;
pub mod search;
pub mod tt;

use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{Chess, EnPassantMode, Position};

/// Compute the 64-bit Zobrist hash of a chess position (legal en-passant mode).
#[must_use]
pub fn position_hash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Count leaf nodes at `depth` plies from `pos`.
#[must_use]
pub fn perft(pos: &Chess, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = pos.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    moves
        .iter()
        .map(|mv| {
            let mut next = pos.clone();
            next.play_unchecked(mv);
            perft(&next, depth - 1)
        })
        .sum()
}
