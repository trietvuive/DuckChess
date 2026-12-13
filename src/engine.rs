pub mod board;
pub mod book;
pub mod eval;
pub mod search;
pub mod tt;

use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{Chess, EnPassantMode};

use board::{FastPos, fast_perft};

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
    let mut fp = FastPos::from_chess(pos);
    fast_perft(&mut fp, depth)
}
