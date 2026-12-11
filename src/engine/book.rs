//! Opening book supporting PGN and EPD formats.

mod epd;
mod pgn;

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufReader, Cursor};
use std::path::Path;

use shakmaty::uci::UciMove;
use shakmaty::{Chess, Move, Position};

use crate::engine::position_hash;

type BookEntries = HashMap<u64, Vec<(UciMove, u32)>>;

fn add_move(entries: &mut BookEntries, key: u64, uci: UciMove) {
    let moves = entries.entry(key).or_default();
    if let Some((_, weight)) = moves.iter_mut().find(|(m, _)| *m == uci) {
        *weight = weight.saturating_add(1);
    } else {
        moves.push((uci, 1));
    }
}

/// Opening book mapping position Zobrist hashes to weighted UCI moves.
#[derive(Debug, Clone, Default)]
pub struct OpeningBook {
    entries: BookEntries,
}

impl OpeningBook {
    /// Creates an empty opening book.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads an opening book from a `.pgn` or `.epd` file (detected by extension).
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        match path.extension().and_then(OsStr::to_str) {
            Some(ext) if ext.eq_ignore_ascii_case("pgn") => Self::load_pgn(path),
            Some(ext) if ext.eq_ignore_ascii_case("epd") => Self::load_epd(path),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported opening book extension: {}", path.display()),
            )),
        }
    }

    /// Loads an opening book from a PGN file.
    pub fn load_pgn(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut book = Self::new();
        pgn::read_pgn(BufReader::new(file), &mut book.entries)?;
        Ok(book)
    }

    /// Loads an opening book from an EPD file.
    pub fn load_epd(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut book = Self::new();
        epd::read_epd(BufReader::new(file), &mut book.entries)?;
        Ok(book)
    }

    /// Parses an opening book from PGN text in memory.
    #[must_use]
    pub fn from_pgn_str(content: &str) -> Self {
        let mut book = Self::new();
        let _ = pgn::read_pgn(Cursor::new(content.as_bytes()), &mut book.entries);
        book
    }

    /// Parses an opening book from EPD text in memory.
    #[must_use]
    pub fn from_epd_str(content: &str) -> Self {
        let mut book = Self::new();
        let _ = epd::read_epd(Cursor::new(content.as_bytes()), &mut book.entries);
        book
    }

    /// Returns `true` if `pos` is present in the book (even if it has no associated moves).
    #[must_use]
    pub fn contains(&self, pos: &Chess) -> bool {
        self.entries.contains_key(&position_hash(pos))
    }

    /// Returns all legal book moves for `pos` with their weights, sorted by descending weight.
    #[must_use]
    pub fn moves(&self, pos: &Chess) -> Vec<(Move, u32)> {
        let Some(raw) = self.entries.get(&position_hash(pos)) else {
            return Vec::new();
        };
        let mut result: Vec<(Move, u32)> = raw
            .iter()
            .filter_map(|(uci, weight)| {
                let mv = uci.to_move(pos).ok()?;
                pos.is_legal(&mv).then_some((mv, *weight))
            })
            .collect();
        result.sort_by_key(|a| std::cmp::Reverse(a.1));
        result
    }

    /// Probes the book for `pos` and returns a weighted-random legal book move, if any.
    #[must_use]
    pub fn probe(&self, pos: &Chess) -> Option<Move> {
        let candidates = self.moves(pos);
        let total: u64 = candidates.iter().map(|(_, w)| u64::from(*w)).sum();
        if total == 0 {
            return None;
        }
        let mut pick = rand::random_range(0..total);
        for (mv, weight) in candidates {
            let w = u64::from(weight);
            if pick < w {
                return Some(mv);
            }
            pick -= w;
        }
        None
    }

    /// Number of distinct positions stored in the book.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the book contains no positions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
