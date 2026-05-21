//! EPD format opening book reader.

use shakmaty::{CastlingMode, fen::Fen};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use super::types::{BookEntries, position_hash};

/// Reader for EPD format opening books.
pub struct EpdReader;

impl EpdReader {
    /// Read EPD file and populate book entries with positions.
    pub fn read(path: &Path, entries: &mut BookEntries) -> std::io::Result<()> {
        let f = File::open(path)?;
        let reader = BufReader::new(f);

        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            // EPD format: FEN + optional ops after semicolon. We just need the FEN part.
            let fen_part = trimmed
                .split_once(';')
                .map_or(trimmed, |(fen, _)| fen)
                .trim();

            let Ok(fen) = fen_part.parse::<Fen>() else {
                continue;
            };
            let Ok(pos) = fen.into_position(CastlingMode::Standard) else {
                continue;
            };

            // Store position with empty move list (EPD is positions only)
            let key = position_hash(&pos);
            entries.entry(key).or_default();
        }

        Ok(())
    }
}
