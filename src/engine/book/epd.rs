//! EPD format opening book reader.

use std::io::{self, BufRead};

use shakmaty::fen::Epd;
use shakmaty::san::SanPlus;
use shakmaty::{CastlingMode, Chess};

use crate::engine::position_hash;

use super::{BookEntries, add_move};

pub(super) fn read_epd<R: BufRead>(reader: R, entries: &mut BookEntries) -> io::Result<()> {
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line?;
        let line = if line_idx == 0 {
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            &line
        };
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let Some((epd_str, tail)) = split_epd_position_and_ops(trimmed) else {
            continue;
        };

        let Ok(epd) = epd_str.parse::<Epd>() else {
            continue;
        };
        let Ok(pos) = epd.into_position::<Chess>(CastlingMode::Standard) else {
            continue;
        };

        let key = position_hash(&pos);
        entries.entry(key).or_default();

        for op in split_epd_ops(tail) {
            let mut parts = op.split_whitespace().peekable();
            while parts
                .peek()
                .is_some_and(|tok| tok.bytes().all(|b| b.is_ascii_digit()))
            {
                parts.next();
            }
            if parts.next() == Some("bm") {
                for raw in parts {
                    let clean = raw.trim_end_matches(['!', '?']);
                    let normalized;
                    let san_str = if let Some(rest) = clean.strip_prefix("0-0-0") {
                        normalized = format!("O-O-O{rest}");
                        &normalized
                    } else if let Some(rest) = clean.strip_prefix("0-0") {
                        normalized = format!("O-O{rest}");
                        &normalized
                    } else {
                        clean
                    };
                    let Ok(san) = san_str.parse::<SanPlus>() else {
                        continue;
                    };
                    let Ok(mv) = san.san.to_move(&pos) else {
                        continue;
                    };
                    add_move(entries, key, mv.to_uci(CastlingMode::Standard));
                }
            }
        }
    }

    Ok(())
}

/// Splits an EPD/FEN line into a normalized 4-field EPD position string and the trailing ops slice.
fn split_epd_position_and_ops(line: &str) -> Option<(String, &str)> {
    let mut fields = [""; 4];
    let mut idx = 0usize;
    let bytes = line.as_bytes();
    let mut pos = 0usize;

    while idx < 4 {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start == pos {
            return None;
        }
        fields[idx] = &line[start..pos];
        idx += 1;
    }

    let epd_str = format!("{} {} {} {}", fields[0], fields[1], fields[2], fields[3]);
    Some((epd_str, line[pos..].trim()))
}

/// Splits semicolon-terminated EPD operations while ignoring semicolons inside quoted strings.
fn split_epd_ops(tail: &str) -> Vec<&str> {
    let mut ops = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;

    for (i, ch) in tail.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ';' {
            let seg = tail[start..i].trim();
            if !seg.is_empty() {
                ops.push(seg);
            }
            start = i + 1;
        }
    }

    let rem = tail[start..].trim();
    if !rem.is_empty() {
        ops.push(rem);
    }
    ops
}
