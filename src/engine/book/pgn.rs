//! PGN format opening book reader.

use std::io::{self, BufRead};

use shakmaty::fen::{Epd, Fen};
use shakmaty::san::SanPlus;
use shakmaty::{CastlingMode, Chess, Position};

use crate::engine::position_hash;

use super::{BookEntries, add_move};

pub(super) fn read_pgn<R: BufRead>(reader: R, entries: &mut BookEntries) -> io::Result<()> {
    let mut start_fen: Option<String> = None;
    let mut movetext = String::new();
    let mut in_movetext = false;
    let mut in_brace_comment = false;

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line?;
        let line = if line_idx == 0 {
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            &line
        };
        let trimmed = line.trim();

        if in_brace_comment {
            movetext.push_str(line);
            movetext.push('\n');
            if trimmed.contains('}') {
                in_brace_comment = update_brace_state(in_brace_comment, line);
            }
            continue;
        }

        if trimmed.is_empty() {
            if in_movetext {
                ingest_game(start_fen.take().as_deref(), &movetext, entries);
                movetext.clear();
                in_movetext = false;
            }
            continue;
        }

        if trimmed.starts_with('%') {
            continue;
        }

        if trimmed.starts_with('[') {
            if in_movetext {
                ingest_game(start_fen.take().as_deref(), &movetext, entries);
                movetext.clear();
                in_movetext = false;
            }
            if let Some((tag, value)) = parse_tag(trimmed) {
                if tag.eq_ignore_ascii_case("event") {
                    start_fen = None;
                } else if tag.eq_ignore_ascii_case("fen") {
                    start_fen = Some(value);
                }
            }
            continue;
        }

        in_movetext = true;
        in_brace_comment = update_brace_state(in_brace_comment, line);
        movetext.push_str(line);
        movetext.push('\n');
    }

    if !movetext.is_empty() {
        ingest_game(start_fen.as_deref(), &movetext, entries);
    }

    Ok(())
}

fn update_brace_state(mut in_brace: bool, line: &str) -> bool {
    for ch in line.chars() {
        if in_brace {
            if ch == '}' {
                in_brace = false;
            }
        } else if ch == '{' {
            in_brace = true;
        } else if ch == ';' {
            break;
        }
    }
    in_brace
}

fn parse_tag(line: &str) -> Option<(&str, String)> {
    let inner = line.strip_prefix('[')?.trim_start();
    let quote_start = inner.find('"')?;
    let name = inner[..quote_start].trim();
    if name.is_empty() {
        return None;
    }

    let mut value = String::new();
    let mut escaped = false;
    for ch in inner[quote_start + 1..].chars() {
        if escaped {
            value.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some((name, value));
        } else {
            value.push(ch);
        }
    }
    None
}

fn parse_start_position(fen_str: Option<&str>) -> Option<Chess> {
    match fen_str {
        None => Some(Chess::default()),
        Some(s) => s
            .parse::<Fen>()
            .ok()
            .and_then(|f| f.into_position::<Chess>(CastlingMode::Standard).ok())
            .or_else(|| {
                s.parse::<Epd>()
                    .ok()
                    .and_then(|e| e.into_position::<Chess>(CastlingMode::Standard).ok())
            }),
    }
}

fn ingest_game(start_fen: Option<&str>, text: &str, entries: &mut BookEntries) {
    let Some(mut pos) = parse_start_position(start_fen) else {
        return;
    };

    let mut chars = text.char_indices().peekable();
    let mut paren_depth: usize = 0;

    while let Some((idx, ch)) = chars.next() {
        match ch {
            '{' => {
                for (_, c) in chars.by_ref() {
                    if c == '}' {
                        break;
                    }
                }
            }
            ';' => {
                for (_, c) in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
            }
            '(' => {
                paren_depth += 1;
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
            }
            c if paren_depth > 0 || c.is_whitespace() => {}
            '$' => {
                while chars.peek().is_some_and(|(_, c)| c.is_ascii_digit()) {
                    chars.next();
                }
            }
            _ => {
                let mut end = idx + ch.len_utf8();
                while let Some(&(next_idx, next_ch)) = chars.peek() {
                    if next_ch.is_whitespace()
                        || matches!(next_ch, '{' | '}' | '(' | ')' | ';' | '$')
                    {
                        break;
                    }
                    end = next_idx + next_ch.len_utf8();
                    chars.next();
                }
                let token = &text[idx..end];
                if !ingest_token(token, &mut pos, entries) {
                    break;
                }
            }
        }
    }
}

/// Processes one main-line PGN token. Returns `false` if the game has ended or failed to parse.
fn ingest_token(token: &str, pos: &mut Chess, entries: &mut BookEntries) -> bool {
    if matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*") {
        return false;
    }

    if token.chars().all(|c| c == '.') {
        return true;
    }

    let san_raw = if token.starts_with("0-0") {
        token
    } else if token.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        if !token.contains('.') {
            return true;
        }
        let stripped = token.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        if stripped.is_empty() {
            return true;
        }
        stripped
    } else {
        token
    };

    let san_clean = san_raw.trim_end_matches(['!', '?']);
    if san_clean.is_empty() {
        return true;
    }

    let normalized;
    let san_str = if let Some(rest) = san_clean.strip_prefix("0-0-0") {
        normalized = format!("O-O-O{rest}");
        &normalized
    } else if let Some(rest) = san_clean.strip_prefix("0-0") {
        normalized = format!("O-O{rest}");
        &normalized
    } else {
        san_clean
    };

    let Ok(san) = san_str.parse::<SanPlus>() else {
        return false;
    };
    let Ok(mv) = san.san.to_move(pos) else {
        return false;
    };

    let key = position_hash(pos);
    add_move(entries, key, mv.to_uci(CastlingMode::Standard));

    let Ok(next) = pos.clone().play(&mv) else {
        return false;
    };
    *pos = next;
    true
}
