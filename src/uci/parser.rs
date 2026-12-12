//! Stateless UCI command parser.

use std::time::Duration;

/// Parsed parameters for a UCI `go` command.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoParams {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub movetime: Option<Duration>,
    pub wtime: Option<Duration>,
    pub btime: Option<Duration>,
    pub winc: Option<Duration>,
    pub binc: Option<Duration>,
    pub movestogo: Option<u32>,
    pub mate: Option<u32>,
    pub infinite: bool,
    pub ponder: bool,
    pub multi_pv: Option<usize>,
    pub searchmoves: Vec<String>,
    pub perft: Option<u32>,
}

/// A parsed UCI (or debug) input command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UciCommand {
    Uci,
    Debug(bool),
    IsReady,
    SetOption {
        name: String,
        value: Option<String>,
    },
    UciNewGame,
    Position {
        startpos: bool,
        fen: Option<String>,
        moves: Vec<String>,
    },
    Go(GoParams),
    Stop,
    PonderHit,
    Quit,
    Display,
    Eval,
    Perft(u32),
    Bench(Option<u32>),
}

/// Parses a single line of UCI input. Returns `None` for blank or unrecognized commands.
#[must_use]
pub fn parse_command(line: &str) -> Option<UciCommand> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    let (cmd, rest) = split_first_word(trimmed);
    match cmd {
        "uci" => Some(UciCommand::Uci),
        "debug" => match rest.split_whitespace().next() {
            Some("on") => Some(UciCommand::Debug(true)),
            Some("off") => Some(UciCommand::Debug(false)),
            _ => None,
        },
        "isready" => Some(UciCommand::IsReady),
        "setoption" => parse_setoption(rest),
        "ucinewgame" => Some(UciCommand::UciNewGame),
        "position" => parse_position(rest),
        "go" => Some(UciCommand::Go(parse_go(rest))),
        "stop" => Some(UciCommand::Stop),
        "ponderhit" => Some(UciCommand::PonderHit),
        "quit" => Some(UciCommand::Quit),
        "d" | "display" => Some(UciCommand::Display),
        "eval" => Some(UciCommand::Eval),
        "perft" => {
            let depth = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            Some(UciCommand::Perft(depth))
        }
        "bench" => {
            let depth = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&d| d > 0);
            Some(UciCommand::Bench(depth))
        }
        _ => None,
    }
}

fn split_first_word(s: &str) -> (&str, &str) {
    match s.find(char::is_whitespace) {
        Some(idx) => (&s[..idx], s[idx..].trim_start()),
        None => (s, ""),
    }
}

/// Parses `setoption name <id> [value <x>]` while preserving spaces and `"name"`/`"value"` inside `<x>`.
fn parse_setoption(rest: &str) -> Option<UciCommand> {
    let (kw, after_name) = split_first_word(rest);
    if !kw.eq_ignore_ascii_case("name") {
        return None;
    }

    // Locate the first whitespace-delimited "value" keyword after "name" (case-insensitive).
    let mut value_split: Option<(usize, usize)> = None;
    let mut pos = 0usize;
    let bytes = after_name.as_bytes();
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start < pos && after_name[start..pos].eq_ignore_ascii_case("value") {
            value_split = Some((start, pos));
            break;
        }
    }

    let (name_raw, value) = match value_split {
        Some((start, end)) => (
            after_name[..start].trim(),
            Some(after_name[end..].trim().to_string()),
        ),
        None => (after_name.trim(), None),
    };

    if name_raw.is_empty() {
        return None;
    }

    Some(UciCommand::SetOption {
        name: name_raw.to_string(),
        value,
    })
}

fn parse_position(rest: &str) -> Option<UciCommand> {
    let mut tokens = rest.split_whitespace().peekable();
    let first = tokens.next()?;

    let (startpos, fen) = match first {
        "startpos" => (true, None),
        "fen" => {
            let mut fen_parts = Vec::new();
            while let Some(&tok) = tokens.peek() {
                if tok == "moves" {
                    break;
                }
                fen_parts.push(tok);
                tokens.next();
            }
            if fen_parts.is_empty() {
                return None;
            }
            (false, Some(fen_parts.join(" ")))
        }
        _ => return None,
    };

    let mut moves = Vec::new();
    if tokens.peek() == Some(&"moves") {
        tokens.next();
        moves.extend(tokens.map(str::to_string));
    }

    Some(UciCommand::Position {
        startpos,
        fen,
        moves,
    })
}

fn is_go_keyword(token: &str) -> bool {
    matches!(
        token,
        "searchmoves"
            | "ponder"
            | "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "depth"
            | "nodes"
            | "mate"
            | "movetime"
            | "infinite"
            | "multipv"
            | "perft"
    )
}

fn parse_duration_ms(s: &str) -> Option<Duration> {
    if let Ok(ms) = s.parse::<u64>() {
        return Some(Duration::from_millis(ms));
    }
    s.parse::<i64>()
        .ok()
        .map(|ms| Duration::from_millis(u64::try_from(ms.max(0)).unwrap_or(0)))
}

fn parse_go(rest: &str) -> GoParams {
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    let mut params = GoParams::default();
    let mut i = 0usize;

    while i < tokens.len() {
        match tokens[i] {
            "depth" if i + 1 < tokens.len() => {
                params.depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "nodes" if i + 1 < tokens.len() => {
                params.nodes = tokens[i + 1].parse().ok();
                i += 2;
            }
            "movetime" if i + 1 < tokens.len() => {
                params.movetime = parse_duration_ms(tokens[i + 1]);
                i += 2;
            }
            "wtime" if i + 1 < tokens.len() => {
                params.wtime = parse_duration_ms(tokens[i + 1]);
                i += 2;
            }
            "btime" if i + 1 < tokens.len() => {
                params.btime = parse_duration_ms(tokens[i + 1]);
                i += 2;
            }
            "winc" if i + 1 < tokens.len() => {
                params.winc = parse_duration_ms(tokens[i + 1]);
                i += 2;
            }
            "binc" if i + 1 < tokens.len() => {
                params.binc = parse_duration_ms(tokens[i + 1]);
                i += 2;
            }
            "movestogo" if i + 1 < tokens.len() => {
                params.movestogo = tokens[i + 1].parse().ok();
                i += 2;
            }
            "mate" if i + 1 < tokens.len() => {
                params.mate = tokens[i + 1].parse().ok();
                i += 2;
            }
            "multipv" if i + 1 < tokens.len() => {
                params.multi_pv = tokens[i + 1].parse().ok();
                i += 2;
            }
            "perft" if i + 1 < tokens.len() => {
                params.perft = tokens[i + 1].parse().ok();
                i += 2;
            }
            "infinite" => {
                params.infinite = true;
                i += 1;
            }
            "ponder" => {
                params.ponder = true;
                i += 1;
            }
            "searchmoves" => {
                i += 1;
                while i < tokens.len() && !is_go_keyword(tokens[i]) {
                    params.searchmoves.push(tokens[i].to_string());
                    i += 1;
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    params
}
