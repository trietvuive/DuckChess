//! Universal Chess Interface (UCI) protocol handler.

pub mod debug;
pub mod parser;
pub mod position;

use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use shakmaty::{CastlingMode, Chess, Move};

use crate::engine::book::OpeningBook;
use crate::engine::eval::EvalKind;
use crate::engine::position_hash;
use crate::engine::search::{
    DEFAULT_HASH_MB, DEFAULT_MOVE_OVERHEAD_MS, MAX_HASH_MB, MAX_MOVE_OVERHEAD_MS, MAX_MULTI_PV,
    MAX_RANDOMNESS, MAX_THREADS, MIN_HASH_MB, MIN_MOVE_OVERHEAD_MS, PonderControl, SearchLimits,
    SearchResult, Searcher,
};

use parser::{GoParams, UciCommand, parse_command};
use position::{build_position, parse_uci_move};

enum LoopEvent {
    Line(String),
    Eof,
    SearchInfo(String),
    SearchDone(SearchResult),
}

/// Stateful UCI protocol driver managing board, game history, opening book, and search.
pub struct Uci {
    board: Chess,
    history: Vec<u64>,
    searcher: Searcher,
    book: Option<OpeningBook>,
    own_book: bool,
    ponder: bool,
    debug_mode: bool,
    configured_multi_pv: usize,
}

impl Uci {
    /// Creates a new UCI session with default settings (`DEFAULT_HASH_MB` transposition table).
    #[must_use]
    pub fn new() -> Self {
        Self::from_searcher(Searcher::new())
    }

    /// Creates a new UCI session with a custom transposition table size in megabytes.
    #[must_use]
    pub fn with_hash_mb(size_mb: usize) -> Self {
        Self::from_searcher(Searcher::with_hash_mb(size_mb))
    }

    fn from_searcher(searcher: Searcher) -> Self {
        let board = Chess::default();
        let history = vec![position_hash(&board)];
        let configured_multi_pv = searcher.multi_pv();
        Self {
            board,
            history,
            searcher,
            book: None,
            own_book: true,
            ponder: false,
            debug_mode: false,
            configured_multi_pv,
        }
    }

    /// Current board position.
    #[must_use]
    pub const fn position(&self) -> &Chess {
        &self.board
    }

    /// Zobrist hash history from the starting position of the current `position` command
    /// through the current position.
    #[must_use]
    pub fn history(&self) -> &[u64] {
        &self.history
    }

    /// Active evaluation backend (UCI option `Eval`).
    #[must_use]
    pub fn eval_kind(&self) -> EvalKind {
        self.searcher.eval_kind()
    }

    /// Current transposition table size in MB (UCI option `Hash`).
    #[must_use]
    pub fn hash_mb(&self) -> usize {
        self.searcher.hash_mb()
    }

    /// Configured `MultiPV` option value.
    #[must_use]
    pub const fn multi_pv(&self) -> usize {
        self.configured_multi_pv
    }

    /// Configured `Threads` option value.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.searcher.threads()
    }

    /// Configured `Randomness` option value.
    #[must_use]
    pub fn randomness(&self) -> u32 {
        self.searcher.randomness()
    }

    /// Configured `Move Overhead` option value in milliseconds.
    #[must_use]
    pub fn move_overhead_ms(&self) -> u64 {
        self.searcher.move_overhead_ms()
    }

    /// Whether the opening book is enabled (`OwnBook`).
    #[must_use]
    pub const fn own_book(&self) -> bool {
        self.own_book
    }

    /// Whether UCI pondering is enabled (`Ponder`).
    #[must_use]
    pub const fn ponder(&self) -> bool {
        self.ponder
    }

    /// Parses a UCI move string against the current board position.
    #[must_use]
    pub fn parse_move(&self, move_str: &str) -> Option<Move> {
        parse_uci_move(&self.board, move_str)
    }

    /// Runs the UCI loop attached to standard input and standard output.
    pub fn run(&mut self) {
        let reader = BufReader::new(io::stdin());
        let stdout = io::stdout();
        self.run_with_io(reader, stdout);
    }

    /// Runs the UCI loop using arbitrary `BufRead` input and `Write` output streams.
    pub fn run_with_io<R: BufRead + Send + 'static, W: Write>(&mut self, reader: R, mut writer: W) {
        let (event_tx, event_rx) = mpsc::channel::<LoopEvent>();
        let input_tx = event_tx.clone();

        std::thread::spawn(move || {
            for line in reader.lines() {
                match line {
                    Ok(text) => {
                        if input_tx.send(LoopEvent::Line(text)).is_err() {
                            return;
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = input_tx.send(LoopEvent::Eof);
        });

        let mut pending: VecDeque<String> = VecDeque::new();
        let mut eof = false;

        loop {
            let line = if let Some(queued) = pending.pop_front() {
                queued
            } else {
                if eof {
                    break;
                }
                match event_rx.recv() {
                    Ok(LoopEvent::Line(text)) => text,
                    Ok(LoopEvent::Eof) | Err(_) => break,
                    Ok(LoopEvent::SearchInfo(_) | LoopEvent::SearchDone(_)) => continue,
                }
            };

            let should_quit = match self.process_line(
                &line,
                &event_tx,
                &event_rx,
                &mut pending,
                &mut eof,
                &mut writer,
            ) {
                Ok(quit) => quit,
                Err(_) => break,
            };

            if writer.flush().is_err() || should_quit {
                break;
            }
        }
    }

    fn process_line<W: Write>(
        &mut self,
        line: &str,
        event_tx: &mpsc::Sender<LoopEvent>,
        event_rx: &mpsc::Receiver<LoopEvent>,
        pending: &mut VecDeque<String>,
        eof: &mut bool,
        writer: &mut W,
    ) -> io::Result<bool> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }

        if self.debug_mode {
            writeln!(writer, "info string debug recv: {trimmed}")?;
        }

        let Some(cmd) = parse_command(trimmed) else {
            return Ok(false);
        };

        match cmd {
            UciCommand::Uci => self.cmd_uci(writer)?,
            UciCommand::Debug(enabled) => {
                self.debug_mode = enabled;
            }
            UciCommand::IsReady => {
                writeln!(writer, "readyok")?;
            }
            UciCommand::SetOption { name, value } => {
                self.apply_setoption(&name, value.as_deref(), writer)?;
            }
            UciCommand::UciNewGame => {
                self.board = Chess::default();
                self.history = vec![position_hash(&self.board)];
                self.searcher.clear();
            }
            UciCommand::Position {
                startpos,
                fen,
                moves,
            } => match build_position(startpos, fen.as_deref(), &moves) {
                Ok((board, history)) => {
                    self.board = board;
                    self.history = history;
                }
                Err(err) => {
                    writeln!(writer, "info string {err}")?;
                }
            },
            UciCommand::Go(params) => {
                if let Some(depth) = params.perft {
                    debug::cmd_perft(&self.board, depth, writer)?;
                } else {
                    return self.do_go(params, event_tx, event_rx, pending, eof, writer);
                }
            }
            UciCommand::Stop | UciCommand::PonderHit => {}
            UciCommand::Quit => return Ok(true),
            UciCommand::Display => debug::cmd_display(&self.board, writer)?,
            UciCommand::Eval => debug::cmd_eval(&self.searcher, &self.board, writer)?,
            UciCommand::Perft(depth) => debug::cmd_perft(&self.board, depth, writer)?,
            UciCommand::Bench(depth) => {
                debug::cmd_bench(depth.unwrap_or(debug::DEFAULT_BENCH_DEPTH), writer)?;
            }
        }

        Ok(false)
    }

    fn cmd_uci<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        writeln!(writer, "id name DuckChess {}", env!("CARGO_PKG_VERSION"))?;
        writeln!(writer, "id author DuckChess Team")?;
        writeln!(writer)?;
        writeln!(
            writer,
            "option name Hash type spin default {DEFAULT_HASH_MB} min {MIN_HASH_MB} max {MAX_HASH_MB}"
        )?;
        writeln!(writer, "option name Clear Hash type button")?;
        writeln!(
            writer,
            "option name Threads type spin default 1 min 1 max {MAX_THREADS}"
        )?;
        writeln!(
            writer,
            "option name MultiPV type spin default 1 min 1 max {MAX_MULTI_PV}"
        )?;
        write!(
            writer,
            "option name Eval type combo default {}",
            EvalKind::default().as_uci_str()
        )?;
        for kind in EvalKind::ALL {
            write!(writer, " var {}", kind.as_uci_str())?;
        }
        writeln!(writer)?;
        writeln!(writer, "option name OwnBook type check default true")?;
        writeln!(writer, "option name BookPath type string default <empty>")?;
        writeln!(
            writer,
            "option name Randomness type spin default 0 min 0 max {MAX_RANDOMNESS}"
        )?;
        writeln!(
            writer,
            "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min {MIN_MOVE_OVERHEAD_MS} max {MAX_MOVE_OVERHEAD_MS}"
        )?;
        writeln!(writer, "option name Ponder type check default false")?;
        writeln!(writer, "uciok")
    }

    fn apply_setoption<W: Write>(
        &mut self,
        name: &str,
        value: Option<&str>,
        writer: &mut W,
    ) -> io::Result<()> {
        let opt = name.to_ascii_lowercase().replace([' ', '_'], "");
        let val = value.unwrap_or("").trim();

        match opt.as_str() {
            "hash" => {
                if let Ok(mb) = val.parse::<usize>() {
                    self.searcher
                        .set_hash_mb(mb.clamp(MIN_HASH_MB, MAX_HASH_MB));
                }
            }
            "threads" => {
                if let Ok(n) = val.parse::<usize>() {
                    self.searcher.set_threads(n.clamp(1, MAX_THREADS));
                }
            }
            "multipv" => {
                if let Ok(n) = val.parse::<usize>() {
                    let clamped = n.clamp(1, MAX_MULTI_PV);
                    self.configured_multi_pv = clamped;
                    self.searcher.set_multi_pv(clamped);
                }
            }
            "eval" => {
                if let Some(kind) = EvalKind::parse_uci(val) {
                    self.searcher.set_eval_kind(kind);
                }
            }
            "ownbook" => {
                if val.eq_ignore_ascii_case("true") || val == "1" {
                    self.own_book = true;
                } else if val.eq_ignore_ascii_case("false") || val == "0" {
                    self.own_book = false;
                }
            }
            "bookpath" => {
                if val.is_empty() || val.eq_ignore_ascii_case("<empty>") {
                    self.book = None;
                } else {
                    match OpeningBook::load(val) {
                        Ok(book) => {
                            let count = book.len();
                            self.book = Some(book);
                            if self.debug_mode {
                                writeln!(
                                    writer,
                                    "info string loaded opening book: {count} positions"
                                )?;
                            }
                        }
                        Err(err) => {
                            writeln!(writer, "info string failed to load book '{val}': {err}")?;
                        }
                    }
                }
            }
            "randomness" => {
                if let Ok(cp) = val.parse::<u32>() {
                    self.searcher.set_randomness(cp.min(MAX_RANDOMNESS));
                }
            }
            "moveoverhead" => {
                if let Ok(ms) = val.parse::<i64>() {
                    let non_neg = u64::try_from(ms.max(0)).unwrap_or(0);
                    self.searcher.set_move_overhead_ms(non_neg);
                }
            }
            "ponder" => {
                if val.eq_ignore_ascii_case("true") || val == "1" {
                    self.ponder = true;
                } else if val.eq_ignore_ascii_case("false") || val == "0" {
                    self.ponder = false;
                }
            }
            "clearhash" => {
                self.searcher.clear();
            }
            _ => {}
        }

        Ok(())
    }

    fn build_search_limits(&self, params: &GoParams) -> SearchLimits {
        let searchmoves = params
            .searchmoves
            .iter()
            .filter_map(|s| parse_uci_move(&self.board, s))
            .collect();

        SearchLimits {
            depth: params.depth,
            nodes: params.nodes,
            movetime: params.movetime,
            wtime: params.wtime,
            btime: params.btime,
            winc: params.winc,
            binc: params.binc,
            movestogo: params.movestogo,
            mate: params.mate,
            infinite: params.infinite,
            searchmoves,
        }
    }

    fn do_go<W: Write>(
        &mut self,
        params: GoParams,
        event_tx: &mpsc::Sender<LoopEvent>,
        event_rx: &mpsc::Receiver<LoopEvent>,
        pending: &mut VecDeque<String>,
        eof: &mut bool,
        writer: &mut W,
    ) -> io::Result<bool> {
        let effective_multi_pv = params
            .multi_pv
            .map_or(self.configured_multi_pv, |n| n.clamp(1, MAX_MULTI_PV));

        // Probe opening book for normal, non-analysis searches when enabled.
        if self.own_book
            && !params.infinite
            && !params.ponder
            && params.searchmoves.is_empty()
            && effective_multi_pv == 1
            && let Some(ref book) = self.book
            && let Some(mv) = book.probe(&self.board)
        {
            writeln!(writer, "bestmove {}", mv.to_uci(CastlingMode::Standard))?;
            writer.flush()?;
            return Ok(false);
        }

        let limits = self.build_search_limits(&params);
        let stop = Arc::new(AtomicBool::new(false));
        let ponder_control = params.ponder.then(|| Arc::new(PonderControl::new()));
        let mut hold_bestmove = params.infinite || params.ponder;
        let mut should_quit = false;

        self.searcher.set_multi_pv(effective_multi_pv);

        let board = self.board.clone();
        let history = self.history.as_slice();
        let searcher = &mut self.searcher;
        let debug_mode = &mut self.debug_mode;

        let search_result: io::Result<Option<SearchResult>> = std::thread::scope(|scope| {
            let search_tx = event_tx.clone();
            let worker_stop = Arc::clone(&stop);
            let worker_ponder = ponder_control.clone();
            let search_handle = scope.spawn(move || {
                let result = searcher.search_with_ponder(
                    &board,
                    history,
                    &limits,
                    worker_stop,
                    worker_ponder,
                    |info| {
                        let _ = search_tx.send(LoopEvent::SearchInfo(info.to_uci_string()));
                    },
                );
                let _ = search_tx.send(LoopEvent::SearchDone(result));
            });

            let mut completed: Option<SearchResult> = None;
            let mut io_err: Option<io::Error> = None;

            while completed.is_none() || hold_bestmove {
                match event_rx.recv() {
                    Ok(LoopEvent::SearchInfo(info_line)) => {
                        if io_err.is_none()
                            && let Err(err) =
                                writeln!(writer, "{info_line}").and_then(|()| writer.flush())
                        {
                            io_err = Some(err);
                            hold_bestmove = false;
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                    Ok(LoopEvent::SearchDone(res)) => {
                        completed = Some(res);
                    }
                    Ok(LoopEvent::Line(raw)) => {
                        let trimmed = raw.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if *debug_mode && io_err.is_none() {
                            let _ = writeln!(writer, "info string debug recv: {trimmed}");
                        }
                        match parse_command(trimmed) {
                            Some(UciCommand::Stop) => {
                                hold_bestmove = false;
                                stop.store(true, Ordering::Relaxed);
                            }
                            Some(UciCommand::PonderHit) => {
                                if let Some(ref ctrl) = ponder_control {
                                    ctrl.hit();
                                    hold_bestmove = params.infinite;
                                }
                            }
                            Some(UciCommand::Quit) => {
                                should_quit = true;
                                hold_bestmove = false;
                                stop.store(true, Ordering::Relaxed);
                            }
                            Some(UciCommand::IsReady) => {
                                if io_err.is_none()
                                    && let Err(err) =
                                        writeln!(writer, "readyok").and_then(|()| writer.flush())
                                {
                                    io_err = Some(err);
                                    hold_bestmove = false;
                                    stop.store(true, Ordering::Relaxed);
                                }
                            }
                            Some(UciCommand::Debug(on)) => {
                                *debug_mode = on;
                            }
                            None => {}
                            Some(_) => {
                                pending.push_back(raw);
                            }
                        }
                    }
                    Ok(LoopEvent::Eof) => {
                        *eof = true;
                        if hold_bestmove {
                            hold_bestmove = false;
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                    Err(_) => {
                        hold_bestmove = false;
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }

            let _ = search_handle.join();
            match io_err {
                Some(err) => Err(err),
                None => Ok(completed),
            }
        });

        self.searcher.set_multi_pv(self.configured_multi_pv);

        let result = search_result?.unwrap_or_default();
        if should_quit {
            let _ = write_bestmove(writer, &result).and_then(|()| writer.flush());
        } else {
            write_bestmove(writer, &result)?;
            writer.flush()?;
        }

        Ok(should_quit)
    }
}

fn write_bestmove<W: Write>(writer: &mut W, result: &SearchResult) -> io::Result<()> {
    match (&result.best_move, &result.ponder_move) {
        (Some(mv), Some(ponder)) => writeln!(
            writer,
            "bestmove {} ponder {}",
            mv.to_uci(CastlingMode::Standard),
            ponder.to_uci(CastlingMode::Standard)
        ),
        (Some(mv), None) => writeln!(writer, "bestmove {}", mv.to_uci(CastlingMode::Standard)),
        (None, _) => writeln!(writer, "bestmove 0000"),
    }
}

impl Default for Uci {
    fn default() -> Self {
        Self::new()
    }
}
