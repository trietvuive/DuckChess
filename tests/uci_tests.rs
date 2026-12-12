//! End-to-end UCI protocol, option, parser, and search-lifecycle tests.

use std::io::{self, BufReader, Cursor, Read};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use duck_chess::engine::search::{
    DEFAULT_HASH_MB, DEFAULT_MOVE_OVERHEAD_MS, MAX_HASH_MB, MAX_MOVE_OVERHEAD_MS, MAX_MULTI_PV,
    MAX_RANDOMNESS, MAX_THREADS, MIN_HASH_MB, MIN_MOVE_OVERHEAD_MS,
};
use duck_chess::uci::debug::BENCH_FENS;
use duck_chess::uci::parser::{GoParams, UciCommand, parse_command};
use duck_chess::{EvalKind, Uci, position_hash};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Color, Position};

fn run_script(uci: &mut Uci, script: &str) -> String {
    let mut out = Vec::new();
    uci.run_with_io(Cursor::new(script.as_bytes().to_vec()), &mut out);
    String::from_utf8(out).expect("utf8 output")
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Line-oriented channel reader for interactive asynchronous UCI session tests.
struct ChannelReader {
    rx: mpsc::Receiver<String>,
    buf: Vec<u8>,
    pos: usize,
}

impl ChannelReader {
    fn new() -> (mpsc::Sender<String>, Self) {
        let (tx, rx) = mpsc::channel();
        (
            tx,
            Self {
                rx,
                buf: Vec::new(),
                pos: 0,
            },
        )
    }
}

impl Read for ChannelReader {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(mut line) => {
                    if !line.ends_with('\n') {
                        line.push('\n');
                    }
                    self.buf = line.into_bytes();
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = dst.len().min(self.buf.len() - self.pos);
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Line-oriented channel writer so tests can assert outputs as they are produced in real time.
struct ChannelWriter {
    tx: mpsc::Sender<String>,
    pending: Vec<u8>,
}

impl ChannelWriter {
    fn new() -> (Self, mpsc::Receiver<String>) {
        let (tx, rx) = mpsc::channel();
        (
            Self {
                tx,
                pending: Vec::new(),
            },
            rx,
        )
    }
}

impl io::Write for ChannelWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.pending.extend_from_slice(buf);
        while let Some(idx) = self.pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=idx).collect();
            let text = String::from_utf8_lossy(&line)
                .trim_end_matches(['\r', '\n'])
                .to_string();
            let _ = self.tx.send(text);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn uci_handshake_and_defaults() {
    let mut uci = Uci::new();
    assert_eq!(uci.hash_mb(), DEFAULT_HASH_MB);
    assert_eq!(uci.move_overhead_ms(), DEFAULT_MOVE_OVERHEAD_MS);
    assert_eq!(uci.eval_kind(), EvalKind::Nnue);
    assert!(!uci.ponder());
    assert_eq!(uci.position().legal_moves().len(), 20);
    assert_eq!(uci.history(), &[position_hash(&Chess::default())]);

    let out = run_script(&mut uci, "uci\nisready\nquit\n");
    assert!(out.contains(&format!("id name DuckChess {}", env!("CARGO_PKG_VERSION"))));
    assert!(out.contains("id author DuckChess Team"));
    assert!(out.contains(&format!(
        "option name Hash type spin default {DEFAULT_HASH_MB} min {MIN_HASH_MB} max {MAX_HASH_MB}"
    )));
    assert!(out.contains("option name Clear Hash type button"));
    assert!(out.contains("option name Eval type combo default NNUE var NNUE var Material"));
    assert!(out.contains("option name OwnBook type check default true"));
    assert!(out.contains("option name BookPath type string default <empty>"));
    assert!(out.contains(&format!(
        "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min {MIN_MOVE_OVERHEAD_MS} max {MAX_MOVE_OVERHEAD_MS}"
    )));
    assert!(out.contains("option name Ponder type check default false"));
    assert!(out.contains("uciok"));
    assert!(out.contains("readyok"));
}

#[test]
fn position_history_and_error_recovery() {
    let mut uci = Uci::with_hash_mb(1);
    let out = run_script(
        &mut uci,
        "position startpos moves e2e4 e7e5\n\
         position fen invalid_fen_here moves e2e4\n\
         position startpos moves e2e4 e7e5 e1e8\n\
         quit\n",
    );

    // Invalid FEN and illegal move must emit info strings without corrupting the valid board.
    assert!(out.contains("info string invalid FEN"));
    assert!(out.contains("info string illegal or invalid move: e1e8"));
    assert_eq!(uci.position().turn(), Color::White);
    assert_eq!(uci.history().len(), 3);
    assert_eq!(uci.history()[0], position_hash(&Chess::default()));
    assert_eq!(
        *uci.history().last().unwrap(),
        position_hash(uci.position())
    );

    // ucinewgame resets board and history.
    run_script(&mut uci, "ucinewgame\nquit\n");
    assert_eq!(uci.position().legal_moves().len(), 20);
    assert_eq!(uci.history().len(), 1);
}

#[test]
fn position_accepts_complex_fen_and_epd_and_parses_uci_moves() {
    let mut uci = Uci::with_hash_mb(1);
    assert!(uci.parse_move("e2e4").is_some());
    assert!(uci.parse_move("e2e5").is_none());

    run_script(
        &mut uci,
        "position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq -\nquit\n",
    );
    assert!(uci.parse_move("e1g1").is_some());

    run_script(
        &mut uci,
        "position fen 8/P7/8/8/8/8/8/4K2k w - - 0 1\nquit\n",
    );
    assert!(uci.parse_move("a7a8q").is_some());
}

#[test]
fn setoption_clamping_and_eval_and_book() {
    let mut uci = Uci::with_hash_mb(1);
    let pgn_path = fixture("test_book.pgn");
    let script = "setoption name Hash value 0\n\
         setoption name Threads value 9999\n\
         setoption name Multi PV value 9999\n\
         setoption name Randomness value 99999\n\
         setoption name Move Overhead value 99999\n\
         setoption name Eval value Material\n\
         setoption name OwnBook value false\n\
         setoption name BookPath value nonexistent_book.pgn\n\
         quit\n";
    let out = run_script(&mut uci, script);
    assert!(out.contains("info string failed to load book"));
    assert_eq!(uci.hash_mb(), MIN_HASH_MB);
    assert_eq!(uci.threads(), MAX_THREADS);
    assert_eq!(uci.multi_pv(), MAX_MULTI_PV);
    assert_eq!(uci.randomness(), MAX_RANDOMNESS);
    assert_eq!(uci.move_overhead_ms(), MAX_MOVE_OVERHEAD_MS);
    assert_eq!(uci.eval_kind(), EvalKind::Material);
    assert!(!uci.own_book());

    // Move Overhead accepts valid values, clamps negative to min, and ignores non-numeric input.
    run_script(
        &mut uci,
        "setoption name Move Overhead value 250\n\
         setoption name Move Overhead value not_a_number\n\
         setoption name Ponder value true\n\
         setoption name Ponder value invalid_bool\n\
         quit\n",
    );
    assert_eq!(uci.move_overhead_ms(), 250);
    assert!(uci.ponder());
    run_script(
        &mut uci,
        "setoption name move_overhead value -42\n\
         setoption name Ponder value false\n\
         quit\n",
    );
    assert_eq!(uci.move_overhead_ms(), MIN_MOVE_OVERHEAD_MS);
    assert!(!uci.ponder());

    // Switch back to NNUE, enable book, and verify book probe plays a legal move immediately.
    let book_script = format!(
        "setoption name MultiPV value 1\n\
         setoption name Threads value 1\n\
         setoption name Eval value NNUE\n\
         setoption name OwnBook value true\n\
         setoption name BookPath value {}\n\
         position startpos\n\
         go depth 4\n",
        pgn_path.display()
    );
    let book_out = run_script(&mut uci, &book_script);
    assert_eq!(uci.eval_kind(), EvalKind::Nnue);
    assert!(uci.own_book());
    let bestmove_line = book_out
        .lines()
        .find(|l| l.starts_with("bestmove "))
        .expect("bestmove from book");
    let mv_str = bestmove_line.split_whitespace().nth(1).unwrap();
    assert!(uci.parse_move(mv_str).is_some());
}

#[test]
fn go_finite_depth_and_searchmoves() {
    let mut uci = Uci::with_hash_mb(1);
    let out = run_script(&mut uci, "position startpos\ngo depth 2 searchmoves e2e4\n");
    assert!(out.contains("info depth"));
    assert!(out.contains("bestmove e2e4"));
}

#[test]
fn debug_commands_display_eval_perft() {
    let mut uci = Uci::with_hash_mb(1);
    let out = run_script(
        &mut uci,
        "debug on\n\
         d\n\
         eval\n\
         perft 2\n\
         go perft 2\n\
         debug off\n\
         quit\n",
    );
    assert!(out.contains("info string debug recv: d"));
    assert!(out.contains("Fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));
    assert!(out.contains("Key: "));
    assert!(out.contains("Evaluation (NNUE):"));
    assert_eq!(out.matches("Nodes: 400").count(), 2);
}

#[test]
fn go_infinite_answers_isready_holds_bestmove_until_stop_and_queues_commands() {
    let (in_tx, chan_reader) = ChannelReader::new();
    let (chan_writer, out_rx) = ChannelWriter::new();

    let handle = std::thread::spawn(move || {
        let mut uci = Uci::with_hash_mb(1);
        uci.run_with_io(BufReader::new(chan_reader), chan_writer);
    });

    // Forced mate-in-1 position: search finishes depth 1..MAX_DEPTH almost instantly,
    // yet `go infinite` MUST hold `bestmove` until `stop` is sent.
    in_tx
        .send("position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1".to_string())
        .unwrap();
    in_tx.send("go infinite".to_string()).unwrap();

    // Send `isready` while `go infinite` is active: MUST receive `readyok` before `bestmove`.
    in_tx.send("isready".to_string()).unwrap();
    // Queue a position update while searching: MUST not be dropped!
    in_tx
        .send("position startpos moves e2e4".to_string())
        .unwrap();

    let mut saw_readyok = false;
    let mut saw_info = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        assert!(
            !line.starts_with("bestmove"),
            "go infinite must not emit bestmove before stop; got: {line}"
        );
        if line == "readyok" {
            saw_readyok = true;
        } else if line.starts_with("info depth ") {
            saw_info = true;
        }
        if saw_readyok && saw_info {
            break;
        }
    }
    assert!(saw_readyok, "expected readyok during active go infinite");
    assert!(saw_info, "expected search info before stop");

    // Now send `stop` and verify `bestmove d1d8` arrives.
    in_tx.send("stop".to_string()).unwrap();
    let mut saw_bestmove = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        if line.starts_with("bestmove ") {
            assert!(line.starts_with("bestmove d1d8"), "unexpected: {line}");
            saw_bestmove = true;
            break;
        }
    }
    assert!(saw_bestmove, "expected bestmove after stop");

    // Verify the queued `position startpos moves e2e4` took effect!
    in_tx.send("d".to_string()).unwrap();
    in_tx.send("quit".to_string()).unwrap();
    drop(in_tx);

    let mut saw_e4_fen = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        if line.contains("4P3/8/PPPP1PPP/RNBQKBNR b KQkq") {
            saw_e4_fen = true;
        }
    }
    assert!(
        saw_e4_fen,
        "queued position command during search was dropped"
    );

    handle.join().expect("uci thread exited cleanly");
}

#[test]
fn quit_during_go_infinite_exits_promptly() {
    let (in_tx, chan_reader) = ChannelReader::new();
    let (chan_writer, _out_rx) = ChannelWriter::new();

    let handle = std::thread::spawn(move || {
        let mut uci = Uci::with_hash_mb(1);
        uci.run_with_io(BufReader::new(chan_reader), chan_writer);
    });

    in_tx.send("position startpos".to_string()).unwrap();
    in_tx.send("go infinite".to_string()).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    in_tx.send("quit".to_string()).unwrap();

    // Note: intentionally keep `in_tx` alive until after join so EOF cannot mask a stuck `quit`!
    handle.join().expect("quit during search must exit cleanly");
    drop(in_tx);
}

#[test]
fn go_ponder_miss_holds_bestmove_until_stop() {
    let (in_tx, chan_reader) = ChannelReader::new();
    let (chan_writer, out_rx) = ChannelWriter::new();

    let handle = std::thread::spawn(move || {
        let mut uci = Uci::with_hash_mb(1);
        uci.run_with_io(BufReader::new(chan_reader), chan_writer);
    });

    in_tx.send("position startpos".to_string()).unwrap();
    in_tx
        .send("go ponder wtime 5000 btime 5000".to_string())
        .unwrap();

    // Wait for at least one info depth line; bestmove must not arrive before `stop`.
    let mut saw_info = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        assert!(
            !line.starts_with("bestmove"),
            "go ponder must not emit bestmove before stop/ponderhit; got: {line}"
        );
        if line.starts_with("info depth ") {
            saw_info = true;
            break;
        }
    }
    assert!(saw_info, "expected info depth during go ponder");

    // Verify engine stays responsive (`isready`) and still holds bestmove.
    in_tx.send("isready".to_string()).unwrap();
    let mut saw_readyok = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        assert!(
            !line.starts_with("bestmove"),
            "go ponder emitted bestmove prematurely: {line}"
        );
        if line == "readyok" {
            saw_readyok = true;
            break;
        }
    }
    assert!(saw_readyok, "expected readyok while pondering");

    // Ponder miss: `stop` terminates search and emits a legal bestmove promptly.
    in_tx.send("stop".to_string()).unwrap();
    let mut bestmove_line = None;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        if line.starts_with("bestmove ") {
            bestmove_line = Some(line);
            break;
        }
    }
    let bm = bestmove_line.expect("expected bestmove after stop");
    let mv_str = bm.split_whitespace().nth(1).unwrap();
    let start = Chess::default();
    assert!(
        mv_str
            .parse::<shakmaty::uci::UciMove>()
            .ok()
            .and_then(|u| u.to_move(&start).ok())
            .is_some(),
        "ponder miss returned illegal move: {bm}"
    );

    in_tx.send("quit".to_string()).unwrap();
    handle.join().expect("uci thread exited cleanly");
    drop(in_tx);
}

#[test]
fn go_ponder_seamless_ponderhit_activates_clock_and_finishes_automatically() {
    let (in_tx, chan_reader) = ChannelReader::new();
    let (chan_writer, out_rx) = ChannelWriter::new();

    let handle = std::thread::spawn(move || {
        let mut uci = Uci::with_hash_mb(1);
        uci.run_with_io(BufReader::new(chan_reader), chan_writer);
    });

    // wtime=400ms (with 25ms Move Overhead -> hard limit ~19ms once hit).
    in_tx.send("position startpos".to_string()).unwrap();
    in_tx
        .send("go ponder wtime 400 btime 400".to_string())
        .unwrap();

    // Wait for search to produce depth info while pondering.
    let mut saw_info = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        assert!(
            !line.starts_with("bestmove"),
            "go ponder emitted bestmove before ponderhit: {line}"
        );
        if line.starts_with("info depth ") {
            saw_info = true;
            break;
        }
    }
    assert!(saw_info, "expected info depth while pondering");

    // Wait well past the 12ms post-hit hard limit to verify time limits stay suspended while pondering.
    let deadline = std::time::Instant::now() + Duration::from_millis(60);
    while let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) {
        if let Ok(line) = out_rx.recv_timeout(rem) {
            assert!(
                !line.starts_with("bestmove"),
                "time limit fired before ponderhit: {line}"
            );
        }
    }

    // Send `ponderhit` WITHOUT `stop`: search must activate its clock and emit bestmove automatically.
    in_tx.send("ponderhit".to_string()).unwrap();
    let mut bestmove_line = None;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        if line.starts_with("bestmove ") {
            bestmove_line = Some(line);
            break;
        }
    }
    let bm = bestmove_line.expect("expected automatic bestmove after ponderhit");
    let mv_str = bm.split_whitespace().nth(1).unwrap();
    let start = Chess::default();
    assert!(
        mv_str
            .parse::<shakmaty::uci::UciMove>()
            .ok()
            .and_then(|u| u.to_move(&start).ok())
            .is_some(),
        "seamless ponderhit returned illegal move: {bm}"
    );

    in_tx.send("quit".to_string()).unwrap();
    handle.join().expect("uci thread exited cleanly");
    drop(in_tx);
}

#[test]
fn go_ponder_early_finish_holds_bestmove_until_ponderhit() {
    let (in_tx, chan_reader) = ChannelReader::new();
    let (chan_writer, out_rx) = ChannelWriter::new();

    let handle = std::thread::spawn(move || {
        let mut uci = Uci::with_hash_mb(1);
        uci.run_with_io(BufReader::new(chan_reader), chan_writer);
    });

    in_tx.send("position startpos".to_string()).unwrap();
    in_tx.send("go ponder depth 2".to_string()).unwrap();

    // Wait for depth 2 to complete, then probe `isready` to ensure bestmove is held.
    let mut saw_depth_2 = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        assert!(
            !line.starts_with("bestmove"),
            "go ponder depth 2 emitted bestmove before ponderhit: {line}"
        );
        if line.starts_with("info depth 2 ") {
            saw_depth_2 = true;
            break;
        }
    }
    assert!(saw_depth_2, "expected depth 2 info");

    // Allow the depth-2 search thread to send SearchDone and confirm bestmove stays buffered.
    std::thread::sleep(Duration::from_millis(30));
    in_tx.send("isready".to_string()).unwrap();
    let mut saw_readyok = false;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        assert!(
            !line.starts_with("bestmove"),
            "buffered early-finish bestmove leaked before ponderhit: {line}"
        );
        if line == "readyok" {
            saw_readyok = true;
            break;
        }
    }
    assert!(saw_readyok, "expected readyok while holding bestmove");

    // Sending `ponderhit` must release the buffered bestmove immediately.
    let hit_at = std::time::Instant::now();
    in_tx.send("ponderhit".to_string()).unwrap();
    let mut bestmove_line = None;
    while let Ok(line) = out_rx.recv_timeout(Duration::from_secs(5)) {
        if line.starts_with("bestmove ") {
            bestmove_line = Some(line);
            break;
        }
    }
    let bm = bestmove_line.expect("expected immediate bestmove after ponderhit");
    assert!(
        hit_at.elapsed() < Duration::from_millis(500),
        "buffered bestmove took too long after ponderhit: {:?}",
        hit_at.elapsed()
    );
    let mv_str = bm.split_whitespace().nth(1).unwrap();
    let start = Chess::default();
    assert!(
        mv_str
            .parse::<shakmaty::uci::UciMove>()
            .ok()
            .and_then(|u| u.to_move(&start).ok())
            .is_some(),
        "early-finish ponderhit returned illegal move: {bm}"
    );

    in_tx.send("quit".to_string()).unwrap();
    handle.join().expect("uci thread exited cleanly");
    drop(in_tx);
}

#[test]
fn quit_during_go_ponder_exits_promptly() {
    let (in_tx, chan_reader) = ChannelReader::new();
    let (chan_writer, _out_rx) = ChannelWriter::new();

    let handle = std::thread::spawn(move || {
        let mut uci = Uci::with_hash_mb(1);
        uci.run_with_io(BufReader::new(chan_reader), chan_writer);
    });

    in_tx.send("position startpos".to_string()).unwrap();
    in_tx
        .send("go ponder wtime 5000 btime 5000".to_string())
        .unwrap();
    std::thread::sleep(Duration::from_millis(20));
    in_tx.send("quit".to_string()).unwrap();

    // Keep `in_tx` alive until after join so EOF cannot mask a stuck `quit`.
    handle
        .join()
        .expect("quit during go ponder must exit cleanly");
    drop(in_tx);
}

#[test]
fn parser_edge_cases() {
    // setoption preserves spaces and literal "name"/"value" tokens inside the value.
    assert_eq!(
        parse_command("setoption name BookPath value C:\\My  Books\\name value.pgn"),
        Some(UciCommand::SetOption {
            name: "BookPath".to_string(),
            value: Some("C:\\My  Books\\name value.pgn".to_string()),
        })
    );

    // Negative times clamp to 0 ms; searchmoves stops at the next go keyword.
    assert_eq!(
        parse_command("go wtime -50 btime 1200 searchmoves e2e4 d2d4 depth 6 multipv 3 ponder"),
        Some(UciCommand::Go(GoParams {
            depth: Some(6),
            wtime: Some(Duration::from_millis(0)),
            btime: Some(Duration::from_millis(1200)),
            ponder: true,
            multi_pv: Some(3),
            searchmoves: vec!["e2e4".to_string(), "d2d4".to_string()],
            ..GoParams::default()
        }))
    );

    assert_eq!(parse_command("debug on"), Some(UciCommand::Debug(true)));
    assert_eq!(parse_command("debug off"), Some(UciCommand::Debug(false)));
    assert_eq!(parse_command("bench"), Some(UciCommand::Bench(None)));
    assert_eq!(parse_command("bench 8"), Some(UciCommand::Bench(Some(8))));
    assert_eq!(parse_command("bench 0"), Some(UciCommand::Bench(None)));
    assert_eq!(parse_command("   "), None);
}

#[test]
fn setoption_case_insensitive_and_clear_hash() {
    assert_eq!(
        parse_command("setoption NAME Hash VALUE 8"),
        Some(UciCommand::SetOption {
            name: "Hash".to_string(),
            value: Some("8".to_string()),
        })
    );
    assert_eq!(
        parse_command("setoption Name Move Overhead Value 15"),
        Some(UciCommand::SetOption {
            name: "Move Overhead".to_string(),
            value: Some("15".to_string()),
        })
    );
    assert_eq!(
        parse_command("setoption NAME Clear Hash"),
        Some(UciCommand::SetOption {
            name: "Clear Hash".to_string(),
            value: None,
        })
    );

    let mut uci = Uci::with_hash_mb(1);
    let out1 = run_script(
        &mut uci,
        "setoption NAME Hash VALUE 2\n\
         setoption Name Move Overhead Value 12\n\
         position startpos\n\
         go depth 2\n",
    );
    assert_eq!(uci.hash_mb(), 2);
    assert_eq!(uci.move_overhead_ms(), 12);
    assert_eq!(out1.matches("bestmove ").count(), 1);

    let out2 = run_script(
        &mut uci,
        "setoption name Clear Hash\n\
         setoption NAME Clear Hash\n\
         go depth 2\n",
    );
    assert_eq!(out2.matches("bestmove ").count(), 1);
}

#[test]
fn bench_fens_valid_and_uci_bench_deterministic() {
    for (idx, fen_str) in BENCH_FENS.iter().enumerate() {
        let board = fen_str
            .parse::<Fen>()
            .unwrap_or_else(|e| panic!("bench FEN #{idx} failed to parse: {e}"))
            .into_position::<Chess>(CastlingMode::Standard)
            .unwrap_or_else(|e| panic!("bench FEN #{idx} is illegal: {e}"));
        assert!(
            !board.is_game_over(),
            "bench FEN #{idx} must not be terminal: {fen_str}"
        );
    }

    let mut uci = Uci::with_hash_mb(4);
    let out1 = run_script(&mut uci, "bench 3\nquit\n");
    let out2 = run_script(&mut uci, "bench 3\nquit\n");

    let parse_summary = |out: &str| -> (u64, u64) {
        let last = out.lines().last().expect("bench summary line");
        let tokens: Vec<&str> = last.split_whitespace().collect();
        assert_eq!(
            tokens.len(),
            4,
            "expected '<nodes> nodes <nps> nps', got: {last}"
        );
        assert_eq!(tokens[1], "nodes");
        assert_eq!(tokens[3], "nps");
        let nodes = tokens[0].parse::<u64>().expect("numeric nodes");
        let nps = tokens[2].parse::<u64>().expect("numeric nps");
        (nodes, nps)
    };

    let (nodes1, _nps1) = parse_summary(&out1);
    let (nodes2, _nps2) = parse_summary(&out2);
    assert!(nodes1 > 0, "bench must search at least 1 node");
    assert_eq!(
        nodes1, nodes2,
        "bench node count must be deterministic across runs"
    );
    // bench must not mutate the active UCI session's Hash configuration.
    assert_eq!(uci.hash_mb(), 4);
}
