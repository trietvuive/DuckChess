//! End-to-end UCI protocol, option, parser, and search-lifecycle tests.

use std::io::{self, BufReader, Cursor, Read};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use duck_chess::engine::search::{
    DEFAULT_HASH_MB, DEFAULT_MOVE_OVERHEAD_MS, MAX_HASH_MB, MAX_MOVE_OVERHEAD_MS, MAX_MULTI_PV,
    MAX_RANDOMNESS, MAX_THREADS, MIN_HASH_MB, MIN_MOVE_OVERHEAD_MS,
};
use duck_chess::uci::parser::{GoParams, UciCommand, parse_command};
use duck_chess::{EvalKind, Uci, position_hash};
use shakmaty::{Chess, Color, Position};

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
    assert_eq!(uci.position().legal_moves().len(), 20);
    assert_eq!(uci.history(), &[position_hash(&Chess::default())]);

    let out = run_script(&mut uci, "uci\nisready\nquit\n");
    assert!(out.contains(&format!("id name DuckChess {}", env!("CARGO_PKG_VERSION"))));
    assert!(out.contains("id author DuckChess Team"));
    assert!(out.contains(&format!(
        "option name Hash type spin default {DEFAULT_HASH_MB} min {MIN_HASH_MB} max {MAX_HASH_MB}"
    )));
    assert!(out.contains("option name Eval type combo default NNUE var NNUE var Material"));
    assert!(out.contains("option name OwnBook type check default true"));
    assert!(out.contains("option name BookPath type string default <empty>"));
    assert!(out.contains(&format!(
        "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min {MIN_MOVE_OVERHEAD_MS} max {MAX_MOVE_OVERHEAD_MS}"
    )));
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
         quit\n",
    );
    assert_eq!(uci.move_overhead_ms(), 250);
    run_script(&mut uci, "setoption name move_overhead value -42\nquit\n");
    assert_eq!(uci.move_overhead_ms(), MIN_MOVE_OVERHEAD_MS);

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
    assert_eq!(parse_command("   "), None);
}
