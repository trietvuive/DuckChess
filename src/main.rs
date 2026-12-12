use std::io;
use std::process::ExitCode;

use duck_chess::Uci;
use duck_chess::uci::debug::{DEFAULT_BENCH_DEPTH, cmd_bench};

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    if let Some(cmd) = args.next()
        && cmd.eq_ignore_ascii_case("bench")
    {
        let depth = match args.next() {
            Some(raw) => match raw.parse::<u32>() {
                Ok(d) if d > 0 => d,
                _ => {
                    eprintln!("Invalid bench depth '{raw}': expected a positive integer");
                    return ExitCode::from(2);
                }
            },
            None => DEFAULT_BENCH_DEPTH,
        };

        let mut stdout = io::stdout().lock();
        if let Err(err) = cmd_bench(depth, &mut stdout) {
            eprintln!("bench failed: {err}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    let mut uci = Uci::new();
    uci.run();
    ExitCode::SUCCESS
}
