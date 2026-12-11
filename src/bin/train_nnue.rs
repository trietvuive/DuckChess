//! NNUE training binary using `bullet_lib` v1.0.
//!
//! Requires a GPU backend feature (`train-cuda`, `train-rocm`, or `train-metal`):
//!
//! ```bash
//! cargo run --bin train_nnue --features train-cuda --release -- \
//!     --data data/ \
//!     --superbatches 400 \
//!     --lr 0.001 \
//!     --wdl-start 0.25 \
//!     --wdl-end 0.50
//! ```
//!
//! Building with `--features train` alone enables `bullet_lib`'s mock GPU
//! backend (for typechecking, clippy, and `--plot` without GPU SDKs).
//!
//! `--data` accepts a single `.binpack` file or a directory (loads all
//! `.binpack` files in it). Defaults to `data/`.
//!
//! Copy the resulting `quantised.bin` to `src/engine/eval/nnue/net.bin`.
//! Pass `--plot <log.txt>` to chart an existing training log.

use std::path::Path;
use std::process;

use bullet_lib::{
    game::{
        formats::sfbinpack::{
            TrainingDataEntry,
            chess::{r#move::MoveType, piecetype::PieceType},
        },
        inputs::Chess768,
    },
    nn::optimiser::AdamW,
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader},
};
use duck_chess::engine::eval::nnue::{EVAL_SCALE, HIDDEN_SIZE, INPUT_SIZE, QA, QB};

enum Command {
    Help,
    Plot(String),
    Train(TrainConfig),
}

struct TrainConfig {
    data: String,
    superbatches: usize,
    batches_per_sb: usize,
    initial_lr: f32,
    final_lr: Option<f32>,
    wdl_start: f32,
    wdl_end: f32,
    save_rate: usize,
    threads: usize,
    buffer_mb: usize,
    output_dir: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            data: "data".to_string(),
            superbatches: 400,
            // 6104 * 16,384 = 100,007,936 (~100M positions per superbatch)
            batches_per_sb: 6104,
            initial_lr: 0.001,
            final_lr: None,
            wdl_start: 0.25,
            wdl_end: 0.50,
            save_rate: 20,
            threads: 4,
            buffer_mb: 1024,
            output_dir: "checkpoints".to_string(),
        }
    }
}

fn has_gpu_backend() -> bool {
    cfg!(any(
        feature = "train-cuda",
        feature = "train-rocm",
        feature = "train-metal"
    ))
}

fn print_usage() {
    println!("Usage:");
    println!("  train_nnue [OPTIONS]");
    println!("  train_nnue --plot <log.txt>");
    println!();
    println!("Options:");
    println!("  --data <path>            .binpack file or directory (default: data)");
    println!("  --superbatches <n>       number of superbatches (default: 400)");
    println!("  --batches-per-sb <n>     batches per superbatch (default: 6104, ~100M pos/sb)");
    println!("  --lr <f32>               initial learning rate (default: 0.001)");
    println!("  --final-lr <f32>         final cosine-decay LR (default: 0.01 * --lr)");
    println!("  --wdl <f32>              constant WDL target proportion in [0, 1]");
    println!("  --wdl-start <f32>        linear WDL schedule start in [0, 1] (default: 0.25)");
    println!("  --wdl-end <f32>          linear WDL schedule end in [0, 1] (default: 0.50)");
    println!("  --save-rate <n>          checkpoint interval in superbatches (default: 20)");
    println!("  --threads <n>            dataloader worker threads (default: 4)");
    println!("  --buffer-mb <n>          shuffle buffer size in MiB (default: 1024)");
    println!("  --output <dir>           checkpoint output directory (default: checkpoints)");
    println!("  --plot <log.txt>         chart loss from an existing training log");
    println!("  -h, --help               show this help");
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    let mut cfg = TrainConfig::default();
    let mut plot_path: Option<String> = None;
    let mut i = 1;

    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (arg, None),
        };

        match flag {
            "-h" | "--help" => return Ok(Command::Help),
            "--plot" => {
                plot_path = Some(take_value(args, &mut i, flag, inline_val)?);
            }
            "--data" => {
                cfg.data = take_value(args, &mut i, flag, inline_val)?;
            }
            "--superbatches" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.superbatches = parse_positive_usize(&raw, flag)?;
            }
            "--batches-per-sb" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.batches_per_sb = parse_positive_usize(&raw, flag)?;
            }
            "--lr" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.initial_lr = parse_positive_f32(&raw, flag)?;
            }
            "--final-lr" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.final_lr = Some(parse_positive_f32(&raw, flag)?);
            }
            "--wdl" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                let val = parse_unit_f32(&raw, flag)?;
                cfg.wdl_start = val;
                cfg.wdl_end = val;
            }
            "--wdl-start" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.wdl_start = parse_unit_f32(&raw, flag)?;
            }
            "--wdl-end" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.wdl_end = parse_unit_f32(&raw, flag)?;
            }
            "--save-rate" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.save_rate = parse_positive_usize(&raw, flag)?;
            }
            "--threads" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.threads = parse_positive_usize(&raw, flag)?;
            }
            "--buffer-mb" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.buffer_mb = parse_positive_usize(&raw, flag)?;
            }
            "--output" => {
                cfg.output_dir = take_value(args, &mut i, flag, inline_val)?;
            }
            other => {
                return Err(format!("unknown argument: '{other}'"));
            }
        }
        i += 1;
    }

    if let Some(path) = plot_path {
        Ok(Command::Plot(path))
    } else {
        Ok(Command::Train(cfg))
    }
}

fn take_value(
    args: &[String],
    i: &mut usize,
    flag: &str,
    inline_val: Option<&str>,
) -> Result<String, String> {
    if let Some(val) = inline_val {
        return Ok(val.to_string());
    }
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let val: usize = raw
        .parse()
        .map_err(|_| format!("invalid integer for {flag}: '{raw}'"))?;
    if val == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(val)
}

fn parse_positive_f32(raw: &str, flag: &str) -> Result<f32, String> {
    let val: f32 = raw
        .parse()
        .map_err(|_| format!("invalid value for {flag}: '{raw}'"))?;
    if !(val.is_finite() && val > 0.0) {
        return Err(format!("{flag} must be a finite positive number"));
    }
    Ok(val)
}

fn parse_unit_f32(raw: &str, flag: &str) -> Result<f32, String> {
    let val: f32 = raw
        .parse()
        .map_err(|_| format!("invalid value for {flag}: '{raw}'"))?;
    if !(0.0..=1.0).contains(&val) {
        return Err(format!("{flag} must be in [0.0, 1.0]"));
    }
    Ok(val)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            eprintln!();
            print_usage();
            process::exit(1);
        }
    };

    match cmd {
        Command::Help => print_usage(),
        Command::Plot(path) => plot_log(&path),
        Command::Train(cfg) => run_training(&cfg),
    }
}

fn run_training(cfg: &TrainConfig) {
    if !has_gpu_backend() {
        eprintln!("Error: train_nnue was built with bullet_lib's mock GPU backend.");
        eprintln!("bullet_lib v1.0 requires a GPU backend for training. Rebuild with one of:");
        eprintln!("  --features train-cuda   (NVIDIA CUDA; requires CUDA_PATH)");
        eprintln!("  --features train-rocm   (AMD ROCm/HIP; requires HIP_PATH)");
        eprintln!("  --features train-metal  (Apple Silicon Metal)");
        process::exit(1);
    }

    let final_lr = cfg.final_lr.unwrap_or(cfg.initial_lr * 0.01);

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB),
            SavedFormat::id("l1b")
                .round()
                .quantise::<i32>(i32::from(QA) * i32::from(QB)),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            let l0 = builder.new_affine("l0", INPUT_SIZE, HIDDEN_SIZE);
            let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, 1);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden)
        });

    let schedule = TrainingSchedule {
        net_id: "duckchess_nnue".to_string(),
        eval_scale: EVAL_SCALE as f32,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: cfg.batches_per_sb,
            start_superbatch: 1,
            end_superbatch: cfg.superbatches,
        },
        wdl_scheduler: wdl::LinearWDL {
            start: cfg.wdl_start,
            end: cfg.wdl_end,
        },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: cfg.initial_lr,
            final_lr,
            final_superbatch: cfg.superbatches,
        },
        save_rate: cfg.save_rate,
    };

    let settings = LocalSettings {
        threads: cfg.threads,
        test_set: None,
        output_directory: &cfg.output_dir,
        batch_queue_size: 64,
    };

    let data_files = resolve_binpacks(&cfg.data);
    if data_files.is_empty() {
        eprintln!("Error: no .binpack files found at '{}'", cfg.data);
        process::exit(1);
    }

    let total_size: u64 = data_files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    println!("Data files ({}):", data_files.len());
    for f in &data_files {
        let size = std::fs::metadata(f).map(|m| m.len()).unwrap_or(0);
        println!("  {f} ({:.1} MB)", size as f64 / 1_048_576.0);
    }
    println!("Total: {:.1} MB", total_size as f64 / 1_048_576.0);
    println!();

    fn filter(entry: &TrainingDataEntry) -> bool {
        entry.ply >= 16
            && !entry.pos.is_checked(entry.pos.side_to_move())
            && entry.score.unsigned_abs() <= 10_000
            && entry.mv.mtype() == MoveType::Normal
            && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
    }

    let path_refs: Vec<&str> = data_files.iter().map(String::as_str).collect();
    let dataloader = loader::SfBinpackLoader::new_concat_multiple(
        &path_refs,
        cfg.buffer_mb,
        cfg.threads,
        filter,
    );

    trainer.run(&schedule, &settings, &dataloader);

    let log_path = format!(
        "{}/duckchess_nnue-{}/log.txt",
        cfg.output_dir, cfg.superbatches
    );
    if Path::new(&log_path).exists() {
        println!();
        plot_log(&log_path);
    }
}

/// Accept a single `.binpack` file or a directory and return sorted paths.
fn resolve_binpacks(path: &str) -> Vec<String> {
    let p = Path::new(path);
    if p.is_file() {
        return vec![path.to_string()];
    }
    if p.is_dir() {
        let mut files: Vec<String> = std::fs::read_dir(p)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "binpack"))
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        files.sort();
        return files;
    }
    Vec::new()
}

fn plot_log(path: &str) {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Cannot read {path}: {e}");
            process::exit(1);
        }
    };

    let mut superbatch_losses: Vec<(usize, f64)> = Vec::new();
    let mut current_sb: Option<usize> = None;
    let mut sb_sum = 0.0f64;
    let mut sb_count = 0usize;

    for line in content.lines() {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() != 3 {
            continue;
        }
        let Ok(sb) = parts[0].trim().parse::<usize>() else {
            continue;
        };
        let Ok(loss) = parts[2].trim().parse::<f64>() else {
            continue;
        };

        if current_sb != Some(sb) {
            if let Some(prev) = current_sb
                && sb_count > 0
            {
                superbatch_losses.push((prev, sb_sum / sb_count as f64));
            }
            current_sb = Some(sb);
            sb_sum = 0.0;
            sb_count = 0;
        }
        sb_sum += loss;
        sb_count += 1;
    }
    if let Some(prev) = current_sb
        && sb_count > 0
    {
        superbatch_losses.push((prev, sb_sum / sb_count as f64));
    }

    if superbatch_losses.is_empty() {
        eprintln!("No training data found in {path}");
        return;
    }

    let first_loss = superbatch_losses[0].1;
    let final_loss = superbatch_losses[superbatch_losses.len() - 1].1;
    let min_loss = superbatch_losses
        .iter()
        .map(|&(_, l)| l)
        .fold(f64::INFINITY, f64::min);
    let max_loss = superbatch_losses
        .iter()
        .map(|&(_, l)| l)
        .fold(f64::NEG_INFINITY, f64::max);
    let total_sb = superbatch_losses.len();
    let reduction_pct = if first_loss.abs() > 1e-12 {
        (1.0 - final_loss / first_loss) * 100.0
    } else {
        0.0
    };

    let chart_width = 50;
    let box_inner = 10 + 1 + chart_width;

    println!("  Training Loss Summary");
    println!("  {}", "─".repeat(box_inner + 2));
    println!("  Superbatches : {total_sb:<8} First loss : {first_loss:.6}");
    println!("  Min loss     : {min_loss:<8.6} Final loss : {final_loss:.6}");
    println!("  Max loss     : {max_loss:<8.6} Reduction  : {reduction_pct:.1}%");
    println!();

    draw_chart(&superbatch_losses, chart_width, 18);
}

fn draw_chart(data: &[(usize, f64)], width: usize, height: usize) {
    if data.is_empty() || width < 2 || height < 2 {
        return;
    }

    let min_y = data.iter().map(|&(_, y)| y).fold(f64::INFINITY, f64::min);
    let max_y = data
        .iter()
        .map(|&(_, y)| y)
        .fold(f64::NEG_INFINITY, f64::max);
    let y_range = if (max_y - min_y).abs() < 1e-12 {
        1.0
    } else {
        max_y - min_y
    };

    let denom = data.len().saturating_sub(1).max(1);
    let mut grid = vec![vec![' '; width]; height];

    for (i, &(_, y)) in data.iter().enumerate() {
        let x = (i * (width - 1) / denom).min(width - 1);
        let row = (((max_y - y) / y_range * (height - 1) as f64).round() as usize).min(height - 1);
        grid[row][x] = '█';

        if i > 0 {
            let prev_y = data[i - 1].1;
            let prev_x = ((i - 1) * (width - 1) / denom).min(width - 1);
            let prev_row = (((max_y - prev_y) / y_range * (height - 1) as f64).round() as usize)
                .min(height - 1);
            let (r0, r1) = if prev_row < row {
                (prev_row, row)
            } else {
                (row, prev_row)
            };
            let mid_x = ((prev_x + x) / 2).min(width - 1);
            for grid_row in &mut grid[r0..=r1] {
                if grid_row[mid_x] == ' ' {
                    grid_row[mid_x] = '│';
                }
            }
        }
    }

    for (i, row) in grid.iter().enumerate() {
        let y_val = max_y - (i as f64 / (height - 1) as f64) * y_range;
        let line: String = row.iter().collect();
        println!("  {y_val:>8.5} │{line}");
    }

    let first_label = format!("sb {}", data[0].0);
    let last_label = format!("sb {}", data[data.len() - 1].0);
    let left_pad = width.saturating_sub(last_label.len());
    println!("           └{:─<width$}", "");
    println!("            {first_label:<left_pad$}{last_label}");
}
