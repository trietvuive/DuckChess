//! NNUE training binary using `bullet_lib` v1.0.
//!
//! Trains the DuckChess v3 `(768 x 12 -> 1024) x 2 -> PairwiseMul -> 8` dual-perspective
//! network with 12 horizontally mirrored king buckets (`ChessBucketsMirrored`),
//! factorised input weights (`l0f`), split-half `CReLU` + `PairwiseMul`,
//! `MaterialCount::<8>` output buckets, and `power = 2.5` loss.
//!
//! Requires a GPU backend feature (`train-cuda`, `train-rocm`, or `train-metal`):
//!
//! ```bash
//! cargo run --bin train_nnue --features train-cuda --release -- \
//!     --data data/ \
//!     --val-data data/val.binpack \
//!     --superbatches 600 \
//!     --buffer-mb 6144 \
//!     --lr 0.001 \
//!     --wdl-start 0.25 \
//!     --wdl-end 0.50
//! ```
//!
//! Building with `--features train` alone enables `bullet_lib`'s mock GPU
//! backend (for typechecking, clippy, unit tests, and `--plot` without GPU SDKs).
//!
//! `--data` accepts a single `.binpack` file or a directory (loads all
//! `.binpack` files in it). Defaults to `data/`.
//!
//! Copy the resulting `quantised.bin` to `src/engine/eval/nnue/net.bin`.
//! Pass `--plot <log.txt>` to chart an existing training log.

use std::cell::Cell;
use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};

use bullet_lib::{
    game::{
        formats::sfbinpack::{
            ChunkReader, TrainingDataEntry,
            chess::{color::Color as SfColor, r#move::MoveType, piecetype::PieceType},
            read_chunk_into,
        },
        inputs::ChessBucketsMirrored,
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWOptimiser, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainer, ValueTrainerBuilder, loader},
};
use duck_chess::engine::eval::nnue::{
    EVAL_SCALE, INPUT_SIZE, NnueWeightsV3, OUTPUT_BUCKETS, QA, QB, V3_HIDDEN_SIZE,
    V3_KING_BUCKET_LAYOUT, V3_NUM_KING_BUCKETS, V3_PAIRWISE_SIZE, V3_TOTAL_INPUTS,
};
use shakmaty::{Board, Color, Piece, Role, Square};

/// Loss exponent (`|sigmoid(out) - target|^2.5`).
const LOSS_POWER: f32 = 2.5;

/// Default maximum centipawn magnitude kept by the training/validation filter
/// (overridable via `--max-score`).
const FILTER_MAX_SCORE: u16 = 2_000;

/// Minimum ply kept by the training/validation filter.
const FILTER_MIN_PLY: u16 = 8;

/// Percentage of filtered training positions randomly skipped to decorrelate
/// consecutive plies from the same game.
const RANDOM_SKIP_PCT: u64 = 15;

/// Maximum number of filtered positions loaded from `--val-data` for checkpoint
/// validation evaluation.
const MAX_VAL_POSITIONS: usize = 200_000;

const NET_ID: &str = "duckchess_nnue";

enum Command {
    Help,
    Plot(String),
    Train(TrainConfig),
}

#[derive(Debug, Clone, PartialEq)]
struct TrainConfig {
    data: String,
    val_data: Option<String>,
    resume: Option<String>,
    start_superbatch: Option<usize>,
    superbatches: usize,
    batches_per_sb: usize,
    initial_lr: f32,
    final_lr: Option<f32>,
    wdl_start: f32,
    wdl_end: f32,
    max_score: u16,
    save_rate: usize,
    threads: usize,
    buffer_mb: usize,
    output_dir: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            data: "data".to_string(),
            val_data: None,
            resume: None,
            start_superbatch: None,
            superbatches: 600,
            // 6104 * 16,384 = 100,007,936 (~100M positions per superbatch)
            batches_per_sb: 6104,
            initial_lr: 0.001,
            final_lr: None,
            wdl_start: 0.25,
            wdl_end: 0.50,
            max_score: FILTER_MAX_SCORE,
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
    println!("Architecture (v3):");
    println!(
        "  (768x{V3_NUM_KING_BUCKETS} -> {V3_HIDDEN_SIZE})x2 -> PairwiseMul({V3_PAIRWISE_SIZE}) -> {OUTPUT_BUCKETS} \
         (ChessBucketsMirrored + factoriser, MaterialCount<{OUTPUT_BUCKETS}>, power={LOSS_POWER})"
    );
    println!();
    println!("Options:");
    println!("  --data <path>            .binpack file or directory (default: data)");
    println!("  --val-data <path>        held-out validation .binpack file or directory");
    println!("  --resume <dir>           resume weights & optimiser state from checkpoint dir");
    println!("  --start-superbatch <n>   override starting superbatch when resuming");
    println!("  --superbatches <n>       total number of superbatches (default: 600)");
    println!("  --batches-per-sb <n>     batches per superbatch (default: 6104, ~100M pos/sb)");
    println!("  --lr <f32>               initial learning rate (default: 0.001)");
    println!("  --final-lr <f32>         final cosine-decay LR (default: 0.01 * --lr)");
    println!("  --wdl <f32>              constant WDL target proportion in [0, 1]");
    println!("  --wdl-start <f32>        linear WDL schedule start in [0, 1] (default: 0.25)");
    println!("  --wdl-end <f32>          linear WDL schedule end in [0, 1] (default: 0.50)");
    println!(
        "  --max-score <cp>         max |score| kept by filter in cp (default: {FILTER_MAX_SCORE})"
    );
    println!("  --save-rate <n>          checkpoint interval in superbatches (default: 20)");
    println!("  --threads <n>            dataloader worker threads (default: 4)");
    println!(
        "  --buffer-mb <n>          shuffle buffer size in MiB (default: 1024; 4096-8192 on GPU)"
    );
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
            "--val-data" => {
                cfg.val_data = Some(take_value(args, &mut i, flag, inline_val)?);
            }
            "--resume" => {
                cfg.resume = Some(take_value(args, &mut i, flag, inline_val)?);
            }
            "--start-superbatch" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.start_superbatch = Some(parse_positive_usize(&raw, flag)?);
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
            "--max-score" => {
                let raw = take_value(args, &mut i, flag, inline_val)?;
                cfg.max_score = parse_positive_u16(&raw, flag)?;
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

fn parse_positive_u16(raw: &str, flag: &str) -> Result<u16, String> {
    let val: u16 = raw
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

/// Extract the completed superbatch number from a checkpoint directory name
/// such as `checkpoints/duckchess_nnue-120` -> `Some(120)`.
fn parse_checkpoint_superbatch(checkpoint_dir: &str) -> Option<usize> {
    let trimmed = checkpoint_dir.trim_end_matches(['/', '\\']);
    let name = Path::new(trimmed).file_name()?.to_str()?;
    let suffix = name.rsplit('-').next()?;
    suffix.parse::<usize>().ok().filter(|&sb| sb > 0)
}

type DuckTrainer =
    ValueTrainer<AdamWOptimiser, ChessBucketsMirrored, MaterialCount<OUTPUT_BUCKETS>>;

/// Build the v3 `(768x12 -> 1024)x2 -> PairwiseMul -> 8` trainer with factoriser,
/// exact `SavedFormat` quantization layout, and `power = 2.5` loss.
fn build_trainer() -> DuckTrainer {
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(V3_KING_BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            // Fold the shared 768-feature factoriser `l0f` into every king bucket of `l0w`
            // before rounding & quantising to i16 at scale QA = 255.
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(V3_NUM_KING_BUCKETS);
                    debug_assert_eq!(weights.len(), factoriser.len());
                    weights
                        .into_iter()
                        .zip(factoriser)
                        .map(|(a, b)| a + b)
                        .collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // Transpose l1w from column-major (OUTPUT_BUCKETS x 2*V3_PAIRWISE_SIZE) to
            // bucket-major [bucket][us ++ them] for contiguous SIMD dot products.
            SavedFormat::id("l1w")
                .round()
                .quantise::<i16>(QB)
                .transpose(),
            // Store output biases in i32 at scale QA * QB to eliminate any i16 overflow risk.
            SavedFormat::id("l1b")
                .round()
                .quantise::<i32>(i32::from(QA) * i32::from(QB)),
        ])
        .loss_fn(|output, target| output.sigmoid().power_error(target, LOSS_POWER))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // Shared 768-feature factoriser broadcast across all 12 king buckets.
            let l0f = builder.new_weights(
                "l0f",
                Shape::new(V3_HIDDEN_SIZE, INPUT_SIZE),
                InitSettings::Zeroed,
            );
            let expanded_factoriser = l0f.repeat(V3_NUM_KING_BUCKETS);

            // Bucketed feature transformer weights + biases (Kaiming init for ~32 active inputs).
            let mut l0 = builder.new_affine("l0", V3_TOTAL_INPUTS, V3_HIDDEN_SIZE);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + expanded_factoriser;

            // Material-bucketed output layer taking 2 * 512 = 1024 pairwise-multiplied features.
            let l1 = builder.new_affine("l1", 2 * V3_PAIRWISE_SIZE, OUTPUT_BUCKETS);

            // Dual-perspective split-half CReLU + PairwiseMul:
            //   hidden[i] = clamp(acc[i], 0, 1) * clamp(acc[i + 512], 0, 1) for i in 0..512.
            // Slicing `l0` directly is mathematically identical to
            // `l0.forward(x).crelu().pairwise_mul()` while using strided sparse matmuls on GPU.
            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, V3_PAIRWISE_SIZE)
                * ft(stm_inputs, V3_PAIRWISE_SIZE, V3_HIDDEN_SIZE);
            let ntm_hidden = ft(ntm_inputs, 0, V3_PAIRWISE_SIZE)
                * ft(ntm_inputs, V3_PAIRWISE_SIZE, V3_HIDDEN_SIZE);
            let hidden = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden).select(output_buckets)
        });

    // Keep merged `l0w + l0f` within [-1.98, 1.98] so QA=255 accumulation stays
    // safely inside i16 without wrapping across 32 active pieces.
    let l0_clip = AdamWParams {
        min_weight: -0.99,
        max_weight: 0.99,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);
    trainer.optimiser.set_params_for_weight("l0f", l0_clip);

    // Explicitly clip `l1w` to [-1.98, 1.98] so quantized `|l1w * QB| <= 127 <= 128`,
    // guaranteeing the exact overflow-free i16 `vpmaddwd` / `vmlal_s16` SIMD fast path.
    let l1_clip = AdamWParams {
        min_weight: -1.98,
        max_weight: 1.98,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l1w", l1_clip);

    trainer
}

/// Deterministic quiet-position quality filter shared between training and validation.
///
/// Keeps positions with `ply >= 8`, not in check, `|score| <= max_score`, and quiet best
/// moves (explicitly retaining castling moves alongside non-capture normal moves).
fn is_quality_quiet_entry(entry: &TrainingDataEntry, max_score: u16) -> bool {
    if entry.ply < FILTER_MIN_PLY
        || entry.score.unsigned_abs() > max_score
        || entry.pos.is_checked(entry.pos.side_to_move())
    {
        return false;
    }

    match entry.mv.mtype() {
        MoveType::Normal => entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None,
        MoveType::Castle => true,
        MoveType::Promotion | MoveType::EnPassant => false,
    }
}

/// Thread-local xorshift64* PRNG for lock-free random subsampling across dataloader threads.
fn next_thread_rand() -> u64 {
    static THREAD_SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

    thread_local! {
        static RNG_STATE: Cell<u64> = Cell::new({
            let tid = THREAD_SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
            // SplitMix64 seed finalizer so every dataloader thread gets a distinct stream.
            let mut z = tid.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)).max(1)
        });
    }

    RNG_STATE.with(|cell| {
        let mut x = cell.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        cell.set(x);
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    })
}

/// Training dataloader filter: quality quiet filter + 15% random ply skip to
/// decorrelate consecutive positions from the same game.
fn training_filter(entry: &TrainingDataEntry, max_score: u16) -> bool {
    is_quality_quiet_entry(entry, max_score) && (next_thread_rand() % 100) >= RANDOM_SKIP_PCT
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

    let data_files = resolve_binpacks(&cfg.data);
    if data_files.is_empty() {
        eprintln!("Error: no .binpack files found at '{}'", cfg.data);
        process::exit(1);
    }

    let val_files = match cfg.val_data.as_deref() {
        Some(val_path) => {
            let files = resolve_binpacks(val_path);
            if files.is_empty() {
                eprintln!("Error: no validation .binpack files found at '{val_path}'");
                process::exit(1);
            }
            Some(files)
        }
        None => None,
    };

    let mut trainer = build_trainer();

    let start_superbatch = if let Some(ref resume_dir) = cfg.resume {
        let opt_state = Path::new(resume_dir).join("optimiser_state");
        if !opt_state.is_dir() {
            eprintln!(
                "Error: resume checkpoint directory '{resume_dir}' is missing 'optimiser_state/'"
            );
            process::exit(1);
        }
        println!("Resuming weights & optimiser state from: {resume_dir}");
        trainer.load_from_checkpoint(resume_dir);

        if let Some(sb) = cfg.start_superbatch {
            sb
        } else if let Some(done_sb) = parse_checkpoint_superbatch(resume_dir) {
            done_sb + 1
        } else {
            eprintln!(
                "Warning: could not infer completed superbatch from '{resume_dir}'; \
                 starting at superbatch 1 (pass --start-superbatch <n> to override)."
            );
            1
        }
    } else {
        cfg.start_superbatch.unwrap_or(1)
    };

    let total_size: u64 = data_files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    println!("Training data files ({}):", data_files.len());
    for f in &data_files {
        let size = std::fs::metadata(f).map(|m| m.len()).unwrap_or(0);
        println!("  {f} ({:.1} MB)", size as f64 / 1_048_576.0);
    }
    println!(
        "Total training data: {:.1} MB",
        total_size as f64 / 1_048_576.0
    );
    if let Some(ref vf) = val_files {
        println!(
            "Validation data files ({}): {} (quantised checkpoints evaluated after run)",
            vf.len(),
            vf.join(", "),
        );
    }
    println!(
        "Schedule: sb {start_superbatch}..={}, batches/sb={}, buffer={} MiB, threads={}, max_score={} cp, power={LOSS_POWER}",
        cfg.superbatches, cfg.batches_per_sb, cfg.buffer_mb, cfg.threads, cfg.max_score,
    );
    println!();

    if start_superbatch > cfg.superbatches {
        println!(
            "Checkpoint already completed superbatch {} (>= --superbatches {}); skipping training.",
            start_superbatch - 1,
            cfg.superbatches,
        );
    } else {
        let final_lr = cfg.final_lr.unwrap_or(cfg.initial_lr * 0.01);

        let schedule = TrainingSchedule {
            net_id: NET_ID.to_string(),
            eval_scale: EVAL_SCALE as f32,
            steps: TrainingSteps {
                batch_size: 16_384,
                batches_per_superbatch: cfg.batches_per_sb,
                start_superbatch,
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

        // Note: bullet_lib v1.0 (`d8a6bee`) ignores `LocalSettings::test_set` with a
        // not-implemented warning, so we keep `test_set: None` here and run real
        // quantised held-out validation evaluation against `--val-data` below.
        let settings = LocalSettings {
            threads: cfg.threads,
            test_set: None,
            output_directory: &cfg.output_dir,
            batch_queue_size: 64,
        };

        let max_score = cfg.max_score;
        let path_refs: Vec<&str> = data_files.iter().map(String::as_str).collect();
        let dataloader = loader::SfBinpackLoader::new_concat_multiple(
            &path_refs,
            cfg.buffer_mb,
            cfg.threads,
            move |entry| training_filter(entry, max_score),
        );

        trainer.run(&schedule, &settings, &dataloader);
    }

    if let Some(ref vf) = val_files {
        println!();
        evaluate_validation_checkpoints(&cfg.output_dir, vf, cfg.wdl_end, cfg.max_score);
    }

    let log_path = format!("{}/{NET_ID}-{}/log.txt", cfg.output_dir, cfg.superbatches);
    if Path::new(&log_path).exists() {
        println!();
        plot_log(&log_path);
    }
}

struct ValSample {
    board: Board,
    turn: Color,
    stm_score: i16,
    stm_result: f64,
}

fn sf_entry_to_val_sample(entry: &TrainingDataEntry) -> ValSample {
    let mut board = Board::empty();
    let occupied = entry.pos.occupied().bits();
    let mut bb = occupied;
    while bb != 0 {
        let sq_idx = bb.trailing_zeros();
        bb &= bb - 1;
        let sf_sq = bullet_lib::game::formats::sfbinpack::chess::coords::Square::new(sq_idx);
        let sf_piece = entry.pos.piece_at(sf_sq);
        let role = match sf_piece.piece_type() {
            PieceType::Pawn => Role::Pawn,
            PieceType::Knight => Role::Knight,
            PieceType::Bishop => Role::Bishop,
            PieceType::Rook => Role::Rook,
            PieceType::Queen => Role::Queen,
            PieceType::King => Role::King,
            PieceType::None => continue,
        };
        let color = match sf_piece.color() {
            SfColor::White => Color::White,
            SfColor::Black => Color::Black,
        };
        board.set_piece_at(Square::new(sq_idx), Piece { role, color });
    }

    let turn = match entry.pos.side_to_move() {
        SfColor::White => Color::White,
        SfColor::Black => Color::Black,
    };
    let stm_result = f64::from(1 + entry.result) / 2.0;

    ValSample {
        board,
        turn,
        stm_score: entry.score,
        stm_result,
    }
}

/// Deterministic sampling stride for `--val-data` so validation spans many
/// distinct games across the dataset rather than only the first few thousand games.
const VAL_SAMPLE_STRIDE: usize = 32;

fn load_validation_samples(
    val_files: &[String],
    max_samples: usize,
    max_score: u16,
) -> Vec<ValSample> {
    let mut samples = Vec::with_capacity(max_samples.min(65_536));
    let mut chunk = Vec::new();
    let mut seen_filtered = 0usize;

    'files: for path in val_files {
        let Ok(file) = File::open(path) else {
            eprintln!("Warning: cannot open validation file '{path}'");
            continue;
        };
        let mut reader = BufReader::new(file);
        while let Ok(true) = read_chunk_into(&mut reader, &mut chunk) {
            let mut cr = ChunkReader::default();
            while cr.has_next(&chunk) {
                let entry = cr.next(&chunk);
                if is_quality_quiet_entry(&entry, max_score) {
                    let take = seen_filtered.is_multiple_of(VAL_SAMPLE_STRIDE);
                    seen_filtered += 1;
                    if take {
                        samples.push(sf_entry_to_val_sample(&entry));
                        if samples.len() >= max_samples {
                            break 'files;
                        }
                    }
                }
            }
        }
    }

    samples
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn evaluate_validation_checkpoints(
    output_dir: &str,
    val_files: &[String],
    wdl_blend: f32,
    max_score: u16,
) {
    let samples = load_validation_samples(val_files, MAX_VAL_POSITIONS, max_score);
    if samples.is_empty() {
        eprintln!("Warning: no filtered validation positions found; skipping validation summary.");
        return;
    }

    let mut checkpoints: Vec<(usize, String)> = std::fs::read_dir(output_dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .filter_map(|e| {
            let path_str = e.path().to_string_lossy().into_owned();
            let sb = parse_checkpoint_superbatch(&path_str)?;
            let qbin = e.path().join("quantised.bin");
            qbin.is_file()
                .then_some((sb, qbin.to_string_lossy().into_owned()))
        })
        .collect();
    checkpoints.sort_by_key(|(sb, _)| *sb);

    if checkpoints.is_empty() {
        eprintln!("Warning: no quantised.bin checkpoints found in '{output_dir}' for validation.");
        return;
    }

    let blend = f64::from(wdl_blend);
    let inv_scale = 1.0 / f64::from(EVAL_SCALE);
    let power = f64::from(LOSS_POWER);

    println!(
        "Validation Summary ({} filtered positions, wdl_blend={blend:.2}, power={power:.1}):",
        samples.len(),
    );
    println!(
        "  {:>10}  {:>14}  {:>14}",
        "Superbatch", "Power2.5 Loss", "MSE Loss"
    );

    let mut best: Option<(usize, f64)> = None;
    let mut csv_lines = vec!["superbatch,power25_loss,mse_loss".to_string()];

    for (sb, qbin_path) in &checkpoints {
        let Ok(bytes) = std::fs::read(qbin_path) else {
            continue;
        };
        let Ok(weights) = NnueWeightsV3::from_bytes(&bytes) else {
            eprintln!("Warning: skipping invalid v3 quantised checkpoint '{qbin_path}'");
            continue;
        };

        let mut pow_sum = 0.0f64;
        let mut mse_sum = 0.0f64;
        for s in &samples {
            let eval_cp = weights.evaluate_board(&s.board, s.turn);
            let pred = sigmoid_f64(f64::from(eval_cp) * inv_scale);
            let score_wdl = sigmoid_f64(f64::from(s.stm_score) * inv_scale);
            let target = blend * s.stm_result + (1.0 - blend) * score_wdl;
            let diff = (pred - target).abs();
            pow_sum += diff.powf(power);
            mse_sum += diff * diff;
        }

        let n = samples.len() as f64;
        let pow_loss = pow_sum / n;
        let mse_loss = mse_sum / n;
        println!("  {sb:>10}  {pow_loss:>14.6}  {mse_loss:>14.6}");
        csv_lines.push(format!("{sb},{pow_loss:.8},{mse_loss:.8}"));

        if best.is_none_or(|(_, best_loss)| pow_loss < best_loss) {
            best = Some((*sb, pow_loss));
        }
    }

    if let Some((best_sb, best_loss)) = best {
        println!("  Best validation checkpoint: {NET_ID}-{best_sb} (power2.5={best_loss:.6})");
    }

    let csv_path = Path::new(output_dir).join("val_losses.csv");
    if let Ok(mut f) = File::create(&csv_path) {
        for line in csv_lines {
            let _ = writeln!(f, "{line}");
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use bullet_lib::game::{
        formats::bulletformat::ChessBoard,
        inputs::{SparseInputType, get_num_buckets},
        outputs::OutputBuckets,
    };
    use duck_chess::engine::eval::nnue::{
        V3_NET_BYTES, V3_PADDED_BYTES, feature_index_v3, king_bucket_v3, output_bucket,
    };
    use shakmaty::{CastlingMode, Chess, Position, fen::Fen};

    #[test]
    fn cli_parses_val_data_resume_max_score_and_large_buffer() {
        let default_cfg = TrainConfig::default();
        assert_eq!(default_cfg.superbatches, 600);
        assert_eq!(default_cfg.max_score, 2_000);

        let args: Vec<String> = [
            "train_nnue",
            "--data",
            "/mnt/nvme/data",
            "--val-data",
            "/mnt/nvme/val.binpack",
            "--resume",
            "/mnt/nvme/checkpoints/duckchess_nnue-140",
            "--buffer-mb",
            "6144",
            "--superbatches",
            "800",
            "--max-score",
            "2500",
            "--threads",
            "8",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let Command::Train(cfg) = parse_args(&args).unwrap() else {
            panic!("expected Train command");
        };
        assert_eq!(cfg.data, "/mnt/nvme/data");
        assert_eq!(cfg.val_data.as_deref(), Some("/mnt/nvme/val.binpack"));
        assert_eq!(
            cfg.resume.as_deref(),
            Some("/mnt/nvme/checkpoints/duckchess_nnue-140")
        );
        assert_eq!(cfg.buffer_mb, 6144);
        assert_eq!(cfg.superbatches, 800);
        assert_eq!(cfg.max_score, 2500);
        assert_eq!(cfg.threads, 8);
        assert_eq!(
            parse_checkpoint_superbatch(cfg.resume.as_deref().unwrap()),
            Some(140)
        );
        assert_eq!(parse_checkpoint_superbatch("checkpoints/custom"), None);
    }

    #[test]
    fn bullet_v3_features_and_output_buckets_match_engine_bit_for_bit() {
        assert_eq!(get_num_buckets(&V3_KING_BUCKET_LAYOUT), V3_NUM_KING_BUCKETS);

        let bullet_inp = ChessBucketsMirrored::new(V3_KING_BUCKET_LAYOUT);
        let bullet_out = MaterialCount::<OUTPUT_BUCKETS>;
        assert_eq!(bullet_inp.num_inputs(), V3_TOTAL_INPUTS);

        // Positions covering all 12 v3 king buckets, both horizontal mirror states (A-D vs E-H),
        // White & Black turns, and all 8 material output buckets (2..=32 pieces).
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // 32 pcs, e1/e8 (b3 mir)
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", // 32 pcs, Black
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // Kiwipete
            "2kr3r/ppp2ppp/2n1bn2/3q4/3P4/2N1BN2/PPP2PPP/R2Q1RK1 w - - 0 10", // g1 (b1 mir) / c8 (b2 unmir)
            "7k/5ppp/8/8/8/8/5PPP/K7 w - - 0 1", // a1 (b0 unmir) / h8 (b0 mir)
            "8/p7/8/8/8/8/1K3P2/6k1 b - - 0 1",  // b2 (b5 unmir) / a7 (b4 unmir) / g1 (b11 mir)
            "8/6k1/8/8/8/8/2K2P2/8 w - - 0 1",   // c2 (b6 unmir) / g7 (b5 mir)
            "8/4k3/8/8/8/8/3K4/8 b - - 0 1",     // d2 (b7 unmir) / e7 (b7 mir)
            "8/8/1k6/8/8/K7/4P3/8 w - - 0 1",    // a3 (b8 unmir) / b6 (b8 unmir)
            "8/8/8/2k5/4K3/8/8/8 w - - 0 1",     // e4 (b9 mir) / c5 (b9 unmir)
            "8/8/2k5/4K3/8/8/8/8 w - - 0 1",     // e5 (b10 mir) / c6 (b9 unmir)
            "4K3/8/8/8/8/8/8/3k4 w - - 0 1",     // e8 (b11 mir) / d1 (b11 unmir)
            "8/7k/8/8/8/8/K7/8 b - - 0 1",       // a2 (b4 unmir) / h7 (b4 mir)
            "3k4/8/8/8/8/8/8/3K4 w - - 0 1",     // 2 pcs (ob 0), d1/d8 (b3 unmir)
            "4k3/2p5/8/8/8/8/P1N1B3/R3K2R b KQ - 0 1", // 8 pcs (ob 1)
            "r2qk2r/pp3ppp/8/8/8/8/PP3PPP/R2QK2R w KQkq - 0 1", // 18 pcs (ob 4)
        ];

        let mut seen_buckets = [false; V3_NUM_KING_BUCKETS];

        for fen in fens {
            let pos: Chess = fen
                .parse::<Fen>()
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            let cb: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();

            // 1. Output bucket matches MaterialCount::<8> bit-for-bit.
            assert_eq!(
                output_bucket(pos.board().occupied().count()),
                usize::from(bullet_out.bucket(&cb)),
                "output bucket mismatch on {fen}",
            );

            // 2. Feature indices (12 king buckets + horizontal mirror + piece/sq) match bit-for-bit.
            let mut bullet_stm = Vec::new();
            let mut bullet_ntm = Vec::new();
            bullet_inp.map_features(&cb, |stm, ntm| {
                bullet_stm.push(stm);
                bullet_ntm.push(ntm);
            });
            bullet_stm.sort_unstable();
            bullet_ntm.sort_unstable();

            let stm_color = pos.turn();
            let ntm_color = !stm_color;
            let stm_ksq = pos.board().king_of(stm_color).unwrap();
            let ntm_ksq = pos.board().king_of(ntm_color).unwrap();
            seen_buckets[king_bucket_v3(stm_ksq, stm_color)] = true;
            seen_buckets[king_bucket_v3(ntm_ksq, ntm_color)] = true;

            let mut engine_stm = Vec::new();
            let mut engine_ntm = Vec::new();
            for sq in pos.board().occupied() {
                let piece = pos.board().piece_at(sq).unwrap();
                engine_stm.push(feature_index_v3(
                    piece.role,
                    piece.color,
                    sq,
                    stm_ksq,
                    stm_color,
                ));
                engine_ntm.push(feature_index_v3(
                    piece.role,
                    piece.color,
                    sq,
                    ntm_ksq,
                    ntm_color,
                ));
            }
            engine_stm.sort_unstable();
            engine_ntm.sort_unstable();

            assert_eq!(engine_stm, bullet_stm, "STM v3 feature mismatch on {fen}");
            assert_eq!(engine_ntm, bullet_ntm, "NTM v3 feature mismatch on {fen}");
        }

        assert!(
            seen_buckets.iter().all(|&b| b),
            "test FENs must cover all 12 v3 king buckets: {seen_buckets:?}",
        );
    }

    #[test]
    fn bullet_v3_saved_format_round_trip_matches_nnue_weights_bit_for_bit() {
        let mut trainer = build_trainer();

        // Inject non-zero `l0f`, `l0b`, and `l1b` via bullet's weights.bin format so
        // factoriser folding (`l0w + l0f.repeat(12)`), `l0b`, `l1w.transpose()`, and
        // `i32` `l1b` quantization are ALL exercised with non-trivial values.
        let write_weight_record = |buf: &mut Vec<u8>, id: &str, vals: &[f32]| {
            buf.extend_from_slice(id.as_bytes());
            buf.push(b'\n');
            buf.extend_from_slice(&vals.len().to_le_bytes());
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };

        let l0f_vals: Vec<f32> = (0..INPUT_SIZE * V3_HIDDEN_SIZE)
            .map(|i| (((i * 17 + 5) % 199) as f32 - 99.0) * 0.002)
            .collect();
        let l0b_vals: Vec<f32> = (0..V3_HIDDEN_SIZE)
            .map(|h| 0.25 + ((h % 31) as f32 - 15.0) * 0.01)
            .collect();
        let l1b_vals: Vec<f32> = (0..OUTPUT_BUCKETS)
            .map(|b| (b as f32 - 3.5) * 0.15)
            .collect();

        let mut weights_buf = Vec::new();
        write_weight_record(&mut weights_buf, "l0f", &l0f_vals);
        write_weight_record(&mut weights_buf, "l0b", &l0b_vals);
        write_weight_record(&mut weights_buf, "l1b", &l1b_vals);

        let pid = std::process::id();
        let tmp_weights = std::env::temp_dir().join(format!("duckchess_v3_weights_{pid}.bin"));
        std::fs::write(&tmp_weights, &weights_buf).unwrap();
        trainer
            .optimiser
            .load_weights_from_file(tmp_weights.to_str().unwrap())
            .unwrap();
        let _ = std::fs::remove_file(&tmp_weights);

        // Exercise full checkpoint save + resume round-trip (`save_to_checkpoint` / `load_from_checkpoint`).
        let ckpt_dir = std::env::temp_dir().join(format!("duckchess_v3_ckpt_{pid}"));
        let ckpt_str = ckpt_dir.to_str().unwrap();
        trainer.save_to_checkpoint(ckpt_str);

        let mut resumed = build_trainer();
        resumed.load_from_checkpoint(ckpt_str);

        let bytes = std::fs::read(ckpt_dir.join("quantised.bin")).unwrap();
        let _ = std::fs::remove_dir_all(&ckpt_dir);

        assert_eq!(
            bytes.len(),
            V3_NET_BYTES,
            "bullet quantised.bin size must match V3_NET_BYTES",
        );
        assert_eq!(bytes.len(), V3_PADDED_BYTES);

        let loaded = NnueWeightsV3::from_bytes(&bytes).unwrap();
        assert!(loaded.l1w_fits_i16());

        // Verify resumed trainer's host weights match the saved ones and independently
        // recompute the exact quantised split-half CReLU PairwiseMul forward pass from raw weights.
        let cpu_weights = resumed.optimiser.cpu_weights().unwrap();
        let l0w_raw = cpu_weights.get("l0w").values.f32();
        let l0f_raw = cpu_weights.get("l0f").values.f32();
        let l0b_raw = cpu_weights.get("l0b").values.f32();
        let l1w_raw = cpu_weights.get("l1w").values.f32();
        let l1b_raw = cpu_weights.get("l1b").values.f32();

        assert_eq!(l0f_raw, l0f_vals.as_slice());
        assert_eq!(l0b_raw, l0b_vals.as_slice());
        assert_eq!(l1b_raw, l1b_vals.as_slice());
        assert_eq!(l0w_raw.len(), V3_TOTAL_INPUTS * V3_HIDDEN_SIZE);
        assert_eq!(l1w_raw.len(), OUTPUT_BUCKETS * 2 * V3_PAIRWISE_SIZE);

        let bullet_inp = ChessBucketsMirrored::new(V3_KING_BUCKET_LAYOUT);
        let bullet_out = MaterialCount::<OUTPUT_BUCKETS>;

        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "2kr3r/ppp2ppp/2n1bn2/3q4/3P4/2N1BN2/PPP2PPP/R2Q1RK1 b - - 0 10",
            "7k/5ppp/8/8/8/8/5PPP/K7 w - - 0 1",
            "8/8/2k5/4K3/8/8/4P3/8 w - - 0 1",
            "4K3/8/8/8/8/8/8/3k4 b - - 0 1",
        ] {
            let pos: Chess = fen
                .parse::<Fen>()
                .unwrap()
                .into_position(CastlingMode::Standard)
                .unwrap();
            let cb: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();

            let mut stm_acc = [0i16; V3_HIDDEN_SIZE];
            let mut ntm_acc = [0i16; V3_HIDDEN_SIZE];
            for h in 0..V3_HIDDEN_SIZE {
                let b = (f64::from(l0b_raw[h]) * f64::from(QA)).round() as i16;
                stm_acc[h] = b;
                ntm_acc[h] = b;
            }

            bullet_inp.map_features(&cb, |stm_f, ntm_f| {
                let stm_base_f = stm_f % INPUT_SIZE;
                let ntm_base_f = ntm_f % INPUT_SIZE;
                for h in 0..V3_HIDDEN_SIZE {
                    let ws = (f64::from(
                        l0w_raw[stm_f * V3_HIDDEN_SIZE + h]
                            + l0f_raw[stm_base_f * V3_HIDDEN_SIZE + h],
                    ) * f64::from(QA))
                    .round() as i16;
                    let wn = (f64::from(
                        l0w_raw[ntm_f * V3_HIDDEN_SIZE + h]
                            + l0f_raw[ntm_base_f * V3_HIDDEN_SIZE + h],
                    ) * f64::from(QA))
                    .round() as i16;
                    stm_acc[h] = stm_acc[h].wrapping_add(ws);
                    ntm_acc[h] = ntm_acc[h].wrapping_add(wn);
                }
            });

            let ob = usize::from(bullet_out.bucket(&cb));
            let mut dot = 0i64;
            for p in 0..V3_PAIRWISE_SIZE {
                // l1w_raw is column-major (OUTPUT_BUCKETS rows x 2*V3_PAIRWISE_SIZE cols):
                // element (ob, col) is at index `OUTPUT_BUCKETS * col + ob`.
                let w_us =
                    (f64::from(l1w_raw[OUTPUT_BUCKETS * p + ob]) * f64::from(QB)).round() as i16;
                let w_them = (f64::from(l1w_raw[OUTPUT_BUCKETS * (V3_PAIRWISE_SIZE + p) + ob])
                    * f64::from(QB))
                .round() as i16;
                let us_a = i64::from(stm_acc[p].clamp(0, QA));
                let us_b = i64::from(stm_acc[p + V3_PAIRWISE_SIZE].clamp(0, QA));
                let them_a = i64::from(ntm_acc[p].clamp(0, QA));
                let them_b = i64::from(ntm_acc[p + V3_PAIRWISE_SIZE].clamp(0, QA));
                dot += us_a * us_b * i64::from(w_us) + them_a * them_b * i64::from(w_them);
            }
            let bias =
                (f64::from(l1b_raw[ob]) * f64::from(i32::from(QA) * i32::from(QB))).round() as i32;
            let raw = dot + i64::from(bias) * i64::from(QA);
            let divisor = i64::from(QA) * i64::from(QA) * i64::from(QB);
            let expected_cp = ((raw * i64::from(EVAL_SCALE)) / divisor) as i32;

            assert_eq!(
                loaded.evaluate(&pos),
                expected_cp,
                "v3 SavedFormat round-trip eval mismatch on {fen}",
            );
        }
    }
}
