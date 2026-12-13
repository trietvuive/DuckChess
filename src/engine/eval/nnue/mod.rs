//! Quantized NNUE evaluation with king buckets, horizontal mirroring, Finny tables,
//! output buckets, and SIMD acceleration.
//!
//! **Architecture**: `(768 x 8 -> 512) x 2 -> 8` dual-perspective `SCReLU`.
//! - Input features: `ChessBucketsMirrored` (`8` symmetric king buckets over files A–D,
//!   horizontally mirroring all piece squares `sq ^ 7` whenever that perspective's king
//!   is on files E–H).
//! - Output buckets: `MaterialCount::<8>` (`bucket = (piece_count - 2) / 4`).
//!
//! **Quantization** (`bullet_lib` compatible):
//! - Feature layer: `i16` weights/biases at scale `QA = 255`
//! - Output layer: `i16` weights at scale `QB = 64` (bucket-major `[bucket][us ++ them]`),
//!   `i32` biases at scale `QA * QB`
//!
//! **Binary format** (`net.bin`, little-endian, optional 64-byte trailing padding):
//! ```text
//! l0w : i16 x (768 * 8 * 512)   feature-major [bucket * 768 + feat][hidden]  (6,291,456 B)
//! l0b : i16 x 512               feature biases                               (    1,024 B)
//! l1w : i16 x (8 * 2 * 512)     bucket-major [bucket][us ++ them]            (   16,384 B)
//! l1b : i32 x 8                 output biases at scale QA * QB               (       32 B)
//! pad : up to 32 bytes          optional bullet 64-byte alignment padding    (6,308,928 B)
//! ```
//!
//! Trained with `cargo run --bin train_nnue --release --features train-cuda`
//! (or `--features train-rocm` / `--features train-metal`).

mod simd;

use std::sync::LazyLock;

use shakmaty::{Board, CastlingSide, Chess, Color, Move, Position, Role, Square};

use crate::engine::board::{FastMove, FastPos};

use super::{
    adjust_endgame, adjust_endgame_fast, apply_rule50_dampening, is_insufficient_material,
};

/// Number of base `Chess768` features per king bucket (`64 squares x 6 piece types x 2 colors`).
pub const INPUT_SIZE: usize = 768;

/// Number of symmetric king buckets in `ChessBucketsMirrored`.
pub const NUM_KING_BUCKETS: usize = 8;

/// Total number of bucketed input features (`INPUT_SIZE * NUM_KING_BUCKETS = 6,144`).
pub const TOTAL_INPUTS: usize = INPUT_SIZE * NUM_KING_BUCKETS;

/// Number of neurons per perspective in the hidden layer.
pub const HIDDEN_SIZE: usize = 512;

/// Number of material-based output buckets (`MaterialCount::<8>`).
pub const OUTPUT_BUCKETS: usize = 8;

/// Feature-layer quantization scale.
pub const QA: i16 = 255;

/// Output-layer weight quantization scale.
pub const QB: i16 = 64;

/// Sigmoid-logit to centipawn conversion factor.
pub const EVAL_SCALE: i32 = 400;

/// Unpadded binary payload size in bytes for the v2 `(768x8 -> 512)x2 -> 8` network.
pub const V2_PAYLOAD_BYTES: usize = TOTAL_INPUTS * HIDDEN_SIZE * 2
    + HIDDEN_SIZE * 2
    + OUTPUT_BUCKETS * 2 * HIDDEN_SIZE * 2
    + OUTPUT_BUCKETS * 4;

/// 64-byte-padded binary size in bytes written by `bullet_lib`'s `save_quantised`.
pub const V2_PADDED_BYTES: usize = V2_PAYLOAD_BYTES.next_multiple_of(64);

/// Symmetric 8-bucket king layout over half-board files A–D, ranks 1–8
/// (indexed as `rank * 4 + mirrored_file`, matching `bullet_lib::game::inputs::ChessBucketsMirrored`).
///
/// - Rank 1: `a1/h1 -> 0`, `b1/g1 -> 1`, `c1/f1 -> 2`, `d1/e1 -> 3`
/// - Rank 2: `a2-b2/g2-h2 -> 4`, `c2-d2/e2-f2 -> 5`
/// - Ranks 3–4: `6`
/// - Ranks 5–8: `7`
#[rustfmt::skip]
pub const KING_BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];

/// Full 64-square perspective-relative king bucket lookup table expanded from
/// [`KING_BUCKET_LAYOUT`], bit-identical to `ChessBucketsMirrored::new`.
const KING_BUCKET_TABLE: [u8; 64] = {
    let mut expanded = [0u8; 64];
    let mut idx = 0;
    while idx < 64 {
        let file = idx % 8;
        let mirrored_file = if file < 4 { file } else { 7 - file };
        expanded[idx] = KING_BUCKET_LAYOUT[(idx / 8) * 4 + mirrored_file] as u8;
        idx += 1;
    }
    expanded
};

static NET_DATA: &[u8] = include_bytes!("net.bin");

/// Quantized weights for the v2 `(768x8 -> 512)x2 -> 8` SCReLU NNUE.
#[repr(align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueWeights {
    /// Feature weights in feature-major `[TOTAL_INPUTS][HIDDEN_SIZE]` order:
    /// activating feature `f` adds `ft_weights[f]` directly to the accumulator.
    ft_weights: Box<[[i16; HIDDEN_SIZE]]>,

    /// Feature biases `[HIDDEN_SIZE]`.
    ft_biases: [i16; HIDDEN_SIZE],

    /// Output weights `[OUTPUT_BUCKETS][2 * HIDDEN_SIZE]`:
    /// `[..HIDDEN_SIZE]` for side to move (`us`), `[HIDDEN_SIZE..]` for opponent (`them`).
    out_weights: [[i16; 2 * HIDDEN_SIZE]; OUTPUT_BUCKETS],

    /// Output biases `[OUTPUT_BUCKETS]` at scale `QA * QB`.
    out_bias: [i32; OUTPUT_BUCKETS],

    /// True when every output weight satisfies `|w| <= 128`, enabling fast `i16`
    /// `vpmaddwd` SIMD output evaluation (`255 * 128 = 32,640 <= i16::MAX`).
    l1w_fits_i16: bool,
}

impl NnueWeights {
    /// Parse a quantized v2 network binary (exact payload or 64-byte padded).
    ///
    /// # Errors
    /// Returns an error string if `data.len()` does not match [`V2_PAYLOAD_BYTES`]
    /// or [`V2_PADDED_BYTES`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() != V2_PAYLOAD_BYTES && data.len() != V2_PADDED_BYTES {
            return Err(format!(
                "invalid NNUE v2 binary length: expected {V2_PAYLOAD_BYTES} (unpadded) or \
                 {V2_PADDED_BYTES} (padded) bytes, got {}",
                data.len(),
            ));
        }

        let mut cursor = data;

        let mut ft_weights = vec![[0i16; HIDDEN_SIZE]; TOTAL_INPUTS].into_boxed_slice();
        for row in &mut ft_weights {
            read_i16_into(&mut cursor, row);
        }

        let mut ft_biases = [0i16; HIDDEN_SIZE];
        read_i16_into(&mut cursor, &mut ft_biases);

        let mut out_weights = [[0i16; 2 * HIDDEN_SIZE]; OUTPUT_BUCKETS];
        for bucket in &mut out_weights {
            read_i16_into(&mut cursor, bucket);
        }

        let mut out_bias = [0i32; OUTPUT_BUCKETS];
        read_i32_into(&mut cursor, &mut out_bias);

        let l1w_fits_i16 = out_weights
            .iter()
            .all(|bucket| simd::weights_fit_fast(bucket));

        Ok(Self {
            ft_weights,
            ft_biases,
            out_weights,
            out_bias,
            l1w_fits_i16,
        })
    }

    /// Whether every output weight lies in `[-128, 128]` for fast `i16` SIMD dot products.
    #[must_use]
    #[inline]
    pub const fn l1w_fits_i16(&self) -> bool {
        self.l1w_fits_i16
    }

    /// Static evaluation of `pos` in centipawns from `pos.turn()` using these weights.
    #[must_use]
    pub fn evaluate(&self, pos: &Chess) -> i32 {
        self.evaluate_board(pos.board(), pos.turn())
    }

    /// Static evaluation of a raw [`Board`] and side to move `turn` in centipawns.
    #[must_use]
    pub fn evaluate_board(&self, board: &Board, turn: Color) -> i32 {
        let acc = Accumulator::from_board_with_weights(board, self);
        let bucket = output_bucket(board.occupied().count());
        acc.evaluate_with_weights(self, turn, bucket)
    }
}

static WEIGHTS: LazyLock<NnueWeights> = LazyLock::new(load_weights);

/// Access the globally loaded default NNUE weights.
#[must_use]
#[inline]
pub fn default_weights() -> &'static NnueWeights {
    &WEIGHTS
}

fn load_weights() -> NnueWeights {
    NnueWeights::from_bytes(NET_DATA)
        .expect("embedded v2 net.bin must be a valid (768x8 -> 512)x2 -> 8 quantized network")
}

fn read_i16_into(cursor: &mut &[u8], dst: &mut [i16]) {
    let (bytes, rest) = cursor.split_at(dst.len() * 2);
    *cursor = rest;
    let (chunks, remainder) = bytes.as_chunks::<2>();
    debug_assert!(remainder.is_empty());
    for (slot, chunk) in dst.iter_mut().zip(chunks) {
        *slot = i16::from_le_bytes(*chunk);
    }
}

fn read_i32_into(cursor: &mut &[u8], dst: &mut [i32]) {
    let (bytes, rest) = cursor.split_at(dst.len() * 4);
    *cursor = rest;
    let (chunks, remainder) = bytes.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    for (slot, chunk) in dst.iter_mut().zip(chunks) {
        *slot = i32::from_le_bytes(*chunk);
    }
}

/// Return whether a perspective's king on `king_sq` triggers horizontal mirroring
/// (`sq ^ 7`), matching `bullet_lib::game::inputs::ChessBucketsMirrored` (files E–H).
#[must_use]
#[inline]
pub const fn should_mirror(king_sq: Square) -> bool {
    (king_sq as usize & 4) != 0
}

/// Map a king square to its `ChessBucketsMirrored` king bucket in `[0, NUM_KING_BUCKETS)`.
#[must_use]
#[inline]
pub const fn king_bucket(king_sq: Square, perspective: Color) -> usize {
    let rel_sq = match perspective {
        Color::White => king_sq as usize,
        Color::Black => (king_sq as usize) ^ 56,
    };
    KING_BUCKET_TABLE[rel_sq] as usize
}

/// Map total piece count (`2..=32`) to an output bucket in `[0, OUTPUT_BUCKETS)`,
/// matching `bullet_lib::game::outputs::MaterialCount::<8>`.
#[must_use]
#[inline]
pub const fn output_bucket(piece_count: usize) -> usize {
    const DIVISOR: usize = 32usize.div_ceil(OUTPUT_BUCKETS);
    let idx = piece_count.saturating_sub(2) / DIVISOR;
    if idx < OUTPUT_BUCKETS {
        idx
    } else {
        OUTPUT_BUCKETS - 1
    }
}

/// Map `(role, piece_color, square)` under `(king_sq, perspective)` to a
/// `ChessBucketsMirrored` feature index in `[0, TOTAL_INPUTS)`.
///
/// Layout: `bucket * 768 + color_offset + piece_type * 64 + sq_rel`, where:
/// - `bucket = king_bucket(king_sq, perspective)`
/// - `color_offset` is `0` for own pieces and `384` for opponent pieces
/// - `sq_rel` applies rank flip (`^ 56`) for Black and horizontal mirror (`^ 7`)
///   whenever `should_mirror(king_sq)` is true (king on files E–H).
#[must_use]
#[inline]
pub const fn feature_index(
    role: Role,
    piece_color: Color,
    square: Square,
    king_sq: Square,
    perspective: Color,
) -> usize {
    let bucket = king_bucket(king_sq, perspective);
    let mirror_mask = if should_mirror(king_sq) { 7 } else { 0 };
    let sq_flip = match perspective {
        Color::White => mirror_mask,
        Color::Black => 56 ^ mirror_mask,
    };
    let sq = (square as usize) ^ sq_flip;
    let piece_type = match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    };
    let color_offset = if matches!(
        (piece_color, perspective),
        (Color::White, Color::White) | (Color::Black, Color::Black)
    ) {
        0
    } else {
        384
    };
    bucket * INPUT_SIZE + color_offset + piece_type * 64 + sq
}

#[inline]
const fn perspective_king_changed(old_k: Square, new_k: Square, perspective: Color) -> bool {
    king_bucket(old_k, perspective) != king_bucket(new_k, perspective)
        || should_mirror(old_k) != should_mirror(new_k)
}

#[inline]
fn extract_piece_bitboards(board: &Board) -> [u64; 12] {
    let w = u64::from(board.white());
    let b = u64::from(board.black());
    let p = u64::from(board.pawns());
    let n = u64::from(board.knights());
    let bi = u64::from(board.bishops());
    let r = u64::from(board.rooks());
    let q = u64::from(board.queens());
    let k = u64::from(board.kings());
    [
        w & p,
        w & n,
        w & bi,
        w & r,
        w & q,
        w & k,
        b & p,
        b & n,
        b & bi,
        b & r,
        b & q,
        b & k,
    ]
}

/// Dual-perspective NNUE hidden-layer accumulator (`[White, Black]`).
///
/// 64-byte cache-line aligned for AVX2/AVX-512 SIMD. Supports both full refresh
/// from a [`Chess`] position and incremental non-king-bucket feature updates.
#[repr(align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accumulator {
    white: [i16; HIDDEN_SIZE],
    black: [i16; HIDDEN_SIZE],
    white_king: Square,
    black_king: Square,
    piece_count: u8,
}

impl Accumulator {
    /// Accumulator initialized to feature biases (no active pieces).
    #[must_use]
    pub fn empty() -> Self {
        let biases = WEIGHTS.ft_biases;
        Self {
            white: biases,
            black: biases,
            white_king: Square::E1,
            black_king: Square::E8,
            piece_count: 0,
        }
    }

    /// Build an accumulator from scratch for `pos` using the default weights.
    #[must_use]
    pub fn from_position(pos: &Chess) -> Self {
        Self::from_position_with_weights(pos, &WEIGHTS)
    }

    /// Build an accumulator from scratch for `pos` using explicit `weights`.
    #[must_use]
    pub fn from_position_with_weights(pos: &Chess, weights: &NnueWeights) -> Self {
        Self::from_board_with_weights(pos.board(), weights)
    }

    /// Build an accumulator from scratch for a raw [`Board`] using explicit `weights`.
    #[must_use]
    pub fn from_board_with_weights(board: &Board, weights: &NnueWeights) -> Self {
        let mut acc = Self {
            white: [0; HIDDEN_SIZE],
            black: [0; HIDDEN_SIZE],
            white_king: Square::E1,
            black_king: Square::E8,
            piece_count: 0,
        };
        acc.refresh_board_with_weights(board, weights);
        acc
    }

    /// Recompute both perspectives from `pos` using the default weights.
    pub fn refresh(&mut self, pos: &Chess) {
        self.refresh_board_with_weights(pos.board(), &WEIGHTS);
    }

    /// Recompute both perspectives from `pos` using explicit `weights`.
    pub fn refresh_with_weights(&mut self, pos: &Chess, weights: &NnueWeights) {
        self.refresh_board_with_weights(pos.board(), weights);
    }

    /// Recompute both perspectives from a raw [`Board`] using explicit `weights`.
    pub fn refresh_board_with_weights(&mut self, board: &Board, weights: &NnueWeights) {
        let w_king = board.king_of(Color::White).unwrap_or(Square::E1);
        let b_king = board.king_of(Color::Black).unwrap_or(Square::E8);
        self.white_king = w_king;
        self.black_king = b_king;

        let mut white_features = [0usize; 64];
        let mut black_features = [0usize; 64];
        let mut count = 0usize;

        for sq in board.occupied() {
            if let Some(piece) = board.piece_at(sq) {
                white_features[count] =
                    feature_index(piece.role, piece.color, sq, w_king, Color::White);
                black_features[count] =
                    feature_index(piece.role, piece.color, sq, b_king, Color::Black);
                count += 1;
            }
        }
        self.piece_count = count as u8;

        simd::accumulate_features(
            &mut self.white,
            &weights.ft_biases,
            &weights.ft_weights,
            &white_features[..count],
        );
        simd::accumulate_features(
            &mut self.black,
            &weights.ft_biases,
            &weights.ft_weights,
            &black_features[..count],
        );
    }

    /// Incrementally activate `(role, color)` on `sq` for both perspectives
    /// (assumes neither perspective's king bucket or mirror state changed).
    pub fn add_piece(&mut self, role: Role, color: Color, sq: Square) {
        let w = &*WEIGHTS;
        let wf = feature_index(role, color, sq, self.white_king, Color::White);
        let bf = feature_index(role, color, sq, self.black_king, Color::Black);
        simd::vec_add_i16(&mut self.white, &w.ft_weights[wf]);
        simd::vec_add_i16(&mut self.black, &w.ft_weights[bf]);
        self.piece_count = self.piece_count.saturating_add(1);
    }

    /// Incrementally deactivate `(role, color)` on `sq` for both perspectives
    /// (assumes neither perspective's king bucket or mirror state changed).
    pub fn remove_piece(&mut self, role: Role, color: Color, sq: Square) {
        let w = &*WEIGHTS;
        let wf = feature_index(role, color, sq, self.white_king, Color::White);
        let bf = feature_index(role, color, sq, self.black_king, Color::Black);
        simd::vec_sub_i16(&mut self.white, &w.ft_weights[wf]);
        simd::vec_sub_i16(&mut self.black, &w.ft_weights[bf]);
        self.piece_count = self.piece_count.saturating_sub(1);
    }

    /// Evaluate the output layer for `turn` (side to move) in centipawns using
    /// the tracked piece count for output bucket selection.
    #[must_use]
    #[inline]
    pub fn evaluate(&self, turn: Color) -> i32 {
        self.evaluate_bucket(turn, output_bucket(usize::from(self.piece_count)))
    }

    /// Evaluate the output layer for `turn` and explicit output `bucket` using default weights.
    #[must_use]
    #[inline]
    pub fn evaluate_bucket(&self, turn: Color, bucket: usize) -> i32 {
        self.evaluate_with_weights(&WEIGHTS, turn, bucket)
    }

    /// Evaluate the output layer for `turn` and explicit output `bucket` using `weights`.
    #[must_use]
    #[inline]
    pub fn evaluate_with_weights(&self, weights: &NnueWeights, turn: Color, bucket: usize) -> i32 {
        let (us, them) = match turn {
            Color::White => (&self.white, &self.black),
            Color::Black => (&self.black, &self.white),
        };

        let out_w = &weights.out_weights[bucket];
        let (us_w, them_w) = out_w.split_at(HIDDEN_SIZE);
        let dot = if weights.l1w_fits_i16 {
            simd::screlu_dot_pair_fast(us, them, us_w, them_w)
        } else {
            simd::screlu_dot_pair(us, them, us_w, them_w)
        };

        // dot is at scale QA^2 * QB.
        // out_bias[bucket] is at scale QA * QB — scale by QA to match.
        let raw = dot + i64::from(weights.out_bias[bucket]) * i64::from(QA);
        let divisor = i64::from(QA) * i64::from(QA) * i64::from(QB);
        ((raw * i64::from(EVAL_SCALE)) / divisor) as i32
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::empty()
    }
}

/// Static NNUE evaluation in centipawns from the side-to-move perspective.
#[must_use]
pub fn evaluate(pos: &Chess) -> i32 {
    WEIGHTS.evaluate(pos)
}

/// Static NNUE evaluation of a [`FastPos`] from `pos.turn()` in centipawns.
#[must_use]
pub(crate) fn evaluate_fast(pos: &FastPos) -> i32 {
    let w = &*WEIGHTS;
    let w_king = pos.king_of(Color::White).unwrap_or(Square::E1);
    let b_king = pos.king_of(Color::Black).unwrap_or(Square::E8);
    let mut white_features = [0usize; 64];
    let mut black_features = [0usize; 64];
    let mut count = 0usize;

    for sq in pos.occupied() {
        if let Some(piece) = pos.piece_at(sq) {
            white_features[count] =
                feature_index(piece.role, piece.color, sq, w_king, Color::White);
            black_features[count] =
                feature_index(piece.role, piece.color, sq, b_king, Color::Black);
            count += 1;
        }
    }

    let mut acc = Accumulator {
        white: [0; HIDDEN_SIZE],
        black: [0; HIDDEN_SIZE],
        white_king: w_king,
        black_king: b_king,
        piece_count: count as u8,
    };
    simd::accumulate_features(
        &mut acc.white,
        &w.ft_biases,
        &w.ft_weights,
        &white_features[..count],
    );
    simd::accumulate_features(
        &mut acc.black,
        &w.ft_biases,
        &w.ft_weights,
        &black_features[..count],
    );
    acc.evaluate_with_weights(w, pos.turn(), output_bucket(count))
}

/// Number of plies cached incrementally in [`AccumulatorStack`].
///
/// Plies beyond this capacity safely fall back to full-refresh evaluation
/// without panicking or corrupting cached ancestors.
const STACK_CAPACITY: usize = 256;

/// Single Finny-table cache slot holding the last-seen accumulator and piece
/// bitboards for one `(perspective, mirror_state, king_bucket)` triple.
#[repr(align(64))]
#[derive(Clone, Debug)]
struct FinnyEntry {
    acc: [i16; HIDDEN_SIZE],
    boards: [u64; 12],
}

impl FinnyEntry {
    fn new(biases: &[i16; HIDDEN_SIZE]) -> Self {
        Self {
            acc: *biases,
            boards: [0u64; 12],
        }
    }
}

/// Per-perspective, per-mirror-state, per-king-bucket Finny refresh cache
/// (`2 colors x 2 mirror states x 8 buckets = 32` entries, ~36 KiB heap-allocated).
#[derive(Clone, Debug)]
struct FinnyTable {
    entries: [[[FinnyEntry; NUM_KING_BUCKETS]; 2]; 2],
}

impl FinnyTable {
    fn new(biases: &[i16; HIDDEN_SIZE]) -> Box<Self> {
        let entry = FinnyEntry::new(biases);
        Box::new(Self {
            entries: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| entry.clone()))
            }),
        })
    }

    /// Update the Finny slot for `(perspective, king_sq)` by diffing `board` against
    /// the cached piece bitboards, then copy the refreshed accumulator into `dst`.
    fn refresh_perspective(
        &mut self,
        board: &Board,
        perspective: Color,
        king_sq: Square,
        weights: &NnueWeights,
        dst: &mut [i16; HIDDEN_SIZE],
    ) {
        self.refresh_perspective_boards(
            extract_piece_bitboards(board),
            board.occupied().count(),
            perspective,
            king_sq,
            weights,
            dst,
        );
    }

    /// Update the Finny slot for `(perspective, king_sq)` directly from `FastPos` bitboards.
    fn refresh_perspective_fast(
        &mut self,
        pos: &FastPos,
        perspective: Color,
        king_sq: Square,
        weights: &NnueWeights,
        dst: &mut [i16; HIDDEN_SIZE],
    ) {
        self.refresh_perspective_boards(
            pos.piece_bitboards(),
            pos.piece_count(),
            perspective,
            king_sq,
            weights,
            dst,
        );
    }

    fn refresh_perspective_boards(
        &mut self,
        cur_boards: [u64; 12],
        cur_pieces: usize,
        perspective: Color,
        king_sq: Square,
        weights: &NnueWeights,
        dst: &mut [i16; HIDDEN_SIZE],
    ) {
        let p_idx = usize::from(perspective == Color::Black);
        let mirror = should_mirror(king_sq);
        let m_idx = usize::from(mirror);
        let bucket = king_bucket(king_sq, perspective);

        let entry = &mut self.entries[p_idx][m_idx][bucket];
        let was_empty = entry.boards == [0u64; 12];

        let mirror_mask = if mirror { 7 } else { 0 };
        let sq_flip = match perspective {
            Color::White => mirror_mask,
            Color::Black => 56 ^ mirror_mask,
        };
        let bucket_base = bucket * INPUT_SIZE;

        let mut added = [0usize; 64];
        let mut removed = [0usize; 64];
        let mut n_add = 0usize;
        let mut n_rem = 0usize;

        for color_idx in 0..2 {
            let piece_color = if color_idx == 0 {
                Color::White
            } else {
                Color::Black
            };
            let color_offset = if piece_color == perspective { 0 } else { 384 };
            for pt in 0..6 {
                let slot = color_idx * 6 + pt;
                let prev = entry.boards[slot];
                let curr = cur_boards[slot];
                if prev == curr {
                    continue;
                }
                let base = bucket_base + color_offset + pt * 64;

                let mut add_bb = curr & !prev;
                while add_bb != 0 {
                    let sq = add_bb.trailing_zeros() as usize;
                    add_bb &= add_bb - 1;
                    added[n_add] = base + (sq ^ sq_flip);
                    n_add += 1;
                }

                let mut rem_bb = prev & !curr;
                while rem_bb != 0 {
                    let sq = rem_bb.trailing_zeros() as usize;
                    rem_bb &= rem_bb - 1;
                    removed[n_rem] = base + (sq ^ sq_flip);
                    n_rem += 1;
                }

                entry.boards[slot] = curr;
            }
        }

        if was_empty {
            simd::accumulate_features(
                &mut entry.acc,
                &weights.ft_biases,
                &weights.ft_weights,
                &added[..n_add],
            );
        } else if n_add + n_rem > cur_pieces {
            // Cold transition (e.g. `ucinewgame` or opening -> endgame): rebuilding from
            // `ft_biases` touches fewer feature rows than diffing against stale pieces.
            let mut all_features = [0usize; 64];
            let mut n_all = 0usize;
            for color_idx in 0..2 {
                let piece_color = if color_idx == 0 {
                    Color::White
                } else {
                    Color::Black
                };
                let color_offset = if piece_color == perspective { 0 } else { 384 };
                for pt in 0..6 {
                    let mut bb = cur_boards[color_idx * 6 + pt];
                    let base = bucket_base + color_offset + pt * 64;
                    while bb != 0 {
                        let sq = bb.trailing_zeros() as usize;
                        bb &= bb - 1;
                        all_features[n_all] = base + (sq ^ sq_flip);
                        n_all += 1;
                    }
                }
            }
            simd::accumulate_features(
                &mut entry.acc,
                &weights.ft_biases,
                &weights.ft_weights,
                &all_features[..n_all],
            );
        } else if n_add > 0 || n_rem > 0 {
            const EMPTY: &[i16] = &[];
            let mut add_slices = [EMPTY; 64];
            let mut rem_slices = [EMPTY; 64];
            for (dst_s, &f) in add_slices[..n_add].iter_mut().zip(&added[..n_add]) {
                *dst_s = &weights.ft_weights[f];
            }
            for (dst_s, &f) in rem_slices[..n_rem].iter_mut().zip(&removed[..n_rem]) {
                *dst_s = &weights.ft_weights[f];
            }
            simd::add_sub_many(&mut entry.acc, &add_slices[..n_add], &rem_slices[..n_rem]);
        }

        *dst = entry.acc;
    }
}

/// Precomputed per-perspective feature-index delta for a single move transition.
#[derive(Clone, Copy, Debug, Default)]
enum PerspectiveDelta {
    /// No incremental delta (root, null move, or full Finny refresh required).
    #[default]
    None,
    /// Quiet move or non-capture promotion: 1 feature removed, 1 added.
    SubAdd { sub: u16, add: u16 },
    /// Capture, capture-promotion, or en passant: 2 features removed, 1 added.
    SubSubAdd { sub1: u16, sub2: u16, add: u16 },
    /// Castling (standard or Chess960): 2 features removed, 2 added.
    SubSubAddAdd {
        sub1: u16,
        sub2: u16,
        add1: u16,
        add2: u16,
    },
    /// Piece placement (`Move::Put`): 1 feature added.
    Add { add: u16 },
}

/// Compact per-ply metadata kept separate from `2 KiB` accumulators so push/pop
/// traffic on un-evaluated cut-nodes stays hot in L1 cache.
#[derive(Clone, Copy, Debug)]
struct PlyMeta {
    /// Index into `AccumulatorStack::accs` holding (or destined to hold) this ply.
    acc_idx: u16,
    /// Per-perspective dirty flag (`[White, Black]`).
    dirty: [bool; 2],
    /// Per-perspective king-bucket / horizontal-mirror refresh flag (`[White, Black]`).
    needs_refresh: [bool; 2],
    /// Per-perspective king square after the move leading to this ply (`[White, Black]`).
    king_sq: [Square; 2],
    /// Per-perspective incremental feature delta from ply `p - 1` to ply `p`.
    delta: [PerspectiveDelta; 2],
}

impl Default for PlyMeta {
    fn default() -> Self {
        Self {
            acc_idx: 0,
            dirty: [false, false],
            needs_refresh: [false, false],
            king_sq: [Square::E1, Square::E8],
            delta: [PerspectiveDelta::None, PerspectiveDelta::None],
        }
    }
}

#[inline]
fn compute_perspective_delta(
    color: Color,
    mv: &Move,
    king_sq: Square,
    perspective: Color,
) -> PerspectiveDelta {
    match *mv {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            let new_role = promotion.unwrap_or(role);
            let sub1 = feature_index(role, color, from, king_sq, perspective) as u16;
            let add = feature_index(new_role, color, to, king_sq, perspective) as u16;

            if let Some(cap_role) = capture {
                let sub2 = feature_index(cap_role, !color, to, king_sq, perspective) as u16;
                PerspectiveDelta::SubSubAdd { sub1, sub2, add }
            } else {
                PerspectiveDelta::SubAdd { sub: sub1, add }
            }
        }
        Move::EnPassant { from, to } => {
            let cap_sq = Square::from_coords(to.file(), from.rank());
            PerspectiveDelta::SubSubAdd {
                sub1: feature_index(Role::Pawn, color, from, king_sq, perspective) as u16,
                sub2: feature_index(Role::Pawn, !color, cap_sq, king_sq, perspective) as u16,
                add: feature_index(Role::Pawn, color, to, king_sq, perspective) as u16,
            }
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_queen_side(rook < king);
            let king_to = Square::from_coords(side.king_to_file(), king.rank());
            let rook_to = Square::from_coords(side.rook_to_file(), rook.rank());
            PerspectiveDelta::SubSubAddAdd {
                sub1: feature_index(Role::King, color, king, king_sq, perspective) as u16,
                sub2: feature_index(Role::Rook, color, rook, king_sq, perspective) as u16,
                add1: feature_index(Role::King, color, king_to, king_sq, perspective) as u16,
                add2: feature_index(Role::Rook, color, rook_to, king_sq, perspective) as u16,
            }
        }
        Move::Put { role, to } => PerspectiveDelta::Add {
            add: feature_index(role, color, to, king_sq, perspective) as u16,
        },
    }
}

#[inline]
fn compute_perspective_delta_fast(
    pos: &FastPos,
    mv: FastMove,
    king_sq: Square,
    perspective: Color,
) -> PerspectiveDelta {
    let color = pos.turn();
    let from = mv.from();
    let to = mv.to();
    if mv.is_castle() {
        let side = if mv.is_castle_ks() {
            CastlingSide::KingSide
        } else {
            CastlingSide::QueenSide
        };
        let king_to = side.king_to(color);
        let rook_to = side.rook_to(color);
        PerspectiveDelta::SubSubAddAdd {
            sub1: feature_index(Role::King, color, from, king_sq, perspective) as u16,
            sub2: feature_index(Role::Rook, color, to, king_sq, perspective) as u16,
            add1: feature_index(Role::King, color, king_to, king_sq, perspective) as u16,
            add2: feature_index(Role::Rook, color, rook_to, king_sq, perspective) as u16,
        }
    } else if mv.is_en_passant() {
        let cap_sq = Square::from_coords(to.file(), from.rank());
        PerspectiveDelta::SubSubAdd {
            sub1: feature_index(Role::Pawn, color, from, king_sq, perspective) as u16,
            sub2: feature_index(Role::Pawn, !color, cap_sq, king_sq, perspective) as u16,
            add: feature_index(Role::Pawn, color, to, king_sq, perspective) as u16,
        }
    } else {
        let role = pos.moved_role(mv);
        let new_role = mv.promotion_role().unwrap_or(role);
        let sub1 = feature_index(role, color, from, king_sq, perspective) as u16;
        let add = feature_index(new_role, color, to, king_sq, perspective) as u16;
        if let Some(cap_role) = pos.captured_role(mv) {
            let sub2 = feature_index(cap_role, !color, to, king_sq, perspective) as u16;
            PerspectiveDelta::SubSubAdd { sub1, sub2, add }
        } else {
            PerspectiveDelta::SubAdd { sub: sub1, add }
        }
    }
}

#[inline]
fn apply_perspective_delta(
    dst: &mut [i16; HIDDEN_SIZE],
    src: &[i16; HIDDEN_SIZE],
    delta: PerspectiveDelta,
    ft_weights: &[[i16; HIDDEN_SIZE]],
) {
    match delta {
        PerspectiveDelta::None => {}
        PerspectiveDelta::SubAdd { sub, add } => {
            simd::copy_sub_add_i16(
                dst,
                src,
                &ft_weights[usize::from(sub)],
                &ft_weights[usize::from(add)],
            );
        }
        PerspectiveDelta::SubSubAdd { sub1, sub2, add } => {
            simd::copy_sub_sub_add_i16(
                dst,
                src,
                &ft_weights[usize::from(sub1)],
                &ft_weights[usize::from(sub2)],
                &ft_weights[usize::from(add)],
            );
        }
        PerspectiveDelta::SubSubAddAdd {
            sub1,
            sub2,
            add1,
            add2,
        } => {
            simd::copy_sub_sub_add_add_i16(
                dst,
                src,
                &ft_weights[usize::from(sub1)],
                &ft_weights[usize::from(sub2)],
                &ft_weights[usize::from(add1)],
                &ft_weights[usize::from(add2)],
            );
        }
        PerspectiveDelta::Add { add } => {
            *dst = *src;
            simd::vec_add_i16(dst, &ft_weights[usize::from(add)]);
        }
    }
}

/// Lazy incremental NNUE accumulator stack with Finny tables for alpha-beta search.
///
/// Deferring fused SIMD updates until [`evaluate`](Self::evaluate) is called
/// ensures beta cut-nodes pay zero SIMD work, null moves reuse their parent's
/// accumulator slot via O(1) index indirection with zero copying, and king-bucket
/// or horizontal-mirror transitions refresh incrementally via the heap-allocated
/// Finny table cache (persisted across [`reset`](Self::reset) calls).
#[derive(Clone, Debug)]
pub struct AccumulatorStack {
    accs: Box<[Accumulator]>,
    plies: Box<[PlyMeta]>,
    finny: Box<FinnyTable>,
    ply: usize,
}

impl AccumulatorStack {
    /// Create a new accumulator stack initialized to `pos` at ply 0.
    #[must_use]
    pub fn new(pos: &Chess) -> Self {
        let w = &*WEIGHTS;
        let accs = vec![
            Accumulator {
                white: [0; HIDDEN_SIZE],
                black: [0; HIDDEN_SIZE],
                white_king: Square::E1,
                black_king: Square::E8,
                piece_count: 0,
            };
            STACK_CAPACITY
        ]
        .into_boxed_slice();
        let plies = vec![PlyMeta::default(); STACK_CAPACITY].into_boxed_slice();
        let finny = FinnyTable::new(&w.ft_biases);

        let mut stack = Self {
            accs,
            plies,
            finny,
            ply: 0,
        };
        stack.reset(pos);
        stack
    }

    /// Reset the stack to ply 0 and refresh the root accumulator for `pos`,
    /// reusing the warm Finny table cache across moves.
    pub fn reset(&mut self, pos: &Chess) {
        self.ply = 0;
        let board = pos.board();
        let w_king = board.king_of(Color::White).unwrap_or(Square::E1);
        let b_king = board.king_of(Color::Black).unwrap_or(Square::E8);
        let w = &*WEIGHTS;

        self.finny
            .refresh_perspective(board, Color::White, w_king, w, &mut self.accs[0].white);
        self.finny
            .refresh_perspective(board, Color::Black, b_king, w, &mut self.accs[0].black);
        self.accs[0].white_king = w_king;
        self.accs[0].black_king = b_king;
        self.accs[0].piece_count = board.occupied().count() as u8;

        self.plies[0] = PlyMeta {
            acc_idx: 0,
            dirty: [false, false],
            needs_refresh: [false, false],
            king_sq: [w_king, b_king],
            delta: [PerspectiveDelta::None, PerspectiveDelta::None],
        };
    }

    /// Create a new accumulator stack initialized to a [`FastPos`] at ply 0.
    #[must_use]
    pub(crate) fn new_fast(pos: &FastPos) -> Self {
        let w = &*WEIGHTS;
        let accs = vec![
            Accumulator {
                white: [0; HIDDEN_SIZE],
                black: [0; HIDDEN_SIZE],
                white_king: Square::E1,
                black_king: Square::E8,
                piece_count: 0,
            };
            STACK_CAPACITY
        ]
        .into_boxed_slice();
        let plies = vec![PlyMeta::default(); STACK_CAPACITY].into_boxed_slice();
        let finny = FinnyTable::new(&w.ft_biases);

        let mut stack = Self {
            accs,
            plies,
            finny,
            ply: 0,
        };
        stack.reset_fast(pos);
        stack
    }

    /// Reset the stack to ply 0 from `pos`, reusing the warm Finny table cache.
    pub(crate) fn reset_fast(&mut self, pos: &FastPos) {
        self.ply = 0;
        let w_king = pos.king_of(Color::White).unwrap_or(Square::E1);
        let b_king = pos.king_of(Color::Black).unwrap_or(Square::E8);
        let w = &*WEIGHTS;

        self.finny
            .refresh_perspective_fast(pos, Color::White, w_king, w, &mut self.accs[0].white);
        self.finny
            .refresh_perspective_fast(pos, Color::Black, b_king, w, &mut self.accs[0].black);
        self.accs[0].white_king = w_king;
        self.accs[0].black_king = b_king;
        self.accs[0].piece_count = pos.piece_count() as u8;

        self.plies[0] = PlyMeta {
            acc_idx: 0,
            dirty: [false, false],
            needs_refresh: [false, false],
            king_sq: [w_king, b_king],
            delta: [PerspectiveDelta::None, PerspectiveDelta::None],
        };
    }

    /// Record a [`FastMove`] transition from `prev_pos` lazily (O(1), zero SIMD work).
    #[inline]
    pub(crate) fn push_move_fast(&mut self, prev_pos: &FastPos, mv: FastMove) {
        let prev = self.ply;
        self.ply += 1;
        if self.ply < STACK_CAPACITY {
            let parent = self.plies[prev];
            let color = prev_pos.turn();
            let mover_idx = usize::from(color == Color::Black);

            debug_assert_eq!(prev_pos.king_of(Color::White), Some(parent.king_sq[0]));
            debug_assert_eq!(prev_pos.king_of(Color::Black), Some(parent.king_sq[1]));

            let mut king_sq = parent.king_sq;
            if mv.is_castle() {
                let side = if mv.is_castle_ks() {
                    CastlingSide::KingSide
                } else {
                    CastlingSide::QueenSide
                };
                king_sq[mover_idx] = side.king_to(color);
            } else if prev_pos.moved_role(mv) == Role::King {
                king_sq[mover_idx] = mv.to();
            }

            let mut needs_refresh = [false; 2];
            if king_sq[mover_idx] != parent.king_sq[mover_idx] {
                needs_refresh[mover_idx] =
                    perspective_king_changed(parent.king_sq[mover_idx], king_sq[mover_idx], color);
            }

            let w_delta = if needs_refresh[0] {
                PerspectiveDelta::None
            } else {
                compute_perspective_delta_fast(prev_pos, mv, king_sq[0], Color::White)
            };
            let b_delta = if needs_refresh[1] {
                PerspectiveDelta::None
            } else {
                compute_perspective_delta_fast(prev_pos, mv, king_sq[1], Color::Black)
            };

            self.plies[self.ply] = PlyMeta {
                acc_idx: self.ply as u16,
                dirty: [true, true],
                needs_refresh,
                king_sq,
                delta: [w_delta, b_delta],
            };
        }
    }

    /// Record a move transition from `prev_pos` lazily (O(1), zero SIMD work).
    #[inline]
    pub fn push_move(&mut self, prev_pos: &Chess, mv: &Move) {
        let prev = self.ply;
        self.ply += 1;
        if self.ply < STACK_CAPACITY {
            let parent = self.plies[prev];
            let color = prev_pos.turn();
            let mover_idx = usize::from(color == Color::Black);

            debug_assert_eq!(
                prev_pos.board().king_of(Color::White),
                Some(parent.king_sq[0])
            );
            debug_assert_eq!(
                prev_pos.board().king_of(Color::Black),
                Some(parent.king_sq[1])
            );

            let mut king_sq = parent.king_sq;
            match *mv {
                Move::Normal {
                    role: Role::King,
                    to,
                    ..
                }
                | Move::Put {
                    role: Role::King,
                    to,
                } => {
                    king_sq[mover_idx] = to;
                }
                Move::Castle { king, rook } => {
                    let side = CastlingSide::from_queen_side(rook < king);
                    king_sq[mover_idx] = Square::from_coords(side.king_to_file(), king.rank());
                }
                _ => {}
            }

            let mut needs_refresh = [false; 2];
            if king_sq[mover_idx] != parent.king_sq[mover_idx] {
                needs_refresh[mover_idx] =
                    perspective_king_changed(parent.king_sq[mover_idx], king_sq[mover_idx], color);
            }

            let w_delta = if needs_refresh[0] {
                PerspectiveDelta::None
            } else {
                compute_perspective_delta(color, mv, king_sq[0], Color::White)
            };
            let b_delta = if needs_refresh[1] {
                PerspectiveDelta::None
            } else {
                compute_perspective_delta(color, mv, king_sq[1], Color::Black)
            };

            self.plies[self.ply] = PlyMeta {
                acc_idx: self.ply as u16,
                dirty: [true, true],
                needs_refresh,
                king_sq,
                delta: [w_delta, b_delta],
            };
        }
    }

    /// Record a null-move transition in O(1) with zero accumulator copy.
    #[inline]
    pub fn push_null(&mut self) {
        let prev = self.ply;
        self.ply += 1;
        if self.ply < STACK_CAPACITY {
            let parent = self.plies[prev];
            self.plies[self.ply] = PlyMeta {
                acc_idx: parent.acc_idx,
                dirty: parent.dirty,
                needs_refresh: [false, false],
                king_sq: parent.king_sq,
                delta: [PerspectiveDelta::None, PerspectiveDelta::None],
            };
        }
    }

    /// Undo the most recent [`push_move`](Self::push_move) or [`push_null`](Self::push_null) in O(1).
    #[inline]
    pub fn pop(&mut self) {
        debug_assert!(self.ply > 0, "AccumulatorStack::pop called at root ply");
        if self.ply > 0 {
            self.ply -= 1;
        }
    }

    /// Evaluate the current position with endgame draw scaling applied,
    /// without 50-move (`halfmoves`) dampening.
    ///
    /// Invariant to `pos.halfmoves()` and therefore safe to cache in the
    /// transposition table.
    #[must_use]
    #[inline]
    pub(crate) fn evaluate_raw(&mut self, pos: &Chess) -> i32 {
        if is_insufficient_material(pos) {
            return 0;
        }
        let raw = if self.ply >= STACK_CAPACITY {
            evaluate(pos)
        } else {
            let dirty = self.plies[self.ply].dirty;
            if dirty[0] {
                self.materialize_perspective(pos, 0);
            }
            if dirty[1] {
                self.materialize_perspective(pos, 1);
            }
            let acc_idx = usize::from(self.plies[self.ply].acc_idx);
            let bucket = output_bucket(pos.board().occupied().count());
            self.accs[acc_idx].evaluate_bucket(pos.turn(), bucket)
        };
        adjust_endgame(pos, raw)
    }

    /// Evaluate a [`FastPos`] with endgame draw scaling applied, without 50-move dampening.
    #[must_use]
    #[inline]
    pub(crate) fn evaluate_raw_fast(&mut self, pos: &FastPos) -> i32 {
        if pos.is_insufficient_material() {
            return 0;
        }
        let raw = if self.ply >= STACK_CAPACITY {
            evaluate_fast(pos)
        } else {
            let dirty = self.plies[self.ply].dirty;
            if dirty[0] {
                self.materialize_perspective_fast(pos, 0);
            }
            if dirty[1] {
                self.materialize_perspective_fast(pos, 1);
            }
            let acc_idx = usize::from(self.plies[self.ply].acc_idx);
            let bucket = output_bucket(pos.piece_count());
            self.accs[acc_idx].evaluate_bucket(pos.turn(), bucket)
        };
        adjust_endgame_fast(pos, raw)
    }

    /// Evaluate the current position in centipawns from `pos.turn()`, matching
    /// `Evaluator::with_backend(EvalKind::Nnue).evaluate(pos)` bit-for-bit.
    ///
    /// Short-circuits insufficient-material draws to `0`, materializes only dirty
    /// ancestor plies (or refreshes via the Finny table on king-bucket/mirror changes),
    /// applies endgame draw scaling and 50-move dampening, and clamps to `[-MAX_EVAL, MAX_EVAL]`.
    #[must_use]
    #[inline]
    pub fn evaluate(&mut self, pos: &Chess) -> i32 {
        apply_rule50_dampening(self.evaluate_raw(pos), pos.halfmoves())
    }

    fn materialize_perspective(&mut self, pos: &Chess, persp_idx: usize) {
        let cur = self.ply;
        // Ply 0 is always clean, so first_dirty >= 1.
        let mut first_dirty = cur;
        let mut requires_refresh = self.plies[cur].needs_refresh[persp_idx];

        while !requires_refresh && first_dirty > 0 && self.plies[first_dirty - 1].dirty[persp_idx] {
            first_dirty -= 1;
            if self.plies[first_dirty].needs_refresh[persp_idx] {
                requires_refresh = true;
            }
        }

        let w = &*WEIGHTS;

        if requires_refresh {
            let perspective = if persp_idx == 0 {
                Color::White
            } else {
                Color::Black
            };
            let acc_idx = usize::from(self.plies[cur].acc_idx);
            let king_sq = self.plies[cur].king_sq[persp_idx];
            debug_assert_eq!(pos.board().king_of(perspective), Some(king_sq));

            let dst = if persp_idx == 0 {
                self.accs[acc_idx].white_king = king_sq;
                &mut self.accs[acc_idx].white
            } else {
                self.accs[acc_idx].black_king = king_sq;
                &mut self.accs[acc_idx].black
            };
            self.finny
                .refresh_perspective(pos.board(), perspective, king_sq, w, dst);

            // Mark cur clean plus any contiguous preceding null-move chain sharing `acc_idx`.
            let mut p = cur;
            loop {
                self.plies[p].dirty[persp_idx] = false;
                if p == 0 || usize::from(self.plies[p - 1].acc_idx) != acc_idx {
                    break;
                }
                p -= 1;
            }
            return;
        }

        for p in first_dirty..=cur {
            let meta = self.plies[p];
            if !meta.dirty[persp_idx] {
                continue;
            }
            let delta = meta.delta[persp_idx];
            if !matches!(delta, PerspectiveDelta::None) {
                let src_idx = usize::from(self.plies[p - 1].acc_idx);
                let dst_idx = usize::from(meta.acc_idx);
                debug_assert!(src_idx < dst_idx);
                let (left, right) = self.accs.split_at_mut(dst_idx);
                let (src_slice, dst_slice) = if persp_idx == 0 {
                    right[0].white_king = meta.king_sq[0];
                    (&left[src_idx].white, &mut right[0].white)
                } else {
                    right[0].black_king = meta.king_sq[1];
                    (&left[src_idx].black, &mut right[0].black)
                };
                apply_perspective_delta(dst_slice, src_slice, delta, &w.ft_weights);
            }
            self.plies[p].dirty[persp_idx] = false;
        }
    }

    fn materialize_perspective_fast(&mut self, pos: &FastPos, persp_idx: usize) {
        let cur = self.ply;
        let mut first_dirty = cur;
        let mut requires_refresh = self.plies[cur].needs_refresh[persp_idx];

        while !requires_refresh && first_dirty > 0 && self.plies[first_dirty - 1].dirty[persp_idx] {
            first_dirty -= 1;
            if self.plies[first_dirty].needs_refresh[persp_idx] {
                requires_refresh = true;
            }
        }

        let w = &*WEIGHTS;

        if requires_refresh {
            let perspective = if persp_idx == 0 {
                Color::White
            } else {
                Color::Black
            };
            let acc_idx = usize::from(self.plies[cur].acc_idx);
            let king_sq = self.plies[cur].king_sq[persp_idx];
            debug_assert_eq!(pos.king_of(perspective), Some(king_sq));

            let dst = if persp_idx == 0 {
                self.accs[acc_idx].white_king = king_sq;
                &mut self.accs[acc_idx].white
            } else {
                self.accs[acc_idx].black_king = king_sq;
                &mut self.accs[acc_idx].black
            };
            self.finny
                .refresh_perspective_fast(pos, perspective, king_sq, w, dst);

            let mut p = cur;
            loop {
                self.plies[p].dirty[persp_idx] = false;
                if p == 0 || usize::from(self.plies[p - 1].acc_idx) != acc_idx {
                    break;
                }
                p -= 1;
            }
            return;
        }

        for p in first_dirty..=cur {
            let meta = self.plies[p];
            if !meta.dirty[persp_idx] {
                continue;
            }
            let delta = meta.delta[persp_idx];
            if !matches!(delta, PerspectiveDelta::None) {
                let src_idx = usize::from(self.plies[p - 1].acc_idx);
                let dst_idx = usize::from(meta.acc_idx);
                debug_assert!(src_idx < dst_idx);
                let (left, right) = self.accs.split_at_mut(dst_idx);
                let (src_slice, dst_slice) = if persp_idx == 0 {
                    right[0].white_king = meta.king_sq[0];
                    (&left[src_idx].white, &mut right[0].white)
                } else {
                    right[0].black_king = meta.king_sq[1];
                    (&left[src_idx].black, &mut right[0].black)
                };
                apply_perspective_delta(dst_slice, src_slice, delta, &w.ft_weights);
            }
            self.plies[p].dirty[persp_idx] = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::eval::{EvalKind, Evaluator};

    #[test]
    fn alignment_and_layout_constants() {
        assert_eq!(align_of::<NnueWeights>(), 64);
        assert_eq!(align_of::<Accumulator>(), 64);
        assert_eq!(align_of::<FinnyEntry>(), 64);
        assert_eq!(TOTAL_INPUTS, 768 * 8);
        assert_eq!(V2_PAYLOAD_BYTES, 6_308_896);
        assert_eq!(V2_PADDED_BYTES, 6_308_928);
        assert!(default_weights().l1w_fits_i16());
    }

    #[test]
    fn stack_lazy_dirty_flag_and_null_move_indirection() {
        let start = Chess::default();
        let mut stack = AccumulatorStack::new(&start);
        assert_eq!(stack.plies[0].dirty, [false, false]);
        assert_eq!(stack.plies[0].acc_idx, 0);

        let e2e4 = Move::Normal {
            role: Role::Pawn,
            from: Square::E2,
            capture: None,
            to: Square::E4,
            promotion: None,
        };
        let after_e4 = start.clone().play(&e2e4).unwrap();

        // Pushing a move does not materialize immediately.
        stack.push_move(&start, &e2e4);
        assert_eq!(stack.plies[1].dirty, [true, true]);
        assert_eq!(stack.plies[1].acc_idx, 1);

        // Null move shares parent's acc_idx and inherits dirty flags.
        stack.push_null();
        assert_eq!(stack.plies[2].acc_idx, 1);
        assert_eq!(stack.plies[2].dirty, [true, true]);

        // Evaluating at ply 2 materializes ply 1 and marks both plies clean.
        let after_null = after_e4.clone().swap_turn().unwrap();
        let ev = Evaluator::with_backend(EvalKind::Nnue);
        assert_eq!(stack.evaluate(&after_null), ev.evaluate(&after_null));
        assert_eq!(stack.plies[1].dirty, [false, false]);
        assert_eq!(stack.plies[2].dirty, [false, false]);
        let expected_acc = Accumulator::from_position(&after_e4);
        assert_eq!(stack.accs[1].white, expected_acc.white);
        assert_eq!(stack.accs[1].black, expected_acc.black);

        // Popping back to ply 1 preserves the materialized accumulator.
        stack.pop();
        assert_eq!(stack.plies[1].dirty, [false, false]);
        assert_eq!(stack.evaluate(&after_e4), ev.evaluate(&after_e4));

        // Another null move from clean ply 1 is immediately clean and zero-copy.
        stack.push_null();
        assert_eq!(stack.plies[2].acc_idx, 1);
        assert_eq!(stack.plies[2].dirty, [false, false]);
        assert_eq!(stack.evaluate(&after_null), ev.evaluate(&after_null));

        stack.pop();
        stack.pop();
        assert_eq!(stack.ply, 0);
        assert_eq!(stack.evaluate(&start), ev.evaluate(&start));
    }

    #[test]
    fn stack_finny_lazy_refresh_with_null_moves_and_sibling_pops() {
        use shakmaty::{CastlingMode, fen::Fen};

        let ev = Evaluator::with_backend(EvalKind::Nnue);
        // White king on e1 (bucket 3, mirrored) can castle kingside (g1: bucket 1, mirrored),
        // castle queenside (c1: bucket 2, unmirrored), or step to d1 (bucket 3, unmirrored).
        let root: Chess = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut stack = AccumulatorStack::new(&root);

        // Push O-O-O (crosses BOTH bucket 3->2 AND mirror true->false for White; Black incremental).
        let ooo = root
            .legal_moves()
            .into_iter()
            .find(|m| {
                matches!(
                    m,
                    Move::Castle {
                        king: Square::E1,
                        rook: Square::A1
                    }
                )
            })
            .unwrap();
        let p1 = root.clone().play(&ooo).unwrap();
        stack.push_move(&root, &ooo);
        assert!(stack.plies[1].needs_refresh[0]);
        assert!(!stack.plies[1].needs_refresh[1]);

        // Push null move while ply 1 is still dirty, then evaluate at ply 2.
        let p2_null = p1.clone().swap_turn().unwrap();
        stack.push_null();
        assert_eq!(stack.evaluate(&p2_null), ev.evaluate(&p2_null));
        assert_eq!(stack.plies[1].dirty, [false, false]);
        assert_eq!(stack.plies[2].dirty, [false, false]);

        stack.pop(); // back to ply 1 (clean!)
        assert_eq!(stack.evaluate(&p1), ev.evaluate(&p1));
        stack.pop(); // back to root

        // Push O-O (stays dirty), then Black O-O-O (stays dirty), then White pawn move, evaluate at ply 3.
        let oo_w = root
            .legal_moves()
            .into_iter()
            .find(|m| {
                matches!(
                    m,
                    Move::Castle {
                        king: Square::E1,
                        rook: Square::H1
                    }
                )
            })
            .unwrap();
        let after_oo_w = root.clone().play(&oo_w).unwrap();
        stack.push_move(&root, &oo_w);

        let ooo_b = after_oo_w
            .legal_moves()
            .into_iter()
            .find(|m| {
                matches!(
                    m,
                    Move::Castle {
                        king: Square::E8,
                        rook: Square::A8
                    }
                )
            })
            .unwrap();
        let after_ooo_b = after_oo_w.clone().play(&ooo_b).unwrap();
        stack.push_move(&after_oo_w, &ooo_b);

        let a2a3 = Move::Normal {
            role: Role::Pawn,
            from: Square::A2,
            capture: None,
            to: Square::A3,
            promotion: None,
        };
        let after_a3 = after_ooo_b.clone().play(&a2a3).unwrap();
        stack.push_move(&after_ooo_b, &a2a3);

        assert_eq!(stack.evaluate(&after_a3), ev.evaluate(&after_a3));
        // Pop back to ply 2 (still dirty for White and Black) and evaluate!
        stack.pop();
        assert_eq!(stack.evaluate(&after_ooo_b), ev.evaluate(&after_ooo_b));
        // Pop back to ply 1 (still dirty for White) and evaluate!
        stack.pop();
        assert_eq!(stack.evaluate(&after_oo_w), ev.evaluate(&after_oo_w));
        stack.pop();
        assert_eq!(stack.evaluate(&root), ev.evaluate(&root));
    }

    #[test]
    fn stack_overflow_beyond_capacity_falls_back_safely() {
        let ev = Evaluator::with_backend(EvalKind::Nnue);
        let mut pos = Chess::default();
        let mut stack = AccumulatorStack::new(&pos);

        let moves = [
            Move::Normal {
                role: Role::Knight,
                from: Square::G1,
                capture: None,
                to: Square::F3,
                promotion: None,
            },
            Move::Normal {
                role: Role::Knight,
                from: Square::G8,
                capture: None,
                to: Square::F6,
                promotion: None,
            },
            Move::Normal {
                role: Role::Knight,
                from: Square::F3,
                capture: None,
                to: Square::G1,
                promotion: None,
            },
            Move::Normal {
                role: Role::Knight,
                from: Square::F6,
                capture: None,
                to: Square::G8,
                promotion: None,
            },
        ];

        let mut positions = vec![pos.clone()];
        let total_pushes = STACK_CAPACITY + 10;
        for step in 0..total_pushes {
            let mv = &moves[step % moves.len()];
            stack.push_move(&pos, mv);
            pos = pos.play(mv).unwrap();
            positions.push(pos.clone());

            if step + 1 >= STACK_CAPACITY - 2 {
                assert_eq!(
                    stack.evaluate(&pos),
                    ev.evaluate(&pos),
                    "mismatch at ply {}",
                    step + 1,
                );
            }
        }

        // Pop back into cached range and verify incremental evaluation resumes cleanly.
        for ply in (0..total_pushes).rev() {
            stack.pop();
            if ply >= STACK_CAPACITY - 2 || ply == 0 {
                assert_eq!(
                    stack.evaluate(&positions[ply]),
                    ev.evaluate(&positions[ply]),
                    "mismatch after pop to ply {ply}",
                );
            }
        }
    }

    #[test]
    fn fast_and_safe_screlu_pair_dispatch_match_bit_for_bit() {
        let pos = Chess::default();
        let fast_w = default_weights().clone();
        assert!(fast_w.l1w_fits_i16());

        let mut safe_w = fast_w.clone();
        safe_w.l1w_fits_i16 = false;
        assert_eq!(fast_w.evaluate(&pos), safe_w.evaluate(&pos));

        let e4 = Move::Normal {
            role: Role::Pawn,
            from: Square::E2,
            capture: None,
            to: Square::E4,
            promotion: None,
        };
        let after_e4 = pos.play(&e4).unwrap();
        assert_eq!(fast_w.evaluate(&after_e4), safe_w.evaluate(&after_e4));
    }
}
