//! Quantized NNUE evaluation with SIMD acceleration.
//!
//! **Architecture**: `(768 -> HIDDEN_SIZE) x 2 -> 1` with `SCReLU` activation.
//!
//! **Quantization** (`bullet_lib` compatible):
//! - Feature layer: `i16` weights/biases at scale `QA = 255`
//! - Output layer: `i16` weights at scale `QB = 64`, `i32` bias at scale `QA * QB`
//!
//! **Binary format** (`net.bin`, little-endian, optional 64-byte trailing padding):
//! ```text
//! l0w : i16 x (INPUT_SIZE x HIDDEN_SIZE)   feature-major [feature][hidden]
//! l0b : i16 x HIDDEN_SIZE                  feature biases
//! l1w : i16 x (2 x HIDDEN_SIZE)            output weights [us ++ them]
//! l1b : i32 x 1                            output bias
//! ```
//!
//! Trained with `cargo run --bin train_nnue --features train --release`.

mod simd;

use std::sync::LazyLock;

use shakmaty::{Chess, Color, Position, Role, Square};

/// Number of `Chess768` input features (`64 squares x 6 piece types x 2 colors`).
pub const INPUT_SIZE: usize = 768;

/// Number of neurons per perspective in the hidden layer.
pub const HIDDEN_SIZE: usize = 256;

/// Feature-layer quantization scale.
pub const QA: i16 = 255;

/// Output-layer weight quantization scale.
pub const QB: i16 = 64;

/// Sigmoid-logit to centipawn conversion factor.
pub const EVAL_SCALE: i32 = 400;

static NET_DATA: &[u8] = include_bytes!("net.bin");

struct NnueWeights {
    /// Feature weights in feature-major `[INPUT_SIZE][HIDDEN_SIZE]` order:
    /// activating feature `f` adds `ft_weights[f]` directly to the accumulator.
    ft_weights: Box<[[i16; HIDDEN_SIZE]]>,

    /// Feature biases `[HIDDEN_SIZE]`.
    ft_biases: [i16; HIDDEN_SIZE],

    /// Output weights `[2 * HIDDEN_SIZE]`: `[..HIDDEN_SIZE]` for side to move,
    /// `[HIDDEN_SIZE..]` for opponent.
    out_weights: [i16; 2 * HIDDEN_SIZE],

    /// Output bias at scale `QA * QB`.
    out_bias: i32,
}

static WEIGHTS: LazyLock<NnueWeights> = LazyLock::new(load_weights);

fn load_weights() -> NnueWeights {
    const EXPECTED_BYTES: usize =
        INPUT_SIZE * HIDDEN_SIZE * 2 + HIDDEN_SIZE * 2 + 2 * HIDDEN_SIZE * 2 + 4;

    assert!(
        NET_DATA.len() >= EXPECTED_BYTES,
        "NNUE net.bin too small: expected at least {EXPECTED_BYTES} bytes, got {}",
        NET_DATA.len(),
    );

    let mut cursor = NET_DATA;

    let mut ft_weights = vec![[0i16; HIDDEN_SIZE]; INPUT_SIZE].into_boxed_slice();
    for row in &mut ft_weights {
        read_i16_into(&mut cursor, row);
    }

    let mut ft_biases = [0i16; HIDDEN_SIZE];
    read_i16_into(&mut cursor, &mut ft_biases);

    let mut out_weights = [0i16; 2 * HIDDEN_SIZE];
    read_i16_into(&mut cursor, &mut out_weights);

    let out_bias = i32::from_le_bytes([cursor[0], cursor[1], cursor[2], cursor[3]]);

    NnueWeights {
        ft_weights,
        ft_biases,
        out_weights,
        out_bias,
    }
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

/// Map `(role, piece_color, square)` to a `Chess768` feature index in `[0, 768)`.
///
/// Layout: `color_offset + piece_type * 64 + sq`, where `color_offset` is `0`
/// for own pieces and `384` for opponent pieces, and squares are rank-mirrored
/// (`^ 56`) for Black's perspective.
#[inline]
fn feature_index(role: Role, piece_color: Color, square: Square, perspective: Color) -> usize {
    let sq = match perspective {
        Color::White => square as usize,
        Color::Black => (square as usize) ^ 56,
    };
    let piece_type = match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    };
    let color_offset = if piece_color == perspective { 0 } else { 384 };
    color_offset + piece_type * 64 + sq
}

/// Dual-perspective NNUE hidden-layer accumulator (`[White, Black]`).
///
/// Stack-allocated and 32-byte aligned for SIMD. Supports both full refresh
/// from a [`Chess`] position and incremental feature updates.
#[repr(align(32))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accumulator {
    white: [i16; HIDDEN_SIZE],
    black: [i16; HIDDEN_SIZE],
}

impl Accumulator {
    /// Accumulator initialized to feature biases (no active pieces).
    #[must_use]
    pub fn empty() -> Self {
        let biases = WEIGHTS.ft_biases;
        Self {
            white: biases,
            black: biases,
        }
    }

    /// Build an accumulator from scratch for `pos`.
    #[must_use]
    pub fn from_position(pos: &Chess) -> Self {
        let mut acc = Self {
            white: [0; HIDDEN_SIZE],
            black: [0; HIDDEN_SIZE],
        };
        acc.refresh(pos);
        acc
    }

    /// Recompute both perspectives from `pos`.
    pub fn refresh(&mut self, pos: &Chess) {
        let board = pos.board();
        let mut white_features = [0usize; 64];
        let mut black_features = [0usize; 64];
        let mut count = 0usize;

        for sq in board.occupied() {
            if let Some(piece) = board.piece_at(sq) {
                white_features[count] = feature_index(piece.role, piece.color, sq, Color::White);
                black_features[count] = feature_index(piece.role, piece.color, sq, Color::Black);
                count += 1;
            }
        }

        let w = &*WEIGHTS;
        simd::accumulate_features(
            &mut self.white,
            &w.ft_biases,
            &w.ft_weights,
            &white_features[..count],
        );
        simd::accumulate_features(
            &mut self.black,
            &w.ft_biases,
            &w.ft_weights,
            &black_features[..count],
        );
    }

    /// Incrementally activate `(role, color)` on `sq` for both perspectives.
    pub fn add_piece(&mut self, role: Role, color: Color, sq: Square) {
        let w = &*WEIGHTS;
        let wf = feature_index(role, color, sq, Color::White);
        let bf = feature_index(role, color, sq, Color::Black);
        simd::vec_add_i16(&mut self.white, &w.ft_weights[wf]);
        simd::vec_add_i16(&mut self.black, &w.ft_weights[bf]);
    }

    /// Incrementally deactivate `(role, color)` on `sq` for both perspectives.
    pub fn remove_piece(&mut self, role: Role, color: Color, sq: Square) {
        let w = &*WEIGHTS;
        let wf = feature_index(role, color, sq, Color::White);
        let bf = feature_index(role, color, sq, Color::Black);
        simd::vec_sub_i16(&mut self.white, &w.ft_weights[wf]);
        simd::vec_sub_i16(&mut self.black, &w.ft_weights[bf]);
    }

    /// Evaluate the output layer for `turn` (side to move) in centipawns.
    #[must_use]
    pub fn evaluate(&self, turn: Color) -> i32 {
        let (us, them) = match turn {
            Color::White => (&self.white, &self.black),
            Color::Black => (&self.black, &self.white),
        };

        let w = &*WEIGHTS;
        let us_dot = simd::screlu_dot(us, &w.out_weights[..HIDDEN_SIZE]);
        let them_dot = simd::screlu_dot(them, &w.out_weights[HIDDEN_SIZE..]);

        // us_dot and them_dot are at scale QA^2 * QB.
        // out_bias is at scale QA * QB — scale by QA to match.
        let raw = us_dot + them_dot + i64::from(w.out_bias) * i64::from(QA);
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
    Accumulator::from_position(pos).evaluate(pos.turn())
}
