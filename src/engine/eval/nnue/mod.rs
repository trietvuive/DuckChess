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
//! Trained with `cargo run --bin train_nnue --release --features train-cuda`
//! (or `--features train-rocm` / `--features train-metal`).

mod simd;

use std::sync::LazyLock;

use shakmaty::{CastlingSide, Chess, Color, Move, Position, Role, Square};

use super::{adjust_endgame, apply_rule50_dampening, is_insufficient_material};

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

/// Number of plies cached incrementally in [`AccumulatorStack`].
///
/// Plies beyond this capacity safely fall back to full-refresh evaluation
/// without panicking or corrupting cached ancestors.
const STACK_CAPACITY: usize = 256;

/// Precomputed `Chess768` feature-index delta for a single move transition.
#[derive(Clone, Copy, Debug, Default)]
enum MoveDelta {
    /// No board change (root or null move).
    #[default]
    None,
    /// Quiet move or non-capture promotion: 1 feature removed, 1 added.
    SubAdd {
        w_sub: u16,
        w_add: u16,
        b_sub: u16,
        b_add: u16,
    },
    /// Capture, capture-promotion, or en passant: 2 features removed, 1 added.
    SubSubAdd {
        w_sub1: u16,
        w_sub2: u16,
        w_add: u16,
        b_sub1: u16,
        b_sub2: u16,
        b_add: u16,
    },
    /// Castling: 2 features removed (king + rook), 2 added (castled king + rook).
    SubSubAddAdd {
        w_sub1: u16,
        w_sub2: u16,
        w_add1: u16,
        w_add2: u16,
        b_sub1: u16,
        b_sub2: u16,
        b_add1: u16,
        b_add2: u16,
    },
    /// Piece placement (`Move::Put`): 1 feature added.
    Add { w_add: u16, b_add: u16 },
}

/// Compact per-ply metadata kept separate from `1 KiB` accumulators so push/pop
/// traffic on un-evaluated cut-nodes stays hot in L1 cache.
#[derive(Clone, Copy, Debug, Default)]
struct PlyMeta {
    /// Index into `AccumulatorStack::accs` holding (or destined to hold) this ply.
    acc_idx: u16,
    /// Whether `accs[acc_idx]` still needs to be materialized from its parent ply.
    dirty: bool,
    /// Incremental feature delta from ply `p - 1` to ply `p`.
    delta: MoveDelta,
}

#[inline]
fn compute_delta(color: Color, mv: &Move) -> MoveDelta {
    match *mv {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            let new_role = promotion.unwrap_or(role);
            let w_sub1 = feature_index(role, color, from, Color::White) as u16;
            let b_sub1 = feature_index(role, color, from, Color::Black) as u16;
            let w_add = feature_index(new_role, color, to, Color::White) as u16;
            let b_add = feature_index(new_role, color, to, Color::Black) as u16;

            if let Some(cap_role) = capture {
                let w_sub2 = feature_index(cap_role, !color, to, Color::White) as u16;
                let b_sub2 = feature_index(cap_role, !color, to, Color::Black) as u16;
                MoveDelta::SubSubAdd {
                    w_sub1,
                    w_sub2,
                    w_add,
                    b_sub1,
                    b_sub2,
                    b_add,
                }
            } else {
                MoveDelta::SubAdd {
                    w_sub: w_sub1,
                    w_add,
                    b_sub: b_sub1,
                    b_add,
                }
            }
        }
        Move::EnPassant { from, to } => {
            let cap_sq = Square::from_coords(to.file(), from.rank());
            MoveDelta::SubSubAdd {
                w_sub1: feature_index(Role::Pawn, color, from, Color::White) as u16,
                w_sub2: feature_index(Role::Pawn, !color, cap_sq, Color::White) as u16,
                w_add: feature_index(Role::Pawn, color, to, Color::White) as u16,
                b_sub1: feature_index(Role::Pawn, color, from, Color::Black) as u16,
                b_sub2: feature_index(Role::Pawn, !color, cap_sq, Color::Black) as u16,
                b_add: feature_index(Role::Pawn, color, to, Color::Black) as u16,
            }
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_queen_side(rook < king);
            let king_to = Square::from_coords(side.king_to_file(), king.rank());
            let rook_to = Square::from_coords(side.rook_to_file(), rook.rank());
            MoveDelta::SubSubAddAdd {
                w_sub1: feature_index(Role::King, color, king, Color::White) as u16,
                w_sub2: feature_index(Role::Rook, color, rook, Color::White) as u16,
                w_add1: feature_index(Role::King, color, king_to, Color::White) as u16,
                w_add2: feature_index(Role::Rook, color, rook_to, Color::White) as u16,
                b_sub1: feature_index(Role::King, color, king, Color::Black) as u16,
                b_sub2: feature_index(Role::Rook, color, rook, Color::Black) as u16,
                b_add1: feature_index(Role::King, color, king_to, Color::Black) as u16,
                b_add2: feature_index(Role::Rook, color, rook_to, Color::Black) as u16,
            }
        }
        Move::Put { role, to } => MoveDelta::Add {
            w_add: feature_index(role, color, to, Color::White) as u16,
            b_add: feature_index(role, color, to, Color::Black) as u16,
        },
    }
}

/// Lazy incremental NNUE accumulator stack for alpha-beta search.
///
/// Deferring fused SIMD updates until [`evaluate`](Self::evaluate) is called
/// ensures beta cut-nodes pay zero SIMD work, while null moves reuse their
/// parent's accumulator slot via O(1) index indirection with zero copying.
#[derive(Clone, Debug)]
pub struct AccumulatorStack {
    accs: Box<[Accumulator]>,
    plies: Box<[PlyMeta]>,
    ply: usize,
}

impl AccumulatorStack {
    /// Create a new accumulator stack initialized to `pos` at ply 0.
    #[must_use]
    pub fn new(pos: &Chess) -> Self {
        let mut accs = vec![
            Accumulator {
                white: [0; HIDDEN_SIZE],
                black: [0; HIDDEN_SIZE],
            };
            STACK_CAPACITY
        ]
        .into_boxed_slice();
        accs[0].refresh(pos);

        let mut plies = vec![PlyMeta::default(); STACK_CAPACITY].into_boxed_slice();
        plies[0] = PlyMeta {
            acc_idx: 0,
            dirty: false,
            delta: MoveDelta::None,
        };

        Self {
            accs,
            plies,
            ply: 0,
        }
    }

    /// Reset the stack to ply 0 and refresh the root accumulator for `pos`.
    pub fn reset(&mut self, pos: &Chess) {
        self.ply = 0;
        self.accs[0].refresh(pos);
        self.plies[0] = PlyMeta {
            acc_idx: 0,
            dirty: false,
            delta: MoveDelta::None,
        };
    }

    /// Record a move transition from `prev_pos` lazily (O(1), zero SIMD work).
    #[inline]
    pub fn push_move(&mut self, prev_pos: &Chess, mv: &Move) {
        self.ply += 1;
        if self.ply < STACK_CAPACITY {
            self.plies[self.ply] = PlyMeta {
                acc_idx: self.ply as u16,
                dirty: true,
                delta: compute_delta(prev_pos.turn(), mv),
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
                delta: MoveDelta::None,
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
            if self.plies[self.ply].dirty {
                self.materialize();
            }
            let acc_idx = usize::from(self.plies[self.ply].acc_idx);
            self.accs[acc_idx].evaluate(pos.turn())
        };
        adjust_endgame(pos, raw)
    }

    /// Evaluate the current position in centipawns from `pos.turn()`, matching
    /// `Evaluator::with_backend(EvalKind::Nnue).evaluate(pos)` bit-for-bit.
    ///
    /// Short-circuits insufficient-material draws to `0`, materializes only dirty
    /// ancestor plies up to the current ply, applies endgame draw scaling and
    /// 50-move dampening, and clamps to `[-MAX_EVAL, MAX_EVAL]`.
    #[must_use]
    #[inline]
    pub fn evaluate(&mut self, pos: &Chess) -> i32 {
        apply_rule50_dampening(self.evaluate_raw(pos), pos.halfmoves())
    }

    fn materialize(&mut self) {
        let cur = self.ply;
        // Ply 0 is always clean, so first_dirty >= 1.
        let mut first_dirty = cur;
        while first_dirty > 0 && self.plies[first_dirty - 1].dirty {
            first_dirty -= 1;
        }

        let w = &*WEIGHTS;
        for p in first_dirty..=cur {
            let meta = self.plies[p];
            if !meta.dirty {
                continue;
            }
            match meta.delta {
                MoveDelta::None => {
                    // Null move shares its parent's acc_idx, which was just materialized.
                }
                MoveDelta::SubAdd {
                    w_sub,
                    w_add,
                    b_sub,
                    b_add,
                } => {
                    let src_idx = usize::from(self.plies[p - 1].acc_idx);
                    let dst_idx = usize::from(meta.acc_idx);
                    debug_assert!(src_idx < dst_idx);
                    let (left, right) = self.accs.split_at_mut(dst_idx);
                    let src = &left[src_idx];
                    let dst = &mut right[0];
                    simd::copy_sub_add_i16(
                        &mut dst.white,
                        &src.white,
                        &w.ft_weights[usize::from(w_sub)],
                        &w.ft_weights[usize::from(w_add)],
                    );
                    simd::copy_sub_add_i16(
                        &mut dst.black,
                        &src.black,
                        &w.ft_weights[usize::from(b_sub)],
                        &w.ft_weights[usize::from(b_add)],
                    );
                }
                MoveDelta::SubSubAdd {
                    w_sub1,
                    w_sub2,
                    w_add,
                    b_sub1,
                    b_sub2,
                    b_add,
                } => {
                    let src_idx = usize::from(self.plies[p - 1].acc_idx);
                    let dst_idx = usize::from(meta.acc_idx);
                    debug_assert!(src_idx < dst_idx);
                    let (left, right) = self.accs.split_at_mut(dst_idx);
                    let src = &left[src_idx];
                    let dst = &mut right[0];
                    simd::copy_sub_sub_add_i16(
                        &mut dst.white,
                        &src.white,
                        &w.ft_weights[usize::from(w_sub1)],
                        &w.ft_weights[usize::from(w_sub2)],
                        &w.ft_weights[usize::from(w_add)],
                    );
                    simd::copy_sub_sub_add_i16(
                        &mut dst.black,
                        &src.black,
                        &w.ft_weights[usize::from(b_sub1)],
                        &w.ft_weights[usize::from(b_sub2)],
                        &w.ft_weights[usize::from(b_add)],
                    );
                }
                MoveDelta::SubSubAddAdd {
                    w_sub1,
                    w_sub2,
                    w_add1,
                    w_add2,
                    b_sub1,
                    b_sub2,
                    b_add1,
                    b_add2,
                } => {
                    let src_idx = usize::from(self.plies[p - 1].acc_idx);
                    let dst_idx = usize::from(meta.acc_idx);
                    debug_assert!(src_idx < dst_idx);
                    let (left, right) = self.accs.split_at_mut(dst_idx);
                    let src = &left[src_idx];
                    let dst = &mut right[0];
                    simd::copy_sub_sub_add_add_i16(
                        &mut dst.white,
                        &src.white,
                        &w.ft_weights[usize::from(w_sub1)],
                        &w.ft_weights[usize::from(w_sub2)],
                        &w.ft_weights[usize::from(w_add1)],
                        &w.ft_weights[usize::from(w_add2)],
                    );
                    simd::copy_sub_sub_add_add_i16(
                        &mut dst.black,
                        &src.black,
                        &w.ft_weights[usize::from(b_sub1)],
                        &w.ft_weights[usize::from(b_sub2)],
                        &w.ft_weights[usize::from(b_add1)],
                        &w.ft_weights[usize::from(b_add2)],
                    );
                }
                MoveDelta::Add { w_add, b_add } => {
                    let src_idx = usize::from(self.plies[p - 1].acc_idx);
                    let dst_idx = usize::from(meta.acc_idx);
                    debug_assert!(src_idx < dst_idx);
                    let (left, right) = self.accs.split_at_mut(dst_idx);
                    let src = &left[src_idx];
                    let dst = &mut right[0];
                    dst.white = src.white;
                    dst.black = src.black;
                    simd::vec_add_i16(&mut dst.white, &w.ft_weights[usize::from(w_add)]);
                    simd::vec_add_i16(&mut dst.black, &w.ft_weights[usize::from(b_add)]);
                }
            }
            self.plies[p].dirty = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::eval::{EvalKind, Evaluator};

    #[test]
    fn stack_lazy_dirty_flag_and_null_move_indirection() {
        let start = Chess::default();
        let mut stack = AccumulatorStack::new(&start);
        assert!(!stack.plies[0].dirty);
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
        assert!(stack.plies[1].dirty);
        assert_eq!(stack.plies[1].acc_idx, 1);

        // Null move shares parent's acc_idx and inherits dirty flag.
        stack.push_null();
        assert_eq!(stack.plies[2].acc_idx, 1);
        assert!(stack.plies[2].dirty);

        // Evaluating at ply 2 materializes ply 1 and marks both plies clean.
        let after_null = after_e4.clone().swap_turn().unwrap();
        let ev = Evaluator::with_backend(EvalKind::Nnue);
        assert_eq!(stack.evaluate(&after_null), ev.evaluate(&after_null));
        assert!(!stack.plies[1].dirty);
        assert!(!stack.plies[2].dirty);
        assert_eq!(stack.accs[1], Accumulator::from_position(&after_e4));

        // Popping back to ply 1 preserves the materialized accumulator.
        stack.pop();
        assert!(!stack.plies[1].dirty);
        assert_eq!(stack.evaluate(&after_e4), ev.evaluate(&after_e4));

        // Another null move from clean ply 1 is immediately clean and zero-copy.
        stack.push_null();
        assert_eq!(stack.plies[2].acc_idx, 1);
        assert!(!stack.plies[2].dirty);
        assert_eq!(stack.evaluate(&after_null), ev.evaluate(&after_null));

        stack.pop();
        stack.pop();
        assert_eq!(stack.ply, 0);
        assert_eq!(stack.evaluate(&start), ev.evaluate(&start));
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
}
