//! Static position evaluation (NNUE default, classical material fallback).

pub mod material;
pub mod nnue;

use std::fmt;
use std::str::FromStr;

use shakmaty::{Bitboard, Chess, Color, File, Position, Rank, Role, Square};

use crate::engine::board::FastPos;

/// Upper bound on static evaluation magnitude (centipawns), well below mate scores.
pub const MAX_EVAL: i32 = 20_000;

/// Classical piece values in centipawns (shared by material evaluation and move ordering).
#[must_use]
#[inline]
pub const fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 100,
        Role::Knight => 320,
        Role::Bishop => 330,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 0,
    }
}

/// Evaluation backend selector (UCI `Eval` option).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvalKind {
    /// Quantized `(768 x 8 -> 512) x 2 -> 8` SCReLU NNUE with embedded weights.
    #[default]
    Nnue,
    /// Classical material, mobility, and tempo evaluation.
    Material,
}

impl EvalKind {
    /// All supported evaluation backends in UCI declaration order.
    pub const ALL: [Self; 2] = [Self::Nnue, Self::Material];

    /// Canonical UCI option string for this backend.
    #[must_use]
    pub const fn as_uci_str(self) -> &'static str {
        match self {
            Self::Nnue => "NNUE",
            Self::Material => "Material",
        }
    }

    /// Parse a UCI `Eval` option value (case-insensitive).
    #[must_use]
    pub fn parse_uci(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("nnue") {
            Some(Self::Nnue)
        } else if trimmed.eq_ignore_ascii_case("material") {
            Some(Self::Material)
        } else {
            None
        }
    }
}

impl fmt::Display for EvalKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_uci_str())
    }
}

/// Error returned when parsing an invalid [`EvalKind`] string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseEvalKindError;

impl fmt::Display for ParseEvalKindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid eval backend (expected 'NNUE' or 'Material')")
    }
}

impl std::error::Error for ParseEvalKindError {}

impl FromStr for EvalKind {
    type Err = ParseEvalKindError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_uci(s).ok_or(ParseEvalKindError)
    }
}

/// Static evaluation harness dispatching to the configured [`EvalKind`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Evaluator {
    backend: EvalKind,
}

impl Evaluator {
    /// Create an evaluator using the default backend ([`EvalKind::Nnue`]).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            backend: EvalKind::Nnue,
        }
    }

    /// Create an evaluator with the specified backend.
    #[must_use]
    pub const fn with_backend(kind: EvalKind) -> Self {
        Self { backend: kind }
    }

    /// Active evaluation backend.
    #[must_use]
    pub const fn backend(&self) -> EvalKind {
        self.backend
    }

    /// Switch the active evaluation backend.
    pub const fn set_backend(&mut self, kind: EvalKind) {
        self.backend = kind;
    }

    /// Static evaluation with endgame draw scaling applied, without 50-move
    /// (`halfmoves`) dampening.
    ///
    /// Invariant to `pos.halfmoves()` and therefore safe to cache in the
    /// transposition table.
    #[must_use]
    #[inline]
    pub(crate) fn evaluate_raw(&self, pos: &Chess) -> i32 {
        if is_insufficient_material(pos) {
            return 0;
        }
        let raw = match self.backend {
            EvalKind::Nnue => nnue::evaluate(pos),
            EvalKind::Material => material::evaluate(pos),
        };
        adjust_endgame(pos, raw)
    }

    /// Static evaluation with endgame draw scaling applied, without 50-move
    /// (`halfmoves`) dampening, evaluated directly on a [`FastPos`].
    #[must_use]
    #[inline]
    pub(crate) fn evaluate_raw_fast(&self, pos: &FastPos) -> i32 {
        if pos.is_insufficient_material() {
            return 0;
        }
        let raw = match self.backend {
            EvalKind::Nnue => nnue::evaluate_fast(pos),
            EvalKind::Material => material::evaluate_fast(pos),
        };
        adjust_endgame_fast(pos, raw)
    }

    /// Static evaluation in centipawns from the side-to-move perspective.
    ///
    /// Returns `0` for insufficient-material draws, applies theoretical endgame
    /// draw scaling and 50-move dampening, and clamps scores to `[-MAX_EVAL, MAX_EVAL]`.
    #[must_use]
    pub fn evaluate(&self, pos: &Chess) -> i32 {
        apply_rule50_dampening(self.evaluate_raw(pos), pos.halfmoves())
    }
}

impl From<EvalKind> for Evaluator {
    fn from(kind: EvalKind) -> Self {
        Self::with_backend(kind)
    }
}

/// Static evaluation using the default evaluator ([`EvalKind::Nnue`]).
#[must_use]
pub fn evaluate(pos: &Chess) -> i32 {
    Evaluator::new().evaluate(pos)
}

/// Dead draw by insufficient material.
#[must_use]
pub fn is_insufficient_material(pos: &Chess) -> bool {
    pos.is_insufficient_material()
}

/// Clamp `raw_score` to `[-MAX_EVAL, MAX_EVAL]` and apply theoretical endgame draw scaling.
///
/// Independent of `pos.halfmoves()`, so the result is safe to cache in the
/// transposition table and combine with [`apply_rule50_dampening`] after probing.
#[must_use]
#[inline]
pub(crate) fn adjust_endgame(pos: &Chess, raw_score: i32) -> i32 {
    let mut score = raw_score.clamp(-MAX_EVAL, MAX_EVAL);
    if score == 0 {
        return 0;
    }

    let board = pos.board();
    let occ = board.occupied().count();

    // Fast-path: all theoretical draw & opposite-colored bishop rules either have <= 6
    // pieces on the board or no queens/rooks at all, skipping 99% of middlegames.
    if occ <= 6 || (board.queens() | board.rooks()).is_empty() {
        score = scale_endgame_eval(pos, score);
    }

    score
}

/// Clamp `raw_score` to `[-MAX_EVAL, MAX_EVAL]` and apply theoretical endgame draw scaling
/// directly on a [`FastPos`].
#[must_use]
#[inline]
pub(crate) fn adjust_endgame_fast(pos: &FastPos, raw_score: i32) -> i32 {
    let mut score = raw_score.clamp(-MAX_EVAL, MAX_EVAL);
    if score == 0 {
        return 0;
    }

    let occ = pos.piece_count();
    if occ <= 6 || (pos.queens() | pos.rooks()).is_empty() {
        score = scale_endgame_eval_fast(pos, score);
    }

    score
}

#[cold]
fn scale_endgame_eval_fast(pos: &FastPos, mut score: i32) -> i32 {
    let strong = if score > 0 { pos.turn() } else { !pos.turn() };
    let strong_bb = pos.by_color(strong);

    if (pos.queens() & strong_bb).is_empty() {
        let weak = !strong;
        let weak_bb = pos.by_color(weak);

        let s_pawns_bb = pos.pawns() & strong_bb;
        let s_pawns = s_pawns_bb.count();
        let s_knights = (pos.knights() & strong_bb).count();
        let s_bishops_bb = pos.bishops() & strong_bb;
        let s_bishops = s_bishops_bb.count();
        let s_rooks = (pos.rooks() & strong_bb).count();
        let s_minors = s_knights + s_bishops;

        let w_pawns = (pos.pawns() & weak_bb).count();
        let w_knights = (pos.knights() & weak_bb).count();
        let w_bishops = (pos.bishops() & weak_bb).count();
        let w_rooks = (pos.rooks() & weak_bb).count();
        let w_queens = (pos.queens() & weak_bb).count();
        let w_minors = w_knights + w_bishops;

        if s_pawns == 0 && s_knights == 2 && s_bishops == 0 && s_rooks == 0 && weak_bb.count() == 1
        {
            score /= 32;
        } else if s_knights == 0
            && s_rooks == 0
            && s_pawns >= 1
            && weak_bb.count() == 1
            && let Some(weak_king) = pos.king_of(weak)
        {
            let all_a = (s_pawns_bb & !Bitboard::from_file(File::A)).is_empty();
            let all_h = (s_pawns_bb & !Bitboard::from_file(File::H)).is_empty();
            if all_a || all_h {
                let corner = match (strong, all_a) {
                    (Color::White, true) => Square::A8,
                    (Color::White, false) => Square::H8,
                    (Color::Black, true) => Square::A1,
                    (Color::Black, false) => Square::H1,
                };
                let king_dist = weak_king.distance(corner);

                let min_pawn_dist = s_pawns_bb
                    .into_iter()
                    .map(|sq| {
                        let d = sq.distance(corner);
                        let on_start = (strong == Color::White && sq.rank() == Rank::Second)
                            || (strong == Color::Black && sq.rank() == Rank::Seventh);
                        d.saturating_sub(u32::from(on_start))
                    })
                    .min()
                    .unwrap_or(0);

                if s_bishops == 0 {
                    if king_dist == 0
                        || (king_dist == 1 && !(pos.turn() == strong && min_pawn_dist == 1))
                    {
                        score /= 32;
                    }
                } else {
                    let single_color_bishops = (s_bishops_bb & Bitboard::LIGHT_SQUARES).is_empty()
                        || (s_bishops_bb & Bitboard::DARK_SQUARES).is_empty();
                    let bishop_is_light = (s_bishops_bb & Bitboard::DARK_SQUARES).is_empty();
                    let corner_is_light = Bitboard::LIGHT_SQUARES.contains(corner);

                    if single_color_bishops && bishop_is_light != corner_is_light {
                        let tempo = u32::from(pos.turn() == strong);
                        let can_reach_corner = if king_dist == 0 {
                            true
                        } else if king_dist == 1 {
                            !(pos.turn() == strong && min_pawn_dist == 1)
                        } else {
                            let sk_dist = pos
                                .king_of(strong)
                                .map_or(u32::MAX, |sk| sk.distance(corner));
                            king_dist + tempo <= min_pawn_dist && king_dist + tempo < sk_dist
                        };
                        if can_reach_corner {
                            score /= 32;
                        }
                    }
                }
            }
        } else if s_pawns == 0
            && s_rooks == 0
            && w_pawns == 0
            && w_rooks == 0
            && w_queens == 0
            && s_minors <= 2
            && w_minors >= 1
        {
            let strong_bishop_pair = s_bishops >= 2
                && !(s_bishops_bb & Bitboard::LIGHT_SQUARES).is_empty()
                && !(s_bishops_bb & Bitboard::DARK_SQUARES).is_empty();
            let is_winning_kbb_vs_kn =
                strong_bishop_pair && s_knights == 0 && w_knights == 1 && w_bishops == 0;
            if !is_winning_kbb_vs_kn {
                score /= 16;
            }
        } else if s_pawns == 0
            && w_pawns == 0
            && w_queens == 0
            && ((s_rooks == 1 && s_minors == 0 && w_rooks == 0 && w_minors == 1)
                || (s_rooks == 1 && s_minors == 1 && w_rooks == 1 && w_minors == 0))
        {
            score /= 6;
        } else if w_queens == 0
            && s_rooks == 0
            && w_rooks == 0
            && s_knights == 0
            && w_knights == 0
            && s_bishops == 1
            && w_bishops == 1
            && (pos.bishops() & Bitboard::LIGHT_SQUARES).count() == 1
            && s_pawns.abs_diff(w_pawns) <= 2
        {
            score = ((i64::from(score) * 5) / 8) as i32;
        }
    }

    score
}

/// Apply 50-move (`halfmoves`) dampening to an already-clamped static evaluation.
///
/// - `hm < 20`:   100% (fast-path, zero division overhead)
/// - `hm 20..=40`: smooth decay from 100% down to 80% (`score * (120 - hm) / 100`)
/// - `hm 41..=100`: linear ramp from 80% down to 0% (`score * (100 - hm) * 4 / 300`)
#[must_use]
#[inline]
pub(crate) fn apply_rule50_dampening(score: i32, halfmoves: u32) -> i32 {
    if score == 0 || halfmoves < 20 {
        return score;
    }
    let hm = halfmoves.min(100) as i32;
    let s = i64::from(score);
    if hm <= 40 {
        ((s * i64::from(120 - hm)) / 100) as i32
    } else {
        ((s * i64::from(100 - hm) * 4) / 300) as i32
    }
}

#[cold]
fn scale_endgame_eval(pos: &Chess, mut score: i32) -> i32 {
    let board = pos.board();
    let strong = if score > 0 { pos.turn() } else { !pos.turn() };
    let strong_bb = board.by_color(strong);

    // All theoretical draw rules require the stronger side to have no queens.
    if (board.queens() & strong_bb).is_empty() {
        let weak = !strong;
        let weak_bb = board.by_color(weak);

        let s_pawns_bb = board.pawns() & strong_bb;
        let s_pawns = s_pawns_bb.count();
        let s_knights = (board.knights() & strong_bb).count();
        let s_bishops_bb = board.bishops() & strong_bb;
        let s_bishops = s_bishops_bb.count();
        let s_rooks = (board.rooks() & strong_bb).count();
        let s_minors = s_knights + s_bishops;

        let w_pawns = (board.pawns() & weak_bb).count();
        let w_knights = (board.knights() & weak_bb).count();
        let w_bishops = (board.bishops() & weak_bb).count();
        let w_rooks = (board.rooks() & weak_bb).count();
        let w_queens = (board.queens() & weak_bb).count();
        let w_minors = w_knights + w_bishops;

        // 1. KNN vs K: two knights cannot force checkmate against a lone king.
        if s_pawns == 0 && s_knights == 2 && s_bishops == 0 && s_rooks == 0 && weak_bb.count() == 1
        {
            score /= 32;
        }
        // 2. Wrong-color bishop + rook pawn(s) vs lone K (and K + rook pawn(s) vs lone K
        //    with defending king on/adjacent to the promotion corner).
        else if s_knights == 0
            && s_rooks == 0
            && s_pawns >= 1
            && weak_bb.count() == 1
            && let Some(weak_king) = board.king_of(weak)
        {
            let all_a = (s_pawns_bb & !Bitboard::from_file(File::A)).is_empty();
            let all_h = (s_pawns_bb & !Bitboard::from_file(File::H)).is_empty();
            if all_a || all_h {
                let corner = match (strong, all_a) {
                    (Color::White, true) => Square::A8,
                    (Color::White, false) => Square::H8,
                    (Color::Black, true) => Square::A1,
                    (Color::Black, false) => Square::H1,
                };
                let king_dist = weak_king.distance(corner);

                let min_pawn_dist = s_pawns_bb
                    .into_iter()
                    .map(|sq| {
                        let d = sq.distance(corner);
                        let on_start = (strong == Color::White && sq.rank() == Rank::Second)
                            || (strong == Color::Black && sq.rank() == Rank::Seventh);
                        d.saturating_sub(u32::from(on_start))
                    })
                    .min()
                    .unwrap_or(0);

                if s_bishops == 0 {
                    if king_dist == 0
                        || (king_dist == 1 && !(pos.turn() == strong && min_pawn_dist == 1))
                    {
                        score /= 32;
                    }
                } else {
                    let single_color_bishops = (s_bishops_bb & Bitboard::LIGHT_SQUARES).is_empty()
                        || (s_bishops_bb & Bitboard::DARK_SQUARES).is_empty();
                    let bishop_is_light = (s_bishops_bb & Bitboard::DARK_SQUARES).is_empty();
                    let corner_is_light = Bitboard::LIGHT_SQUARES.contains(corner);

                    if single_color_bishops && bishop_is_light != corner_is_light {
                        let tempo = u32::from(pos.turn() == strong);
                        let can_reach_corner = if king_dist == 0 {
                            true
                        } else if king_dist == 1 {
                            !(pos.turn() == strong && min_pawn_dist == 1)
                        } else {
                            // Only scale when the defending king beats both the pawn and the
                            // attacking king to the corner, so shouldered/cut-off kings stay winning.
                            let sk_dist = board
                                .king_of(strong)
                                .map_or(u32::MAX, |sk| sk.distance(corner));
                            king_dist + tempo <= min_pawn_dist && king_dist + tempo < sk_dist
                        };
                        if can_reach_corner {
                            score /= 32;
                        }
                    }
                }
            }
        }
        // 3. Pawnless minor-piece draws: neither side has pawns, rooks, or queens;
        //    strong has <= 2 minors and weak has >= 1 minor.
        //    Winning KBB (bishop pair) vs KN is intentionally unscaled (like KBNvK/KBBvK).
        else if s_pawns == 0
            && s_rooks == 0
            && w_pawns == 0
            && w_rooks == 0
            && w_queens == 0
            && s_minors <= 2
            && w_minors >= 1
        {
            let strong_bishop_pair = s_bishops >= 2
                && !(s_bishops_bb & Bitboard::LIGHT_SQUARES).is_empty()
                && !(s_bishops_bb & Bitboard::DARK_SQUARES).is_empty();
            let is_winning_kbb_vs_kn =
                strong_bishop_pair && s_knights == 0 && w_knights == 1 && w_bishops == 0;
            if !is_winning_kbb_vs_kn {
                score /= 16;
            }
        }
        // 4. Pawnless rook vs minor / rook+minor vs rook: KRvKB, KRvKN, KRBvKR, KRNvKR.
        else if s_pawns == 0
            && w_pawns == 0
            && w_queens == 0
            && ((s_rooks == 1 && s_minors == 0 && w_rooks == 0 && w_minors == 1)
                || (s_rooks == 1 && s_minors == 1 && w_rooks == 1 && w_minors == 0))
        {
            score /= 6;
        }
        // 5. Opposite-colored bishops with pawns: no Q/R/N, 1 bishop each on opposite colors,
        //    pawn count diff <= 2.
        else if w_queens == 0
            && s_rooks == 0
            && w_rooks == 0
            && s_knights == 0
            && w_knights == 0
            && s_bishops == 1
            && w_bishops == 1
            && (board.bishops() & Bitboard::LIGHT_SQUARES).count() == 1
            && s_pawns.abs_diff(w_pawns) <= 2
        {
            score = ((i64::from(score) * 5) / 8) as i32;
        }
    }

    score
}
