//! Static position evaluation (NNUE default, classical material fallback).

pub mod material;
pub mod nnue;

use std::fmt;
use std::str::FromStr;

use shakmaty::{Chess, Position, Role};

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
    /// Quantized `(768 -> 256) x 2 -> 1` SCReLU NNUE with embedded weights.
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

    /// Static evaluation in centipawns from the side-to-move perspective.
    ///
    /// Returns `0` for insufficient-material draws and clamps scores to
    /// `[-MAX_EVAL, MAX_EVAL]`.
    #[must_use]
    pub fn evaluate(&self, pos: &Chess) -> i32 {
        if is_insufficient_material(pos) {
            return 0;
        }
        let raw = match self.backend {
            EvalKind::Nnue => nnue::evaluate(pos),
            EvalKind::Material => material::evaluate(pos),
        };
        raw.clamp(-MAX_EVAL, MAX_EVAL)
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
