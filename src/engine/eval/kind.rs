/// UCI / user-facing eval backend selector; [`super::Evaluator`] dispatches and applies shared leaf rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EvalKind {
    /// Classical piece values + tempo (default).
    #[default]
    Material,
    /// NNUE evaluation with embedded weights.
    Nnue,
}

impl EvalKind {
    #[must_use]
    pub fn from_uci_value(s: &str) -> Option<Self> {
        match s.trim() {
            s if s.eq_ignore_ascii_case("material") || s.eq_ignore_ascii_case("classic") => {
                Some(Self::Material)
            }
            s if s.eq_ignore_ascii_case("nnue") => Some(Self::Nnue),
            _ => None,
        }
    }
}
