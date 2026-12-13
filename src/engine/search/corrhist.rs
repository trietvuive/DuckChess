//! Evaluation correction history (pawn structure + white/black non-pawn material)
//! with O(1) incremental structural hashing.
//!
//! Tracks the residual error between static evaluation and search score, indexed by
//! side to move and coarse structural hashes (pawn hash, white non-pawn hash, black
//! non-pawn hash). Applied after probing the transposition table and before rule-50
//! dampening so TT `static_eval` always stores raw, un-corrected evaluations.

use shakmaty::Color;
#[cfg(test)]
use shakmaty::{Bitboard, Board, CastlingSide, Chess, Move, Position, Role, Square};

#[cfg(test)]
use super::types::MAX_PLY;

/// Number of buckets per correction history table (power of two for fast masking).
pub(crate) const CORRHIST_SIZE: usize = 16_384;
pub(crate) const CORRHIST_MASK: usize = CORRHIST_SIZE - 1;

/// Fixed-point grain for normalized correction entries (`128` units = `1` normalized cp).
const CORRHIST_GRAIN: i32 = 128;

/// Maximum absolute value stored in a single `i16` entry (`128` normalized cp).
const CORRHIST_MAX: i32 = 16_384;

/// Maximum single-update gravity bonus (`CORRHIST_MAX / 4`, i.e., `32` normalized cp).
const CORRHIST_MAX_BONUS: i32 = CORRHIST_MAX / 4;

/// Maximum total correction in normalized units (`±256 * margin_scale`,
/// i.e., `±512` for NNUE and `±256` for Material).
const MAX_CORRECTION_NORM: i32 = 256;

/// Capacity of [`CorrHashStack`] covering full negamax + quiescence depth.
#[cfg(test)]
const HASH_STACK_CAP: usize = MAX_PLY + 8;

/// Compile-time Zobrist keys for `[color][role][square]`, covering
/// `Pawn (0)`, `Knight (1)`, `Bishop (2)`, `Rook (3)`, `Queen (4)`.
pub(crate) const PSQ_KEYS: [[[u64; 64]; 5]; 2] = generate_psq_keys();

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn generate_psq_keys() -> [[[u64; 64]; 5]; 2] {
    let mut state = 0xD0C4_C4E5_5C00_1234u64;
    let mut keys = [[[0u64; 64]; 5]; 2];
    let mut c = 0;
    while c < 2 {
        let mut r = 0;
        while r < 5 {
            let mut sq = 0;
            while sq < 64 {
                keys[c][r][sq] = splitmix64(&mut state);
                sq += 1;
            }
            r += 1;
        }
        c += 1;
    }
    keys
}

#[inline]
const fn color_idx(color: Color) -> usize {
    match color {
        Color::White => 0,
        Color::Black => 1,
    }
}

#[cfg(test)]
#[inline]
fn xor_bitboard(bb: Bitboard, keys: &[u64; 64]) -> u64 {
    let mut h = 0u64;
    for sq in bb {
        h ^= keys[sq as usize];
    }
    h
}

/// Fast Zobrist hash of white and black pawn placement (independent of non-pawns, kings, and turn).
#[cfg(test)]
#[must_use]
#[inline]
pub(crate) fn pawn_hash(board: &Board) -> u64 {
    let pawns = board.pawns();
    xor_bitboard(pawns & board.white(), &PSQ_KEYS[0][0])
        ^ xor_bitboard(pawns & board.black(), &PSQ_KEYS[1][0])
}

/// Fast Zobrist hashes `(white_non_pawn, black_non_pawn)` of non-pawn, non-king pieces per color.
#[cfg(test)]
#[must_use]
#[inline]
pub(crate) fn non_pawn_hashes(board: &Board) -> (u64, u64) {
    let white = board.white();
    let black = board.black();
    let knights = board.knights();
    let bishops = board.bishops();
    let rooks = board.rooks();
    let queens = board.queens();

    let white_hash = xor_bitboard(knights & white, &PSQ_KEYS[0][1])
        ^ xor_bitboard(bishops & white, &PSQ_KEYS[0][2])
        ^ xor_bitboard(rooks & white, &PSQ_KEYS[0][3])
        ^ xor_bitboard(queens & white, &PSQ_KEYS[0][4]);

    let black_hash = xor_bitboard(knights & black, &PSQ_KEYS[1][1])
        ^ xor_bitboard(bishops & black, &PSQ_KEYS[1][2])
        ^ xor_bitboard(rooks & black, &PSQ_KEYS[1][3])
        ^ xor_bitboard(queens & black, &PSQ_KEYS[1][4]);

    (white_hash, black_hash)
}

/// Precomputed correction-history bucket indices for a board position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CorrKeys {
    pub(crate) pawn: usize,
    pub(crate) white_np: usize,
    pub(crate) black_np: usize,
}

#[cfg(test)]
impl CorrKeys {
    /// Compute masked table indices from scratch by scanning bitboards.
    #[must_use]
    #[inline]
    pub(super) fn from_board(board: &Board) -> Self {
        let p = pawn_hash(board);
        let (w, b) = non_pawn_hashes(board);
        Self {
            pawn: (p as usize) & CORRHIST_MASK,
            white_np: (w as usize) & CORRHIST_MASK,
            black_np: (b as usize) & CORRHIST_MASK,
        }
    }
}

/// Full 64-bit structural hashes stored per ply in [`CorrHashStack`].
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CorrHashes {
    pawn: u64,
    non_pawn: [u64; 2],
}

#[cfg(test)]
impl CorrHashes {
    #[inline]
    fn from_board(board: &Board) -> Self {
        let pawn = pawn_hash(board);
        let (w, b) = non_pawn_hashes(board);
        Self {
            pawn,
            non_pawn: [w, b],
        }
    }

    #[inline]
    const fn to_keys(self) -> CorrKeys {
        CorrKeys {
            pawn: (self.pawn as usize) & CORRHIST_MASK,
            white_np: (self.non_pawn[0] as usize) & CORRHIST_MASK,
            black_np: (self.non_pawn[1] as usize) & CORRHIST_MASK,
        }
    }

    #[inline]
    fn toggle_piece(&mut self, color: Color, role: Role, sq: Square) {
        let c = color_idx(color);
        match role {
            Role::Pawn => self.pawn ^= PSQ_KEYS[c][0][sq as usize],
            Role::Knight => self.non_pawn[c] ^= PSQ_KEYS[c][1][sq as usize],
            Role::Bishop => self.non_pawn[c] ^= PSQ_KEYS[c][2][sq as usize],
            Role::Rook => self.non_pawn[c] ^= PSQ_KEYS[c][3][sq as usize],
            Role::Queen => self.non_pawn[c] ^= PSQ_KEYS[c][4][sq as usize],
            Role::King => {}
        }
    }

    /// Incrementally update hashes for `mv` played by `color` in O(1) (0–3 XORs).
    #[inline]
    fn apply_move(mut self, color: Color, mv: &Move) -> Self {
        match *mv {
            Move::Normal {
                role,
                from,
                capture,
                to,
                promotion,
            } => {
                self.toggle_piece(color, role, from);
                self.toggle_piece(color, promotion.unwrap_or(role), to);
                if let Some(cap_role) = capture {
                    self.toggle_piece(!color, cap_role, to);
                }
            }
            Move::EnPassant { from, to } => {
                let c = color_idx(color);
                let opp = color_idx(!color);
                let cap_sq = Square::from_coords(to.file(), from.rank());
                self.pawn ^= PSQ_KEYS[c][0][from as usize]
                    ^ PSQ_KEYS[c][0][to as usize]
                    ^ PSQ_KEYS[opp][0][cap_sq as usize];
            }
            Move::Castle { king, rook } => {
                let c = color_idx(color);
                let side = CastlingSide::from_queen_side(rook < king);
                let rook_to = Square::from_coords(side.rook_to_file(), rook.rank());
                self.non_pawn[c] ^=
                    PSQ_KEYS[c][3][rook as usize] ^ PSQ_KEYS[c][3][rook_to as usize];
            }
            Move::Put { role, to } => {
                self.toggle_piece(color, role, to);
            }
        }
        self
    }
}

/// L1-resident O(1) incremental stack of pawn and non-pawn hashes synchronized with
/// `SearchWorker` move push/pop operations (3.2 KiB total).
#[cfg(test)]
pub(super) struct CorrHashStack {
    entries: [CorrHashes; HASH_STACK_CAP],
    ply: usize,
}

#[cfg(test)]
impl CorrHashStack {
    /// Create an empty stack (must be initialized via [`Self::reset`] before evaluation).
    #[allow(dead_code)]
    #[must_use]
    pub(super) const fn empty() -> Self {
        Self {
            entries: [CorrHashes {
                pawn: 0,
                non_pawn: [0; 2],
            }; HASH_STACK_CAP],
            ply: 0,
        }
    }

    /// Initialize the stack with the root position's structural hashes at ply 0.
    #[cfg(test)]
    #[must_use]
    pub(super) fn new(root_pos: &Chess) -> Self {
        let mut entries = [CorrHashes::default(); HASH_STACK_CAP];
        entries[0] = CorrHashes::from_board(root_pos.board());
        Self { entries, ply: 0 }
    }

    /// Reset the stack to ply 0 with `root_pos`'s structural hashes.
    #[allow(dead_code)]
    pub(super) fn reset(&mut self, root_pos: &Chess) {
        self.entries[0] = CorrHashes::from_board(root_pos.board());
        self.ply = 0;
    }

    /// Push an O(1) incrementally updated hash entry for `mv` played from `prev_pos`.
    #[inline]
    pub(super) fn push_move(&mut self, prev_pos: &Chess, mv: &Move) {
        let prev = self.ply;
        self.ply += 1;
        if self.ply < HASH_STACK_CAP {
            self.entries[self.ply] = self.entries[prev].apply_move(prev_pos.turn(), mv);
        }
    }

    /// Push an unchanged hash entry for a null move in O(1).
    #[inline]
    pub(super) fn push_null(&mut self) {
        let prev = self.ply;
        self.ply += 1;
        if self.ply < HASH_STACK_CAP {
            self.entries[self.ply] = self.entries[prev];
        }
    }

    /// Pop the most recent move or null move in O(1).
    #[inline]
    pub(super) fn pop(&mut self) {
        debug_assert!(self.ply > 0, "CorrHashStack::pop called at root ply");
        if self.ply > 0 {
            self.ply -= 1;
        }
    }

    /// Current masked correction-history bucket indices (O(1) array read, with safe
    /// fallback if search depth ever exceeds `HASH_STACK_CAP`).
    #[must_use]
    #[inline]
    pub(super) fn current_keys(&self, pos: &Chess) -> CorrKeys {
        if self.ply < HASH_STACK_CAP {
            let keys = self.entries[self.ply].to_keys();
            debug_assert_eq!(
                keys,
                CorrKeys::from_board(pos.board()),
                "CorrHashStack desynced from board position"
            );
            keys
        } else {
            CorrKeys::from_board(pos.board())
        }
    }
}

/// Evaluation correction history tables (64 KiB pawn + 128 KiB non-pawn = 192 KiB).
///
/// Heap-allocated (`Box<CorrectionHistory>`) and persisted across moves on `Searcher`
/// (cleared on `Searcher::clear()` / `ucinewgame`) to avoid cold-start and per-move
/// zeroing overhead.
#[derive(Clone)]
pub(super) struct CorrectionHistory {
    /// `[side_to_move][pawn_hash & CORRHIST_MASK]`
    pawn: [[i16; CORRHIST_SIZE]; 2],
    /// `[side_to_move][piece_color][non_pawn_hash & CORRHIST_MASK]`
    non_pawn: [[[i16; CORRHIST_SIZE]; 2]; 2],
}

impl Default for CorrectionHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl CorrectionHistory {
    /// Create zero-initialized correction history tables.
    #[must_use]
    pub(super) const fn new() -> Self {
        Self {
            pawn: [[0; CORRHIST_SIZE]; 2],
            non_pawn: [[[0; CORRHIST_SIZE]; 2]; 2],
        }
    }

    /// Zero all correction history buckets in place (called on `Searcher::clear()`).
    pub(super) fn clear(&mut self) {
        for side in &mut self.pawn {
            side.fill(0);
        }
        for side in &mut self.non_pawn {
            for color in side {
                color.fill(0);
            }
        }
    }

    /// Compute the static-eval correction for `pos` in engine eval units (`margin_scale`-scaled).
    #[cfg(test)]
    #[must_use]
    #[inline]
    pub(super) fn correction(&self, pos: &Chess, margin_scale: i32) -> i32 {
        let keys = CorrKeys::from_board(pos.board());
        self.correction_with_keys(pos.turn(), keys, margin_scale)
    }

    /// Compute the static-eval correction using precomputed [`CorrKeys`].
    #[must_use]
    #[inline]
    pub(super) fn correction_with_keys(
        &self,
        side: Color,
        keys: CorrKeys,
        margin_scale: i32,
    ) -> i32 {
        let s = color_idx(side);
        let pawn = i32::from(self.pawn[s][keys.pawn]);
        let wnp = i32::from(self.non_pawn[s][0][keys.white_np]);
        let bnp = i32::from(self.non_pawn[s][1][keys.black_np]);

        // Weighted sum in grain units: pawn (1.0) + white non-pawn (0.5) + black non-pawn (0.5).
        let total_grain = pawn + (wnp + bnp) / 2;
        let scale = margin_scale.max(1);
        let corr = (total_grain * scale) / CORRHIST_GRAIN;
        let max_corr = MAX_CORRECTION_NORM * scale;
        corr.clamp(-max_corr, max_corr)
    }

    /// Update correction tables from a residual search error `diff = best_score - static_eval`.
    #[cfg(test)]
    #[inline]
    pub(super) fn update(&mut self, pos: &Chess, depth: i32, diff: i32, margin_scale: i32) {
        let keys = CorrKeys::from_board(pos.board());
        self.update_with_keys(pos.turn(), keys, depth, diff, margin_scale);
    }

    /// Update correction tables using precomputed [`CorrKeys`] and quadratic depth gravity.
    #[inline]
    pub(super) fn update_with_keys(
        &mut self,
        side: Color,
        keys: CorrKeys,
        depth: i32,
        diff: i32,
        margin_scale: i32,
    ) {
        if diff == 0 {
            return;
        }
        let d = depth.max(0) + 1;
        let weight = (d * d).clamp(1, 96);
        let scale = margin_scale.max(1);
        // Combined weight across tables is 2.0 (1.0 pawn + 0.5 wnp + 0.5 bnp), so
        // dividing by 512 yields a quadratic single-step shift of `weight / 256` of
        // `diff` (1.56% at d1, 6.25% at d3, 19.1% at d6, capped at 37.5% at d9+).
        let bonus = ((i64::from(diff) * i64::from(weight) * i64::from(CORRHIST_GRAIN))
            / (i64::from(scale) * 512))
            .clamp(
                -i64::from(CORRHIST_MAX_BONUS),
                i64::from(CORRHIST_MAX_BONUS),
            ) as i32;
        if bonus == 0 {
            return;
        }

        let s = color_idx(side);
        update_entry(&mut self.pawn[s][keys.pawn], bonus);
        update_entry(&mut self.non_pawn[s][0][keys.white_np], bonus);
        update_entry(&mut self.non_pawn[s][1][keys.black_np], bonus);
    }
}

#[inline]
fn update_entry(entry: &mut i16, bonus: i32) {
    let cur = i32::from(*entry);
    let updated = cur + bonus - (cur * bonus.abs()) / CORRHIST_MAX;
    *entry = updated.clamp(-CORRHIST_MAX, CORRHIST_MAX) as i16;
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use shakmaty::CastlingMode;
    use shakmaty::fen::Fen;

    use super::*;

    fn pos_from_fen(fen: &str) -> Chess {
        fen.parse::<Fen>()
            .expect("valid FEN")
            .into_position(CastlingMode::Standard)
            .expect("valid chess position")
    }

    fn pos_from_chess960_fen(fen: &str) -> Chess {
        fen.parse::<Fen>()
            .expect("valid FEN")
            .into_position(CastlingMode::Chess960)
            .expect("valid Chess960 position")
    }

    #[test]
    fn psq_keys_are_nonzero_and_distinct() {
        let mut seen = HashSet::with_capacity(2 * 5 * 64);
        for color_keys in &PSQ_KEYS {
            for role_keys in color_keys {
                for &k in role_keys {
                    assert_ne!(k, 0, "Zobrist key must be non-zero");
                    assert!(seen.insert(k), "duplicate Zobrist key detected");
                }
            }
        }
    }

    #[test]
    fn zero_initialized_and_cleared_table_returns_zero_correction() {
        let mut hist = Box::new(CorrectionHistory::new());
        let start = Chess::default();
        assert_eq!(hist.correction(&start, 1), 0);
        assert_eq!(hist.correction(&start, 2), 0);

        let mid =
            pos_from_fen("r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 7");
        assert_eq!(hist.correction(&mid, 2), 0);

        hist.update(&mid, 6, 200, 2);
        assert_ne!(hist.correction(&mid, 2), 0);
        hist.clear();
        assert_eq!(hist.correction(&mid, 2), 0);
    }

    #[test]
    fn hashing_determinism_and_structural_invariance() {
        let base = pos_from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
        let same = pos_from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
        assert_eq!(pawn_hash(base.board()), pawn_hash(same.board()));
        assert_eq!(non_pawn_hashes(base.board()), non_pawn_hashes(same.board()));

        // Changing side-to-move, castling, en-passant, and halfmove clock does not affect hashes.
        let meta_changed =
            pos_from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w - - 17 20");
        assert_eq!(pawn_hash(base.board()), pawn_hash(meta_changed.board()));
        assert_eq!(
            non_pawn_hashes(base.board()),
            non_pawn_hashes(meta_changed.board())
        );

        // Moving a white knight changes ONLY white_np_hash.
        let white_knight_moved =
            pos_from_fen("rnbqkbnr/pppppppp/8/8/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 1");
        let (base_w, base_b) = non_pawn_hashes(base.board());
        let (wk_w, wk_b) = non_pawn_hashes(white_knight_moved.board());
        assert_eq!(
            pawn_hash(base.board()),
            pawn_hash(white_knight_moved.board())
        );
        assert_ne!(base_w, wk_w);
        assert_eq!(base_b, wk_b);

        // Moving a black knight changes ONLY black_np_hash.
        let black_knight_moved =
            pos_from_fen("r1bqkbnr/pppppppp/2n5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2");
        let (bk_w, bk_b) = non_pawn_hashes(black_knight_moved.board());
        assert_eq!(
            pawn_hash(base.board()),
            pawn_hash(black_knight_moved.board())
        );
        assert_eq!(base_w, bk_w);
        assert_ne!(base_b, bk_b);

        // Moving a pawn changes ONLY pawn_hash.
        let pawn_moved =
            pos_from_fen("rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2");
        assert_ne!(pawn_hash(base.board()), pawn_hash(pawn_moved.board()));
        assert_eq!(
            non_pawn_hashes(base.board()),
            non_pawn_hashes(pawn_moved.board())
        );

        // Moving kings leaves both pawn_hash and non_pawn_hashes unchanged.
        let kings_only_a = pos_from_fen("4k3/p7/8/8/8/8/P7/4K3 w - - 0 1");
        let kings_only_b = pos_from_fen("7k/p7/8/8/8/8/P7/K7 w - - 0 1");
        assert_eq!(
            pawn_hash(kings_only_a.board()),
            pawn_hash(kings_only_b.board())
        );
        assert_eq!(
            non_pawn_hashes(kings_only_a.board()),
            non_pawn_hashes(kings_only_b.board())
        );
    }

    #[test]
    fn incremental_hash_stack_matches_full_board_for_all_move_types() {
        // Test standard quiet, capture, EP, promo, capture-promo, standard castling, and null moves.
        let fens = [
            // Castling, captures, pins, double pawn pushes (Kiwipete)
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            // Legal en passant (e5xf6)
            "r1bq1rk1/ppp1b1pp/2n1p3/3pPp2/3P4/2N2N2/PPP1BPPP/R1BQ1RK1 w - f6 0 8",
            // Capture-promotion and quiet promotion (White and Black)
            "1n2k3/2P5/8/8/8/8/6p1/4K2N w - - 0 1",
            "1n2k3/2P5/8/8/8/8/6p1/4K2N b - - 0 1",
        ];

        for fen in fens {
            let pos = pos_from_fen(fen);
            let mut stack = CorrHashStack::new(&pos);
            assert_eq!(stack.current_keys(&pos), CorrKeys::from_board(pos.board()));

            for mv in pos.legal_moves() {
                let mut child = pos.clone();
                child.play_unchecked(&mv);
                stack.push_move(&pos, &mv);
                assert_eq!(
                    stack.entries[stack.ply],
                    CorrHashes::from_board(child.board()),
                    "incremental hash mismatch on move {mv:?} from {fen}"
                );
                assert_eq!(
                    stack.current_keys(&child),
                    CorrKeys::from_board(child.board())
                );
                stack.pop();
            }

            // Null move preserves hashes and pops cleanly.
            if let Ok(null_pos) = pos.clone().swap_turn() {
                stack.push_null();
                assert_eq!(
                    stack.entries[stack.ply],
                    CorrHashes::from_board(null_pos.board())
                );
                stack.pop();
            }
            assert_eq!(stack.current_keys(&pos), CorrKeys::from_board(pos.board()));
        }

        // Chess960 castling (including where rook stays on or crosses king square).
        let pos960 = pos_from_chess960_fen("rk1r4/pppppppp/8/8/8/8/PPPPPPPP/RK1R4 w ADad - 0 1");
        let mut stack960 = CorrHashStack::new(&pos960);
        let mut saw_castle = false;
        for mv in pos960.legal_moves() {
            if matches!(mv, Move::Castle { .. }) {
                saw_castle = true;
            }
            let mut child = pos960.clone();
            child.play_unchecked(&mv);
            stack960.push_move(&pos960, &mv);
            assert_eq!(
                stack960.entries[stack960.ply],
                CorrHashes::from_board(child.board()),
                "Chess960 incremental hash mismatch on {mv:?}"
            );
            stack960.pop();
        }
        assert!(saw_castle, "expected at least one Chess960 castling move");
    }

    #[test]
    fn incremental_hash_stack_kiwipete_three_ply_dfs_and_overflow_fallback() {
        fn dfs(pos: &Chess, stack: &mut CorrHashStack, depth: u32, visited: &mut usize) {
            assert_eq!(
                stack.entries[stack.ply],
                CorrHashes::from_board(pos.board())
            );
            *visited += 1;
            if depth == 0 {
                return;
            }
            for mv in pos.legal_moves() {
                let mut child = pos.clone();
                child.play_unchecked(&mv);
                stack.push_move(pos, &mv);
                dfs(&child, stack, depth - 1, visited);
                stack.pop();
            }
        }

        let kiwipete =
            pos_from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        let mut stack = CorrHashStack::new(&kiwipete);
        let mut visited = 0usize;
        dfs(&kiwipete, &mut stack, 2, &mut visited);
        assert!(
            visited > 2_000,
            "expected full 2-ply Kiwipete traversal, got {visited}"
        );

        // Verify safe fallback beyond HASH_STACK_CAP without panicking.
        for _ in 0..(HASH_STACK_CAP + 4) {
            stack.push_null();
        }
        assert_eq!(
            stack.current_keys(&kiwipete),
            CorrKeys::from_board(kiwipete.board())
        );
        for _ in 0..(HASH_STACK_CAP + 4) {
            stack.pop();
        }
        assert_eq!(stack.ply, 0);
        assert_eq!(
            stack.current_keys(&kiwipete),
            CorrKeys::from_board(kiwipete.board())
        );
    }

    #[test]
    fn side_to_move_isolation_and_sign_symmetry() {
        let white_pos =
            pos_from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
        let black_pos =
            pos_from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3");

        let mut pos_hist = Box::new(CorrectionHistory::new());
        let mut neg_hist = Box::new(CorrectionHistory::new());

        pos_hist.update(&white_pos, 6, 180, 2);
        neg_hist.update(&white_pos, 6, -180, 2);

        let pos_corr = pos_hist.correction(&white_pos, 2);
        let neg_corr = neg_hist.correction(&white_pos, 2);
        assert!(pos_corr > 0);
        assert_eq!(
            pos_corr, -neg_corr,
            "positive/negative updates must be symmetric"
        );

        // Updating White's bucket must not leak into Black's side-to-move bucket.
        assert_eq!(pos_hist.correction(&black_pos, 2), 0);
    }

    #[test]
    fn converges_smoothly_toward_target_error_for_both_scales() {
        let pos =
            pos_from_fen("r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7");

        for (margin_scale, target_error) in [(1i32, 85i32), (2, 190), (2, -220)] {
            let mut hist = Box::new(CorrectionHistory::new());
            let raw_eval = 40;
            let best_score = raw_eval + target_error;

            let mut prev_err = target_error.abs();
            for _ in 0..40 {
                let corr = hist.correction(&pos, margin_scale);
                let static_eval = raw_eval + corr;
                let diff = best_score - static_eval;
                hist.update(&pos, 8, diff, margin_scale);

                let new_corr = hist.correction(&pos, margin_scale);
                let new_err = (target_error - new_corr).abs();
                assert!(
                    new_err <= prev_err,
                    "correction overshot or diverged: prev_err={prev_err}, new_err={new_err}"
                );
                prev_err = new_err;
            }

            let final_corr = hist.correction(&pos, margin_scale);
            assert!(
                (final_corr - target_error).abs() <= 2,
                "expected convergence near {target_error} (scale={margin_scale}), got {final_corr}"
            );
        }
    }

    #[test]
    fn clamps_extreme_errors_within_bounds() {
        let pos = pos_from_fen("r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R w - - 0 10");

        for margin_scale in [1, 2] {
            let max_corr = MAX_CORRECTION_NORM * margin_scale;

            let mut pos_hist = Box::new(CorrectionHistory::new());
            let mut neg_hist = Box::new(CorrectionHistory::new());
            for _ in 0..100 {
                pos_hist.update(&pos, 16, 10_000, margin_scale);
                neg_hist.update(&pos, 16, -10_000, margin_scale);
            }

            let high = pos_hist.correction(&pos, margin_scale);
            let low = neg_hist.correction(&pos, margin_scale);
            assert!(high > 0 && high <= max_corr, "high={high} max={max_corr}");
            assert!(low < 0 && low >= -max_corr, "low={low} max={max_corr}");
            assert_eq!(high, max_corr);
            assert_eq!(low, -max_corr);
        }
    }

    #[test]
    fn pawn_and_non_pawn_tables_contribute_independently() {
        let base =
            pos_from_fen("r1bqk2r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4");
        let same_pawns_diff_pieces =
            pos_from_fen("4k3/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/4K3 w - - 0 10");
        let same_white_np_only = pos_from_fen("4k3/8/8/8/8/2N2N2/8/R1BQKB1R w - - 0 10");
        let same_black_np_only = pos_from_fen("r1bqk2r/8/2n2n2/8/8/8/8/4K3 w - - 0 10");

        let mut hist = Box::new(CorrectionHistory::new());
        for _ in 0..4 {
            hist.update(&base, 8, 200, 2);
        }

        let total = hist.correction(&base, 2);
        let pawn_only = hist.correction(&same_pawns_diff_pieces, 2);
        let wnp_only = hist.correction(&same_white_np_only, 2);
        let bnp_only = hist.correction(&same_black_np_only, 2);

        assert!(pawn_only > 0, "pawn table should contribute independently");
        assert!(
            wnp_only > 0,
            "white non-pawn table should contribute independently"
        );
        assert!(
            bnp_only > 0,
            "black non-pawn table should contribute independently"
        );
        // Pawn has weight 1.0 while each non-pawn table has weight 0.5.
        assert_eq!(wnp_only, bnp_only);
        assert!(
            (pawn_only - 2 * wnp_only).abs() <= 2,
            "pawn_only={pawn_only}, wnp_only={wnp_only}"
        );
        assert!(
            (total - (pawn_only + wnp_only + bnp_only)).abs() <= 2,
            "total={total}, sum={}",
            pawn_only + wnp_only + bnp_only
        );
    }

    #[test]
    fn tt_static_eval_remains_raw_uncorrected_eval() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64};
        use std::time::Instant;

        use crate::engine::eval::Evaluator;
        use crate::engine::position_hash;
        use crate::engine::search::negamax::{SearchWorker, Window};
        use crate::engine::search::types::INFINITY;
        use crate::engine::tt::TranspositionTable;

        // Halfmoves = 30 exercises both correction history and rule-50 dampening.
        let pos =
            pos_from_fen("r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 30 15");
        let root_hash = position_hash(&pos);
        let evaluator = Evaluator::new();
        let expected_raw = evaluator.evaluate_raw(&pos);

        let tt = Arc::new(TranspositionTable::new(1));
        let stop = Arc::new(AtomicBool::new(false));
        let nodes = Arc::new(AtomicU64::new(0));

        let mut corr_hist = Box::new(CorrectionHistory::new());
        for _ in 0..15 {
            corr_hist.update(&pos, 10, 500, 2);
        }
        let corr = corr_hist.correction(&pos, 2);
        assert!(corr >= 200, "expected large seeded correction, got {corr}");

        let mut worker = Box::new(SearchWorker::new(
            Arc::clone(&tt),
            evaluator,
            &pos,
            &[],
            root_hash,
            corr_hist,
            Arc::clone(&stop),
            Arc::clone(&stop),
            Arc::clone(&stop),
            true,
            Instant::now(),
            None,
            false,
            None,
            None,
            nodes,
        ));

        let mut fast_pos = crate::engine::board::FastPos::from_chess(&pos);
        let root_moves: Vec<_> = pos.legal_moves().into_iter().collect();
        let root_fast_moves: Vec<_> = root_moves
            .iter()
            .map(crate::engine::board::FastMove::from_shakmaty)
            .collect();
        let _outcome = worker.search_root(
            &mut fast_pos,
            &root_fast_moves,
            &[],
            3,
            Window {
                alpha: -INFINITY,
                beta: INFINITY,
            },
            None,
        );

        let root_entry = tt
            .probe(root_hash)
            .expect("root position must be cached in TT");
        assert_eq!(
            root_entry.static_eval,
            Some(expected_raw as i16),
            "TT static_eval must store raw un-corrected, un-dampened eval"
        );

        // Also verify child nodes stored by negamax/quiescence retain exact raw eval.
        let mut checked_children = 0usize;
        for mv in &root_moves {
            let mut child = pos.clone();
            child.play_unchecked(mv);
            if child.is_check() {
                continue;
            }
            if let Some(entry) = tt.probe(position_hash(&child))
                && let Some(cached) = entry.static_eval
            {
                assert_eq!(
                    i32::from(cached),
                    evaluator.evaluate_raw(&child),
                    "child TT static_eval must remain raw un-corrected eval"
                );
                checked_children += 1;
            }
        }
        assert!(
            checked_children > 0,
            "expected at least one non-check child position to be cached in TT"
        );
    }

    #[test]
    fn searcher_persists_corrhist_across_moves_and_resets_on_clear() {
        use crate::engine::search::{SearchLimits, Searcher};

        let pos =
            pos_from_fen("r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7");
        let mut s1 = Searcher::with_hash_mb(4);
        let mut s2 = Searcher::with_hash_mb(4);
        let limits = SearchLimits {
            depth: Some(5),
            ..SearchLimits::default()
        };

        let r1_first = s1.search_simple(&pos, &limits);
        // After a search, `s1`'s persistent corrhist is populated (not cleared).
        let r1_after_clear = {
            s1.clear();
            s1.search_simple(&pos, &limits)
        };
        let r2_fresh = s2.search_simple(&pos, &limits);

        // Clearing `s1` restores exact determinism with a fresh `Searcher`.
        assert_eq!(r1_first.nodes, r2_fresh.nodes);
        assert_eq!(r1_after_clear.nodes, r2_fresh.nodes);
        assert_eq!(r1_after_clear.score, r2_fresh.score);
        assert_eq!(r1_after_clear.best_move, r2_fresh.best_move);
    }
}
