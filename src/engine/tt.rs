//! Lockless transposition table using Hyatt XOR key verification, static eval caching, and prefetch.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use shakmaty::{Bitboard, CastlingSide, Chess, Color, Move, Position, Rank, Role, Square, attacks};

/// Default transposition table size in megabytes.
pub const DEFAULT_HASH_MB: usize = 64;
/// Minimum transposition table size in megabytes.
pub const MIN_HASH_MB: usize = 1;
/// Maximum transposition table size in megabytes.
pub const MAX_HASH_MB: usize = 4096;

/// Score bound type stored in a transposition table entry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum TTFlag {
    Exact = 1,
    LowerBound = 2,
    UpperBound = 3,
}

impl TTFlag {
    #[inline]
    const fn from_bits(bits: u64) -> Option<Self> {
        match bits {
            1 => Some(Self::Exact),
            2 => Some(Self::LowerBound),
            3 => Some(Self::UpperBound),
            _ => None,
        }
    }
}

/// Compact 16-bit move encoding: `from` (6 bits) | `to` (6 bits) | `promo` (3 bits).
///
/// `PackedMove::NONE` (`0`) represents no move; no legal move has `from == to == A1`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedMove(u16);

impl PackedMove {
    pub const NONE: Self = Self(0);

    #[must_use]
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    #[inline]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[must_use]
    #[inline]
    pub const fn from_raw(raw: u16) -> Self {
        Self(raw)
    }

    #[must_use]
    pub fn from_move(mv: &Move) -> Self {
        let Some(from) = mv.from() else {
            return Self::NONE;
        };
        let to = mv.to();
        let promo: u16 = match mv {
            Move::Normal {
                promotion: Some(role),
                ..
            } => match role {
                Role::Knight => 1,
                Role::Bishop => 2,
                Role::Rook => 3,
                Role::Queen => 4,
                Role::Pawn | Role::King => 0,
            },
            _ => 0,
        };
        Self((from as u16) | ((to as u16) << 6) | (promo << 12))
    }

    #[must_use]
    #[inline]
    pub fn matches(self, mv: &Move) -> bool {
        !self.is_none() && Self::from_move(mv) == self
    }

    /// Reconstruct a legal [`Move`] in `pos` from this compact encoding, if valid.
    ///
    /// Performs a zero-allocation bitboard pseudo-legal and king-safety check instead of
    /// calling `pos.is_legal(&mv)` (which allocates a `MoveList` via `san_candidates`).
    #[must_use]
    pub fn to_move(self, pos: &Chess) -> Option<Move> {
        if self.is_none() {
            return None;
        }
        let from = Square::new(u32::from(self.0 & 0x3F));
        let to = Square::new(u32::from((self.0 >> 6) & 0x3F));
        if from == to {
            return None;
        }
        let promo_bits = (self.0 >> 12) & 0x7;

        let us = pos.turn();
        let them = !us;
        let board = pos.board();
        let piece = board.piece_at(from)?;
        if piece.color != us {
            return None;
        }

        let promotion = match promo_bits {
            0 => None,
            1 => Some(Role::Knight),
            2 => Some(Role::Bishop),
            3 => Some(Role::Rook),
            4 => Some(Role::Queen),
            _ => return None,
        };

        let our_king = board.king_of(us)?;
        let occ = board.occupied();

        // Castling: encoded as king square -> own rook square with no promotion.
        if piece.role == Role::King
            && promotion.is_none()
            && board
                .piece_at(to)
                .is_some_and(|p| p.color == us && p.role == Role::Rook)
        {
            let side = if from.file() < to.file() {
                CastlingSide::KingSide
            } else {
                CastlingSide::QueenSide
            };
            let castles = pos.castles();
            if castles.rook(us, side) != Some(to) {
                return None;
            }
            if (castles.path(us, side) & occ).any() {
                return None;
            }
            let king_to = side.king_to(us);
            let rook_to = side.rook_to(us);
            let occ_no_king = occ ^ Bitboard::from_square(from);
            let king_path = attacks::between(from, king_to).with(from);
            for sq in king_path {
                if board.attacks_to(sq, them, occ_no_king).any() {
                    return None;
                }
            }
            let occ_after =
                (occ_no_king ^ Bitboard::from_square(to)) | Bitboard::from_square(rook_to);
            if board.attacks_to(king_to, them, occ_after).any() {
                return None;
            }
            return Some(Move::Castle {
                king: from,
                rook: to,
            });
        }

        // En passant: pawn moving diagonally onto the raw EP target square.
        if piece.role == Role::Pawn
            && promotion.is_none()
            && from.file() != to.file()
            && pos.maybe_ep_square() == Some(to)
        {
            if !attacks::pawn_attacks(us, from).contains(to) {
                return None;
            }
            let cap_sq = Square::from_coords(to.file(), from.rank());
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(to);
            if board
                .attacks_to(our_king, them, occ_after)
                .without(cap_sq)
                .any()
            {
                return None;
            }
            return Some(Move::EnPassant { from, to });
        }

        // Normal move (quiet, capture, or promotion).
        let capture = match board.piece_at(to) {
            Some(target) if target.color == us => return None,
            Some(target) if target.role == Role::King => return None,
            Some(target) => Some(target.role),
            None => None,
        };

        // Pseudo-legal geometry and occupancy validation.
        match piece.role {
            Role::Pawn => {
                let promo_rank = match us {
                    Color::White => Rank::Eighth,
                    Color::Black => Rank::First,
                };
                if (to.rank() == promo_rank) != promotion.is_some() {
                    return None;
                }
                if capture.is_some() {
                    if !attacks::pawn_attacks(us, from).contains(to) {
                        return None;
                    }
                } else {
                    let delta = i32::from(u8::from(to)) - i32::from(u8::from(from));
                    match us {
                        Color::White => {
                            if delta == 8 {
                                // Single push onto empty square.
                            } else if delta == 16 && from.rank() == Rank::Second {
                                let mid = Square::new(u32::from(from) + 8);
                                if occ.contains(mid) {
                                    return None;
                                }
                            } else {
                                return None;
                            }
                        }
                        Color::Black => {
                            if delta == -8 {
                                // Single push onto empty square.
                            } else if delta == -16 && from.rank() == Rank::Seventh {
                                let mid = Square::new(u32::from(from) - 8);
                                if occ.contains(mid) {
                                    return None;
                                }
                            } else {
                                return None;
                            }
                        }
                    }
                }
            }
            Role::Knight => {
                if promotion.is_some() || !attacks::knight_attacks(from).contains(to) {
                    return None;
                }
            }
            Role::Bishop => {
                if promotion.is_some() || !attacks::bishop_attacks(from, occ).contains(to) {
                    return None;
                }
            }
            Role::Rook => {
                if promotion.is_some() || !attacks::rook_attacks(from, occ).contains(to) {
                    return None;
                }
            }
            Role::Queen => {
                if promotion.is_some() || !attacks::queen_attacks(from, occ).contains(to) {
                    return None;
                }
            }
            Role::King => {
                if promotion.is_some() || !attacks::king_attacks(from).contains(to) {
                    return None;
                }
            }
        }

        // Legality: own king must not be left in check after the move.
        let occ_after = (occ ^ Bitboard::from_square(from)) | Bitboard::from_square(to);
        let king_sq = if piece.role == Role::King {
            to
        } else {
            our_king
        };
        if board.attacks_to(king_sq, them, occ_after).without(to).any() {
            return None;
        }

        Some(Move::Normal {
            role: piece.role,
            from,
            capture,
            to,
            promotion,
        })
    }
}

/// Decoded transposition table entry returned by [`TranspositionTable::probe`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TTEntry {
    pub best_move: PackedMove,
    pub depth: i8,
    pub score: i16,
    pub static_eval: Option<i16>,
    pub flag: TTFlag,
}

const FLAG_SHIFT: u32 = 40;
const FLAG_MASK: u64 = 0x3;
const AGE_SHIFT: u32 = 42;
const AGE_MASK: u8 = 0x3F;
const STATIC_EVAL_SHIFT: u32 = 48;
const EVAL_NONE_SENTINEL: i16 = i16::MIN;

#[inline]
const fn pack_data(
    best_move: PackedMove,
    score: i16,
    static_eval: Option<i16>,
    depth: i8,
    flag: TTFlag,
    age: u8,
) -> u64 {
    let mv_bits = best_move.raw() as u64;
    let score_bits = (score as u16) as u64;
    let depth_bits = (depth as u8) as u64;
    let flag_bits = flag as u64;
    let age_bits = (age & AGE_MASK) as u64;
    let eval_raw = match static_eval {
        Some(v) => {
            if v == EVAL_NONE_SENTINEL {
                EVAL_NONE_SENTINEL + 1
            } else {
                v
            }
        }
        None => EVAL_NONE_SENTINEL,
    };
    let eval_bits = (eval_raw as u16) as u64;

    mv_bits
        | (score_bits << 16)
        | (depth_bits << 32)
        | (flag_bits << FLAG_SHIFT)
        | (age_bits << AGE_SHIFT)
        | (eval_bits << STATIC_EVAL_SHIFT)
}

#[inline]
const fn unpack_move(data: u64) -> PackedMove {
    PackedMove::from_raw((data & 0xFFFF) as u16)
}

#[inline]
const fn unpack_score(data: u64) -> i16 {
    ((data >> 16) & 0xFFFF) as u16 as i16
}

#[inline]
const fn unpack_depth(data: u64) -> i8 {
    ((data >> 32) & 0xFF) as u8 as i8
}

#[inline]
const fn unpack_flag(data: u64) -> Option<TTFlag> {
    TTFlag::from_bits((data >> FLAG_SHIFT) & FLAG_MASK)
}

#[inline]
const fn unpack_age(data: u64) -> u8 {
    ((data >> AGE_SHIFT) as u8) & AGE_MASK
}

#[inline]
const fn unpack_static_eval(data: u64) -> Option<i16> {
    let raw = ((data >> STATIC_EVAL_SHIFT) & 0xFFFF) as u16 as i16;
    if raw == EVAL_NONE_SENTINEL {
        None
    } else {
        Some(raw)
    }
}

struct AtomicTTEntry {
    /// Stores `full_key ^ data` for lockless tear detection.
    key_xor: AtomicU64,
    data: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<AtomicTTEntry>() == 16);

impl AtomicTTEntry {
    const fn empty() -> Self {
        Self {
            key_xor: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

/// Thread-safe, lockless transposition table shared across Lazy SMP search threads.
pub struct TranspositionTable {
    entries: Box<[AtomicTTEntry]>,
    mask: usize,
    size_mb: usize,
    age: AtomicU8,
}

impl TranspositionTable {
    /// Allocate a transposition table sized to at most `size_mb` MB (clamped to
    /// `MIN_HASH_MB..=MAX_HASH_MB`, rounded down to a power-of-two entry count).
    #[must_use]
    pub fn new(size_mb: usize) -> Self {
        let clamped_mb = size_mb.clamp(MIN_HASH_MB, MAX_HASH_MB);
        let entry_size = std::mem::size_of::<AtomicTTEntry>();
        let bytes = clamped_mb.saturating_mul(1024 * 1024);
        let raw_entries = (bytes / entry_size).max(1);
        let num_entries = 1usize << raw_entries.ilog2();
        let entries: Vec<AtomicTTEntry> =
            (0..num_entries).map(|_| AtomicTTEntry::empty()).collect();

        Self {
            entries: entries.into_boxed_slice(),
            mask: num_entries - 1,
            size_mb: clamped_mb,
            age: AtomicU8::new(0),
        }
    }

    #[must_use]
    pub const fn size_mb(&self) -> usize {
        self.size_mb
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    const fn index(&self, key: u64) -> usize {
        (key as usize) & self.mask
    }

    /// Hint the CPU to prefetch the cache line holding `key` into L1 cache.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let ptr = std::ptr::from_ref(&self.entries[self.index(key)]).cast::<i8>();
            // SAFETY: `ptr` points to a valid entry in `self.entries`; `_mm_prefetch` is a
            // read-only hardware cache hint with no observable memory side effect.
            unsafe {
                core::arch::x86_64::_mm_prefetch(ptr, core::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = key;
        }
    }

    #[must_use]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let slot = &self.entries[self.index(key)];
        let data = slot.data.load(Ordering::Relaxed);
        let key_xor = slot.key_xor.load(Ordering::Relaxed);

        if (key_xor ^ data) != key {
            return None;
        }
        let flag = unpack_flag(data)?;

        Some(TTEntry {
            best_move: unpack_move(data),
            depth: unpack_depth(data),
            score: unpack_score(data),
            static_eval: unpack_static_eval(data),
            flag,
        })
    }

    pub fn store(
        &self,
        key: u64,
        best_move: PackedMove,
        depth: i8,
        score: i16,
        static_eval: Option<i16>,
        flag: TTFlag,
    ) {
        let age = self.age.load(Ordering::Relaxed) & AGE_MASK;
        let slot = &self.entries[self.index(key)];

        let prev_data = slot.data.load(Ordering::Relaxed);
        let prev_key_xor = slot.key_xor.load(Ordering::Relaxed);
        let prev_flag = unpack_flag(prev_data);
        let same_key = prev_flag.is_some() && (prev_key_xor ^ prev_data) == key;

        // Preserve any existing best move or static eval for the same position when omitted.
        let final_move = if best_move.is_none() && same_key {
            unpack_move(prev_data)
        } else {
            best_move
        };
        let final_static_eval = if static_eval.is_none() && same_key {
            unpack_static_eval(prev_data)
        } else {
            static_eval
        };

        let should_replace = prev_flag.is_none()
            || unpack_age(prev_data) != age
            || flag == TTFlag::Exact
            || depth >= unpack_depth(prev_data);

        if should_replace {
            let new_data = pack_data(final_move, score, final_static_eval, depth, flag, age);
            slot.key_xor.store(key ^ new_data, Ordering::Relaxed);
            slot.data.store(new_data, Ordering::Relaxed);
        }
    }

    pub fn clear(&self) {
        for slot in &self.entries {
            slot.key_xor.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
        self.age.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        self.age.fetch_add(1, Ordering::Relaxed);
    }

    /// Estimate table occupancy in permille (`0..=1000`) for the current search generation.
    #[must_use]
    pub fn hashfull(&self) -> u32 {
        let age = self.age.load(Ordering::Relaxed) & AGE_MASK;
        let sample_size = self.entries.len().min(1000);
        if sample_size == 0 {
            return 0;
        }
        let used = self.entries[..sample_size]
            .iter()
            .filter(|slot| {
                let data = slot.data.load(Ordering::Relaxed);
                unpack_flag(data).is_some() && unpack_age(data) == age
            })
            .count();
        ((used * 1000) / sample_size) as u32
    }
}

impl Default for TranspositionTable {
    fn default() -> Self {
        Self::new(DEFAULT_HASH_MB)
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::{CastlingMode, EnPassantMode, fen::Fen};

    use super::*;

    /// Reference implementation matching the original `PackedMove::to_move` using `pos.is_legal`.
    fn reference_to_move(pm: PackedMove, pos: &Chess) -> Option<Move> {
        if pm.is_none() {
            return None;
        }
        let from = Square::new(u32::from(pm.raw() & 0x3F));
        let to = Square::new(u32::from((pm.raw() >> 6) & 0x3F));
        let promo_bits = (pm.raw() >> 12) & 0x7;

        let board = pos.board();
        let piece = board.piece_at(from)?;
        if piece.color != pos.turn() {
            return None;
        }

        let promotion = match promo_bits {
            0 => None,
            1 => Some(Role::Knight),
            2 => Some(Role::Bishop),
            3 => Some(Role::Rook),
            4 => Some(Role::Queen),
            _ => return None,
        };

        let mv = if piece.role == Role::King
            && promotion.is_none()
            && board
                .piece_at(to)
                .is_some_and(|p| p.color == piece.color && p.role == Role::Rook)
        {
            Move::Castle {
                king: from,
                rook: to,
            }
        } else if piece.role == Role::Pawn
            && promotion.is_none()
            && from.file() != to.file()
            && pos.ep_square(EnPassantMode::Legal) == Some(to)
        {
            Move::EnPassant { from, to }
        } else {
            let capture = match board.piece_at(to) {
                Some(target) if target.color == piece.color => return None,
                Some(target) => Some(target.role),
                None => None,
            };
            Move::Normal {
                role: piece.role,
                from,
                capture,
                to,
                promotion,
            }
        };

        pos.is_legal(&mv).then_some(mv)
    }

    fn verify_all_packed_moves(fen: &str, mode: CastlingMode) {
        let pos: Chess = fen.parse::<Fen>().unwrap().into_position(mode).unwrap();

        let legals = pos.legal_moves();
        for mv in &legals {
            let pm = PackedMove::from_move(mv);
            assert_eq!(
                pm.to_move(&pos).as_ref(),
                Some(mv),
                "legal move {mv:?} failed roundtrip on {fen}"
            );
        }

        // Exhaustively check all 64 x 64 x 5 (plus invalid promo bits 5..=7) combinations.
        let mut legal_found = 0usize;
        for promo in 0u16..8 {
            for from in 0u16..64 {
                for to in 0u16..64 {
                    let raw = from | (to << 6) | (promo << 12);
                    let pm = PackedMove::from_raw(raw);
                    let fast = pm.to_move(&pos);
                    let expected = reference_to_move(pm, &pos);
                    assert_eq!(
                        fast, expected,
                        "mismatch for raw={raw:#06x} (from={from}, to={to}, promo={promo}) on {fen}"
                    );
                    if fast.is_some() {
                        legal_found += 1;
                    }
                }
            }
        }
        assert_eq!(
            legal_found,
            legals.len(),
            "decoded legal move count mismatch on {fen}"
        );
    }

    #[test]
    fn fast_to_move_matches_shakmaty_exhaustively() {
        let standard_fens = [
            // Startpos
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            // Kiwipete (castling, captures, pins, promotions)
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            // Legal en passant + capture + castling
            "r1bq1rk1/ppp1b1pp/2n1p3/3pPp2/3P4/2N2N2/PPP1BPPP/R1BQ1RK1 w - f6 0 8",
            // Horizontal EP pin (f5xe6 illegal because white king on a5 exposed to black rook on h5)
            "8/8/8/K1pP3r/8/8/8/7k w - c6 0 1",
            // Reversed horizontal EP pin (black to move)
            "7K/8/8/8/R3pP1k/8/8/8 b - f3 0 1",
            // EP resolving pawn check (e5xf6 captures checking pawn on f5)
            "7k/8/8/4Pp2/4K3/8/8/8 w - f6 0 1",
            // EP interposing a bishop check on f6
            "7k/6b1/8/4Pp2/3K4/8/8/8 w - f6 0 1",
            // In single check (slider) with pinned defenders
            "4r2k/8/8/8/8/4N3/3R4/4K3 w - - 0 1",
            // Double check (only king moves legal)
            "4r2k/8/8/8/6b1/8/8/4K3 w - - 0 1",
            // Promotions (quiet, capture, pinned pawn)
            "1n1r3k/2P5/8/8/8/8/8/2K5 w - - 0 1",
            // Black promotions on first rank
            "7k/8/8/8/8/8/4p1p1/K2N1R2 b - - 0 1",
            // Castling blocked / through check / while in check
            "r3k2r/8/8/8/8/2b5/8/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/8/8/4r3/8/R3K2R w KQkq - 0 1",
            // Promotion and castling tactics (Perft position 5)
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];

        for fen in standard_fens {
            verify_all_packed_moves(fen, CastlingMode::Standard);
        }

        // Chess960 positions: overlapping king/rook destinations, pinned castling rook on backrank.
        let chess960_fens = [
            "rk2r2q/pppppppp/8/8/8/8/PPPPPPPP/RK2R2Q w AEae - 0 1",
            "1rk1r3/8/8/8/8/8/8/1RK1R3 w BEbe - 0 1",
            // Backrank enemy rook behind castling rook (O-O-O exposes king on c1 if rook moves!)
            "6k1/8/8/8/8/8/8/rR3K1R w BH - 0 1",
            // King starts on g1, rook on h1 (king_to == king in O-O)
            "4k3/8/8/8/8/8/8/R5KR w AH - 0 1",
            // King starts on f1, rook on g1 (king_to == rook, rook_to == king)
            "4k3/8/8/8/8/8/8/R4KR1 w AG - 0 1",
        ];

        for fen in chess960_fens {
            verify_all_packed_moves(fen, CastlingMode::Chess960);
        }
    }
}
