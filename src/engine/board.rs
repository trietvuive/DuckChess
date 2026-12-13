//! Fast internal chess position (`FastPos`), compact 16-bit move (`FastMove`),
//! O(1) incremental make/unmake + null move, direct legal move generation,
//! Polyglot-compatible `Zobrist64` hashing, and incremental structural hashes.
//!
//! `shakmaty::Chess` is kept strictly at the UCI/FEN/Book boundary; search and
//! evaluation run natively on `FastPos` with zero `Setup::validate()` calls in
//! NMP and zero `Chess::clone()` / `legal_moves()` calls per node.

use std::sync::LazyLock;

use shakmaty::zobrist::{Zobrist64, ZobristHash, ZobristValue};
use shakmaty::{
    Bitboard, CastlingSide, Chess, Color, EnPassantMode, File, Move, Piece, Position, Rank, Role,
    Square, attacks,
};

use super::search::corrhist::{CORRHIST_MASK, CorrKeys, PSQ_KEYS};
use super::tt::PackedMove;

/// Sentinel for "no square" (en passant or absent castling rook).
pub const NO_SQ: u8 = 64;

/// Empty square sentinel in the 64-byte piece mailbox.
pub const EMPTY: u8 = 0;

/// Maximum moves in a single chess position (matching `shakmaty::MoveList`).
pub const MAX_FAST_MOVES: usize = 256;

/// Initial pre-allocated depth of the `StateInfo` undo stack.
const INITIAL_STATE_CAP: usize = 256;

// Castling right bitflags.
pub const CASTLE_WK: u8 = 1 << 0;
pub const CASTLE_WQ: u8 = 1 << 1;
pub const CASTLE_BK: u8 = 1 << 2;
pub const CASTLE_BQ: u8 = 1 << 3;

const NOT_FILE_A: Bitboard = Bitboard(!0x0101_0101_0101_0101);
const NOT_FILE_H: Bitboard = Bitboard(!0x8080_8080_8080_8080);

// FastMove 4-bit flags (stored in bits 12..16).
// Bit 2 (0x4): capture flag.
// Bit 3 (0x8): promotion flag (low 2 bits encode N=0, B=1, R=2, Q=3).
const FLAG_QUIET: u16 = 0;
const FLAG_DOUBLE_PUSH: u16 = 1;
const FLAG_CASTLE_KS: u16 = 2;
const FLAG_CASTLE_QS: u16 = 3;
const FLAG_CAPTURE: u16 = 4;
const FLAG_EN_PASSANT: u16 = 5;
const FLAG_PROMO_BASE: u16 = 8; // 8=N, 9=B, 10=R, 11=Q
const FLAG_CAP_PROMO_BASE: u16 = 12; // 12=xN, 13=xB, 14=xR, 15=xQ

const ROLES: [Role; 6] = [
    Role::Pawn,
    Role::Knight,
    Role::Bishop,
    Role::Rook,
    Role::Queen,
    Role::King,
];

#[inline]
pub const fn color_idx(color: Color) -> usize {
    match color {
        Color::White => 0,
        Color::Black => 1,
    }
}

#[inline]
pub const fn role_idx(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

/// Encode `(color, role)` into a non-zero mailbox byte:
/// White: `1..=6` (`P..K`), Black: `9..=14` (`p..k`).
#[inline]
pub const fn piece_code(color: Color, role: Role) -> u8 {
    ((color_idx(color) << 3) | (role_idx(role) + 1)) as u8
}

/// Extract the [`Color`] of a non-empty mailbox piece code.
#[inline]
pub const fn code_color(code: u8) -> Color {
    if (code & 8) == 0 {
        Color::White
    } else {
        Color::Black
    }
}

/// Extract the [`Role`] index (`0..6`) of a non-empty mailbox piece code.
#[inline]
pub const fn code_role_idx(code: u8) -> usize {
    ((code & 7) - 1) as usize
}

/// Extract the [`Role`] of a non-empty mailbox piece code.
#[inline]
pub const fn code_role(code: u8) -> Role {
    ROLES[code_role_idx(code)]
}

#[inline]
const fn promo_offset(role: Role) -> u16 {
    match role {
        Role::Knight => 0,
        Role::Bishop => 1,
        Role::Rook => 2,
        Role::Queen => 3,
        Role::Pawn | Role::King => 0,
    }
}

/// Compact 16-bit internal chess move (`from: 6 | to: 6 | flags: 4`).
///
/// Castling encodes `from = king_sq` and `to = rook_sq` (matching both
/// `shakmaty::Move::Castle` and `PackedMove`, and supporting Chess960).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FastMove(u16);

impl FastMove {
    pub const NONE: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn new(from: Square, to: Square, flags: u16) -> Self {
        Self((from as u16) | ((to as u16) << 6) | (flags << 12))
    }

    #[inline]
    #[must_use]
    pub const fn quiet(from: Square, to: Square) -> Self {
        Self::new(from, to, FLAG_QUIET)
    }

    #[inline]
    #[must_use]
    pub const fn double_push(from: Square, to: Square) -> Self {
        Self::new(from, to, FLAG_DOUBLE_PUSH)
    }

    #[inline]
    #[must_use]
    pub const fn castle_ks(king: Square, rook: Square) -> Self {
        Self::new(king, rook, FLAG_CASTLE_KS)
    }

    #[inline]
    #[must_use]
    pub const fn castle_qs(king: Square, rook: Square) -> Self {
        Self::new(king, rook, FLAG_CASTLE_QS)
    }

    #[inline]
    #[must_use]
    pub const fn capture(from: Square, to: Square) -> Self {
        Self::new(from, to, FLAG_CAPTURE)
    }

    #[inline]
    #[must_use]
    pub const fn en_passant(from: Square, to: Square) -> Self {
        Self::new(from, to, FLAG_EN_PASSANT)
    }

    #[inline]
    #[must_use]
    pub const fn promotion(from: Square, to: Square, role: Role, is_capture: bool) -> Self {
        let base = if is_capture {
            FLAG_CAP_PROMO_BASE
        } else {
            FLAG_PROMO_BASE
        };
        Self::new(from, to, base + promo_offset(role))
    }

    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn from(self) -> Square {
        Square::new((self.0 & 0x3F) as u32)
    }

    #[inline]
    #[must_use]
    pub const fn to(self) -> Square {
        Square::new(((self.0 >> 6) & 0x3F) as u32)
    }

    #[inline]
    #[must_use]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    #[inline]
    #[must_use]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 0b0100) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 0b1000) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_quiet(self) -> bool {
        (self.flags() & 0b1100) == 0
    }

    #[inline]
    #[must_use]
    pub const fn is_double_push(self) -> bool {
        self.flags() == FLAG_DOUBLE_PUSH
    }

    #[inline]
    #[must_use]
    pub const fn is_castle(self) -> bool {
        (self.flags() & !1) == FLAG_CASTLE_KS
    }

    #[inline]
    #[must_use]
    pub const fn is_castle_ks(self) -> bool {
        self.flags() == FLAG_CASTLE_KS
    }

    #[inline]
    #[must_use]
    pub const fn is_castle_qs(self) -> bool {
        self.flags() == FLAG_CASTLE_QS
    }

    #[inline]
    #[must_use]
    pub const fn is_en_passant(self) -> bool {
        self.flags() == FLAG_EN_PASSANT
    }

    #[inline]
    #[must_use]
    pub const fn promotion_role(self) -> Option<Role> {
        let f = self.flags();
        if (f & 0b1000) == 0 {
            return None;
        }
        Some(match f & 0b0011 {
            0 => Role::Knight,
            1 => Role::Bishop,
            2 => Role::Rook,
            _ => Role::Queen,
        })
    }

    /// Convert to [`PackedMove`] (`from: 6 | to: 6 | promo: 3`) in O(1).
    #[inline]
    #[must_use]
    pub const fn to_packed(self) -> PackedMove {
        if self.0 == 0 {
            return PackedMove::NONE;
        }
        let f = self.flags();
        let promo = if (f & 0b1000) != 0 { (f & 3) + 1 } else { 0 };
        PackedMove::from_raw((self.0 & 0x0FFF) | (promo << 12))
    }

    /// Convert a [`shakmaty::Move`] into a [`FastMove`] (standard/Chess960 chess).
    #[must_use]
    pub fn from_shakmaty(mv: &Move) -> Self {
        match *mv {
            Move::Normal {
                role,
                from,
                capture,
                to,
                promotion,
            } => {
                if let Some(promo) = promotion {
                    Self::promotion(from, to, promo, capture.is_some())
                } else if capture.is_some() {
                    Self::capture(from, to)
                } else if role == Role::Pawn && u8::from(from).abs_diff(u8::from(to)) == 16 {
                    Self::double_push(from, to)
                } else {
                    Self::quiet(from, to)
                }
            }
            Move::EnPassant { from, to } => Self::en_passant(from, to),
            Move::Castle { king, rook } => {
                if rook < king {
                    Self::castle_qs(king, rook)
                } else {
                    Self::castle_ks(king, rook)
                }
            }
            Move::Put { .. } => Self::NONE,
        }
    }

    /// Reconstruct the exact [`shakmaty::Move`] for `self` played from `pos`.
    #[must_use]
    pub fn to_shakmaty(self, pos: &FastPos) -> Move {
        let from = self.from();
        let to = self.to();
        if self.is_castle() {
            Move::Castle {
                king: from,
                rook: to,
            }
        } else if self.is_en_passant() {
            Move::EnPassant { from, to }
        } else {
            let role = pos.role_at(from).expect("FastMove::from must be occupied");
            let capture = if self.is_capture() {
                pos.role_at(to)
            } else {
                None
            };
            Move::Normal {
                role,
                from,
                capture,
                to,
                promotion: self.promotion_role(),
            }
        }
    }
}

/// Fixed-capacity stack move list (512 bytes, zero heap allocation).
pub struct FastMoveList {
    moves: [FastMove; MAX_FAST_MOVES],
    len: usize,
}

impl Default for FastMoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl FastMoveList {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            moves: [FastMove::NONE; MAX_FAST_MOVES],
            len: 0,
        }
    }

    #[inline]
    pub const fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub const fn truncate(&mut self, len: usize) {
        if len < self.len {
            self.len = len;
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn push(&mut self, mv: FastMove) {
        debug_assert!(self.len < MAX_FAST_MOVES);
        if self.len < MAX_FAST_MOVES {
            self.moves[self.len] = mv;
            self.len += 1;
        }
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[FastMove] {
        &self.moves[..self.len]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [FastMove] {
        &mut self.moves[..self.len]
    }

    #[inline]
    pub fn swap(&mut self, a: usize, b: usize) {
        self.moves.swap(a, b);
    }

    #[inline]
    pub fn swap_remove(&mut self, idx: usize) -> FastMove {
        let removed = self.moves[idx];
        self.len -= 1;
        self.moves[idx] = self.moves[self.len];
        removed
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, FastMove> {
        self.moves[..self.len].iter()
    }
}

impl std::ops::Index<usize> for FastMoveList {
    type Output = FastMove;

    #[inline]
    fn index(&self, idx: usize) -> &FastMove {
        debug_assert!(idx < self.len);
        &self.moves[idx]
    }
}

/// Precomputed Polyglot-compatible `Zobrist64` tables indexed directly by
/// mailbox piece code (`[16][64]`), 4-bit castling rights (`[16]`), and EP file (`[8]`).
#[derive(Debug)]
struct ZobristTables {
    piece: [[u64; 64]; 16],
    castling: [u64; 16],
    ep_file: [u64; 8],
    turn: u64,
}

static ZOBRIST: LazyLock<ZobristTables> = LazyLock::new(|| {
    let mut piece = [[0u64; 64]; 16];
    for color in [Color::White, Color::Black] {
        for role in ROLES {
            let code = piece_code(color, role) as usize;
            let p = Piece { color, role };
            for sq_idx in 0..64u32 {
                let sq = Square::new(sq_idx);
                piece[code][sq_idx as usize] = Zobrist64::zobrist_for_piece(sq, p).0;
            }
        }
    }

    let wk = Zobrist64::zobrist_for_castling_right(Color::White, CastlingSide::KingSide).0;
    let wq = Zobrist64::zobrist_for_castling_right(Color::White, CastlingSide::QueenSide).0;
    let bk = Zobrist64::zobrist_for_castling_right(Color::Black, CastlingSide::KingSide).0;
    let bq = Zobrist64::zobrist_for_castling_right(Color::Black, CastlingSide::QueenSide).0;
    let mut castling = [0u64; 16];
    for (mask, slot) in castling.iter_mut().enumerate() {
        let m = mask as u8;
        let mut h = 0u64;
        if (m & CASTLE_WK) != 0 {
            h ^= wk;
        }
        if (m & CASTLE_WQ) != 0 {
            h ^= wq;
        }
        if (m & CASTLE_BK) != 0 {
            h ^= bk;
        }
        if (m & CASTLE_BQ) != 0 {
            h ^= bq;
        }
        *slot = h;
    }

    let mut ep_file = [0u64; 8];
    for (f_idx, slot) in ep_file.iter_mut().enumerate() {
        *slot = Zobrist64::zobrist_for_en_passant_file(File::new(f_idx as u32)).0;
    }

    ZobristTables {
        piece,
        castling,
        ep_file,
        turn: Zobrist64::zobrist_for_white_turn().0,
    }
});

/// Per-ply irreversible state saved on [`FastPos::states`] for O(1) `unmake_move`
/// and `unmake_null_move`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateInfo {
    /// Full Polyglot-compatible `Zobrist64` hash (`EnPassantMode::Legal`).
    pub hash: u64,
    /// Incremental pawn structure hash (matches `corrhist::pawn_hash`).
    pub pawn_hash: u64,
    /// Incremental non-pawn, non-king hashes `[White, Black]`.
    pub non_pawn_hash: [u64; 2],
    /// 4-bit castling rights mask (`CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ`).
    pub castling_rights: u8,
    /// Raw en passant target square (`0..64`), or [`NO_SQ`] (`64`) if none.
    pub ep_sq: u8,
    /// Whether `ep_sq` currently contributes its EP file key to `hash`.
    pub ep_in_hash: bool,
    /// Halfmove clock for the 50-move draw rule.
    pub halfmoves: u16,
    /// Mailbox piece code captured by the move that reached this ply (`0` if none).
    pub captured_piece: u8,
    /// Enemy pieces giving check to `turn` in this position.
    pub checkers: Bitboard,
}

/// Fast internal chess position with dual bitboard + 64-byte mailbox representation,
/// O(1) make/unmake, O(1) null move, and Chess960 castling support.
#[derive(Clone, Debug)]
pub struct FastPos {
    by_role: [Bitboard; 6],
    by_color: [Bitboard; 2],
    occupied: Bitboard,
    mailbox: [u8; 64],
    turn: Color,
    /// Active state for the current ply (stored inline to avoid `Vec` indirection on reads).
    cur: StateInfo,
    /// Fixed per-game castling rook starting squares `[WK, WQ, BK, BQ]` (`NO_SQ` if absent).
    castling_rooks: [u8; 4],
    /// Per-square castling-rights mask ANDed with `castling_rights` on `from` and `to`.
    castling_mask: [u8; 64],
    /// Cached reference to Polyglot `Zobrist64` tables (avoids `LazyLock` check per move).
    zobrist: &'static ZobristTables,
    /// Parent state stack for O(1) `unmake_move` / `unmake_null_move`.
    states: Vec<StateInfo>,
    ply: usize,
}

impl Default for FastPos {
    fn default() -> Self {
        Self::from_chess(&Chess::default())
    }
}

impl FastPos {
    /// Construct a [`FastPos`] from a [`shakmaty::Chess`] position (Standard or Chess960).
    #[must_use]
    pub fn from_chess(pos: &Chess) -> Self {
        let mut fp = Self {
            by_role: [Bitboard::EMPTY; 6],
            by_color: [Bitboard::EMPTY; 2],
            occupied: Bitboard::EMPTY,
            mailbox: [EMPTY; 64],
            turn: Color::White,
            cur: StateInfo::default(),
            castling_rooks: [NO_SQ; 4],
            castling_mask: [0x0F; 64],
            zobrist: &ZOBRIST,
            states: Vec::with_capacity(INITIAL_STATE_CAP),
            ply: 0,
        };
        fp.reset_from_chess(pos);
        fp
    }

    /// Reset `self` in place from `pos`, reusing the existing `states` buffer without allocating.
    pub fn reset_from_chess(&mut self, pos: &Chess) {
        let board = pos.board();
        self.by_role = [
            board.pawns(),
            board.knights(),
            board.bishops(),
            board.rooks(),
            board.queens(),
            board.kings(),
        ];
        self.by_color = [board.white(), board.black()];
        self.occupied = board.occupied();
        self.turn = pos.turn();
        self.mailbox = [EMPTY; 64];

        let z = &*ZOBRIST;
        let mut hash = if self.turn == Color::White { z.turn } else { 0 };
        let mut pawn_hash = 0u64;
        let mut non_pawn_hash = [0u64; 2];

        for color in [Color::White, Color::Black] {
            let c_idx = color_idx(color);
            let color_bb = self.by_color[c_idx];
            for (r_idx, &role) in ROLES.iter().enumerate() {
                let code = piece_code(color, role);
                let bb = color_bb & self.by_role[r_idx];
                for sq in bb {
                    let s = sq as usize;
                    self.mailbox[s] = code;
                    hash ^= z.piece[code as usize][s];
                    if r_idx == 0 {
                        pawn_hash ^= PSQ_KEYS[c_idx][0][s];
                    } else if r_idx < 5 {
                        non_pawn_hash[c_idx] ^= PSQ_KEYS[c_idx][r_idx][s];
                    }
                }
            }
        }

        // Castling rights, rook starting squares, and per-square mask (Standard & Chess960).
        let castles = pos.castles();
        let mut rights = 0u8;
        self.castling_rooks = [NO_SQ; 4];
        self.castling_mask = [0x0F; 64];

        if let Some(sq) = castles.rook(Color::White, CastlingSide::KingSide) {
            rights |= CASTLE_WK;
            self.castling_rooks[0] = sq as u8;
            self.castling_mask[sq as usize] &= !CASTLE_WK;
        }
        if let Some(sq) = castles.rook(Color::White, CastlingSide::QueenSide) {
            rights |= CASTLE_WQ;
            self.castling_rooks[1] = sq as u8;
            self.castling_mask[sq as usize] &= !CASTLE_WQ;
        }
        if let Some(sq) = castles.rook(Color::Black, CastlingSide::KingSide) {
            rights |= CASTLE_BK;
            self.castling_rooks[2] = sq as u8;
            self.castling_mask[sq as usize] &= !CASTLE_BK;
        }
        if let Some(sq) = castles.rook(Color::Black, CastlingSide::QueenSide) {
            rights |= CASTLE_BQ;
            self.castling_rooks[3] = sq as u8;
            self.castling_mask[sq as usize] &= !CASTLE_BQ;
        }
        if (rights & (CASTLE_WK | CASTLE_WQ)) != 0
            && let Some(wk) = (self.by_color[0] & self.by_role[5]).first()
        {
            self.castling_mask[wk as usize] &= !(CASTLE_WK | CASTLE_WQ);
        }
        if (rights & (CASTLE_BK | CASTLE_BQ)) != 0
            && let Some(bk) = (self.by_color[1] & self.by_role[5]).first()
        {
            self.castling_mask[bk as usize] &= !(CASTLE_BK | CASTLE_BQ);
        }
        hash ^= z.castling[rights as usize];

        let (ep_sq, ep_in_hash) = match pos.ep_square(EnPassantMode::Always) {
            Some(ep) => {
                let legal = self.has_legal_ep(ep);
                if legal {
                    hash ^= z.ep_file[ep.file() as usize];
                }
                (ep as u8, legal)
            }
            None => (NO_SQ, false),
        };

        let checkers = self.compute_checkers();
        self.cur = StateInfo {
            hash,
            pawn_hash,
            non_pawn_hash,
            castling_rights: rights,
            ep_sq,
            ep_in_hash,
            halfmoves: pos.halfmoves().min(u32::from(u16::MAX)) as u16,
            captured_piece: EMPTY,
            checkers,
        };
        self.ply = 0;

        debug_assert_eq!(
            self.hash(),
            pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
        );
        debug_assert_eq!(self.checkers(), pos.checkers());
    }

    #[inline]
    #[must_use]
    pub const fn state(&self) -> &StateInfo {
        &self.cur
    }

    #[inline]
    #[must_use]
    pub const fn turn(&self) -> Color {
        self.turn
    }

    #[inline]
    #[must_use]
    pub const fn by_role(&self, role: Role) -> Bitboard {
        self.by_role[role_idx(role)]
    }

    #[inline]
    #[must_use]
    pub const fn by_color(&self, color: Color) -> Bitboard {
        self.by_color[color_idx(color)]
    }

    #[inline]
    #[must_use]
    pub const fn pawns(&self) -> Bitboard {
        self.by_role[0]
    }

    #[inline]
    #[must_use]
    pub const fn knights(&self) -> Bitboard {
        self.by_role[1]
    }

    #[inline]
    #[must_use]
    pub const fn bishops(&self) -> Bitboard {
        self.by_role[2]
    }

    #[inline]
    #[must_use]
    pub const fn rooks(&self) -> Bitboard {
        self.by_role[3]
    }

    #[inline]
    #[must_use]
    pub const fn queens(&self) -> Bitboard {
        self.by_role[4]
    }

    #[inline]
    #[must_use]
    pub const fn kings(&self) -> Bitboard {
        self.by_role[5]
    }

    #[inline]
    #[must_use]
    pub const fn rooks_and_queens(&self) -> Bitboard {
        Bitboard(self.by_role[3].0 | self.by_role[4].0)
    }

    #[inline]
    #[must_use]
    pub const fn bishops_and_queens(&self) -> Bitboard {
        Bitboard(self.by_role[2].0 | self.by_role[4].0)
    }

    #[inline]
    #[must_use]
    pub const fn white(&self) -> Bitboard {
        self.by_color[0]
    }

    #[inline]
    #[must_use]
    pub const fn black(&self) -> Bitboard {
        self.by_color[1]
    }

    #[inline]
    #[must_use]
    pub const fn us(&self) -> Bitboard {
        self.by_color[color_idx(self.turn)]
    }

    #[inline]
    #[must_use]
    pub const fn them(&self) -> Bitboard {
        self.by_color[color_idx(self.turn) ^ 1]
    }

    #[inline]
    #[must_use]
    pub const fn occupied(&self) -> Bitboard {
        self.occupied
    }

    #[inline]
    #[must_use]
    pub const fn piece_count(&self) -> usize {
        self.occupied.0.count_ones() as usize
    }

    #[inline]
    #[must_use]
    pub fn king_of(&self, color: Color) -> Option<Square> {
        (self.by_color[color_idx(color)] & self.by_role[5]).first()
    }

    #[inline]
    #[must_use]
    pub const fn piece_code_at(&self, sq: Square) -> u8 {
        self.mailbox[sq as usize]
    }

    #[inline]
    #[must_use]
    pub const fn role_at(&self, sq: Square) -> Option<Role> {
        let code = self.mailbox[sq as usize];
        if code == EMPTY {
            None
        } else {
            Some(code_role(code))
        }
    }

    #[inline]
    #[must_use]
    pub const fn color_at(&self, sq: Square) -> Option<Color> {
        let code = self.mailbox[sq as usize];
        if code == EMPTY {
            None
        } else {
            Some(code_color(code))
        }
    }

    #[inline]
    #[must_use]
    pub const fn piece_at(&self, sq: Square) -> Option<Piece> {
        let code = self.mailbox[sq as usize];
        if code == EMPTY {
            None
        } else {
            Some(Piece {
                color: code_color(code),
                role: code_role(code),
            })
        }
    }

    /// Extract the 12 piece bitboards `[WP..WK, BP..BK]` for NNUE Finny refresh.
    #[inline]
    #[must_use]
    pub const fn piece_bitboards(&self) -> [u64; 12] {
        let w = self.by_color[0].0;
        let b = self.by_color[1].0;
        let p = self.by_role[0].0;
        let n = self.by_role[1].0;
        let bi = self.by_role[2].0;
        let r = self.by_role[3].0;
        let q = self.by_role[4].0;
        let k = self.by_role[5].0;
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

    #[inline]
    #[must_use]
    pub const fn hash(&self) -> u64 {
        self.cur.hash
    }

    #[inline]
    #[must_use]
    pub const fn pawn_hash(&self) -> u64 {
        self.cur.pawn_hash
    }

    #[inline]
    #[must_use]
    pub const fn non_pawn_hashes(&self) -> [u64; 2] {
        self.cur.non_pawn_hash
    }

    #[inline]
    #[must_use]
    pub(crate) const fn corr_keys(&self) -> CorrKeys {
        CorrKeys {
            pawn: (self.cur.pawn_hash as usize) & CORRHIST_MASK,
            white_np: (self.cur.non_pawn_hash[0] as usize) & CORRHIST_MASK,
            black_np: (self.cur.non_pawn_hash[1] as usize) & CORRHIST_MASK,
        }
    }

    #[inline]
    #[must_use]
    pub const fn halfmoves(&self) -> u32 {
        self.cur.halfmoves as u32
    }

    #[inline]
    #[must_use]
    pub const fn castling_rights(&self) -> u8 {
        self.cur.castling_rights
    }

    #[inline]
    #[must_use]
    pub fn castling_rook(&self, color: Color, side: CastlingSide) -> Option<Square> {
        let idx = color_idx(color) * 2 + usize::from(side == CastlingSide::QueenSide);
        let bit = 1u8 << idx;
        if (self.cur.castling_rights & bit) != 0 {
            let sq = self.castling_rooks[idx];
            if sq < 64 {
                return Some(Square::new(u32::from(sq)));
            }
        }
        None
    }

    #[inline]
    #[must_use]
    pub const fn ep_square_raw(&self) -> Option<Square> {
        let sq = self.cur.ep_sq;
        if sq < 64 {
            Some(Square::new(sq as u32))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn checkers(&self) -> Bitboard {
        self.cur.checkers
    }

    #[inline]
    #[must_use]
    pub const fn is_check(&self) -> bool {
        self.cur.checkers.0 != 0
    }

    /// Role moved by `mv` (on the pre-move board).
    #[inline]
    #[must_use]
    pub const fn moved_role(&self, mv: FastMove) -> Role {
        if mv.is_castle() {
            Role::King
        } else {
            code_role(self.mailbox[mv.from() as usize])
        }
    }

    /// Role captured by `mv` (on the pre-move board, including en passant pawns).
    #[inline]
    #[must_use]
    pub const fn captured_role(&self, mv: FastMove) -> Option<Role> {
        if mv.is_en_passant() {
            Some(Role::Pawn)
        } else if mv.is_capture() {
            let code = self.mailbox[mv.to() as usize];
            if code == EMPTY {
                None
            } else {
                Some(code_role(code))
            }
        } else {
            None
        }
    }

    /// Exact insufficient-material check matching `shakmaty::Chess::is_insufficient_material()`.
    #[inline]
    #[must_use]
    pub const fn is_insufficient_material(&self) -> bool {
        // Any pawn, rook, or queen can force mate.
        if (self.by_role[0].0 | self.by_role[3].0 | self.by_role[4].0) != 0 {
            return false;
        }
        // Only kings, knights, and bishops remain.
        if self.by_role[1].0 != 0 {
            // KN vs K is the only insufficient material position containing a knight.
            return self.occupied.0.count_ones() <= 3;
        }
        // K vs K, KB vs K, KB vs KB (same color), or KBB... vs KB... (all same color).
        let bishops = self.by_role[2].0;
        (bishops & Bitboard::DARK_SQUARES.0) == 0 || (bishops & Bitboard::LIGHT_SQUARES.0) == 0
    }

    #[inline]
    #[must_use]
    pub const fn has_non_pawn_material(&self) -> bool {
        let non_pawns =
            self.by_role[1].0 | self.by_role[2].0 | self.by_role[3].0 | self.by_role[4].0;
        (non_pawns & self.by_color[color_idx(self.turn)].0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_promoting_pawn(&self) -> bool {
        let pre_promo = match self.turn {
            Color::White => Bitboard::from_rank(Rank::Seventh).0,
            Color::Black => Bitboard::from_rank(Rank::Second).0,
        };
        (self.by_role[0].0 & self.by_color[color_idx(self.turn)].0 & pre_promo) != 0
    }

    /// All pieces of `attacker_color` attacking `sq` given occupancy `occ`.
    #[inline]
    #[must_use]
    pub fn attackers_to(&self, sq: Square, attacker_color: Color, occ: Bitboard) -> Bitboard {
        let att = self.by_color[color_idx(attacker_color)];
        let pawns = attacks::pawn_attacks(!attacker_color, sq) & self.by_role[0];
        let knights = attacks::knight_attacks(sq) & self.by_role[1];
        let kings = attacks::king_attacks(sq) & self.by_role[5];
        let diag = attacks::bishop_attacks(sq, occ) & self.bishops_and_queens();
        let ortho = attacks::rook_attacks(sq, occ) & self.rooks_and_queens();
        (pawns | knights | kings | diag | ortho) & att
    }

    /// All pieces of BOTH colors attacking `sq` given occupancy `occ` (used by SEE).
    #[inline]
    #[must_use]
    pub fn all_attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let white_pawns = attacks::pawn_attacks(Color::Black, sq) & self.by_role[0] & self.white();
        let black_pawns = attacks::pawn_attacks(Color::White, sq) & self.by_role[0] & self.black();
        let knights = attacks::knight_attacks(sq) & self.by_role[1];
        let kings = attacks::king_attacks(sq) & self.by_role[5];
        let diag = attacks::bishop_attacks(sq, occ) & self.bishops_and_queens();
        let ortho = attacks::rook_attacks(sq, occ) & self.rooks_and_queens();
        white_pawns | black_pawns | knights | kings | diag | ortho
    }

    /// Short-circuiting attack test: `true` if any piece of `attacker_color` attacks `sq`.
    #[inline]
    #[must_use]
    pub fn is_attacked_by(&self, sq: Square, attacker_color: Color, occ: Bitboard) -> bool {
        let att = self.by_color[color_idx(attacker_color)];
        if (attacks::pawn_attacks(!attacker_color, sq) & self.by_role[0] & att).any() {
            return true;
        }
        if (attacks::knight_attacks(sq) & self.by_role[1] & att).any() {
            return true;
        }
        if (attacks::king_attacks(sq) & self.by_role[5] & att).any() {
            return true;
        }
        if (attacks::bishop_attacks(sq, occ) & self.bishops_and_queens() & att).any() {
            return true;
        }
        (attacks::rook_attacks(sq, occ) & self.rooks_and_queens() & att).any()
    }

    /// Attack test ignoring any piece sitting on `excluded_sq` (e.g. captured square in EP/TT checks).
    #[inline]
    #[must_use]
    fn is_attacked_by_excluding(
        &self,
        sq: Square,
        attacker_color: Color,
        occ: Bitboard,
        excluded_sq: Square,
    ) -> bool {
        let att = self.by_color[color_idx(attacker_color)].without(excluded_sq);
        if (attacks::pawn_attacks(!attacker_color, sq) & self.by_role[0] & att).any() {
            return true;
        }
        if (attacks::knight_attacks(sq) & self.by_role[1] & att).any() {
            return true;
        }
        if (attacks::king_attacks(sq) & self.by_role[5] & att).any() {
            return true;
        }
        if (attacks::bishop_attacks(sq, occ) & self.bishops_and_queens() & att).any() {
            return true;
        }
        (attacks::rook_attacks(sq, occ) & self.rooks_and_queens() & att).any()
    }

    #[inline]
    #[must_use]
    fn compute_checkers(&self) -> Bitboard {
        let Some(king) = self.king_of(self.turn) else {
            return Bitboard::EMPTY;
        };
        self.attackers_to(king, !self.turn, self.occupied)
    }

    /// Returns `true` if the side to move has at least one legal en passant capture onto `ep_to`.
    #[inline]
    #[must_use]
    fn has_legal_ep(&self, ep_to: Square) -> bool {
        let us = self.turn;
        let them = !us;
        let attackers = attacks::pawn_attacks(them, ep_to) & self.by_role[0] & self.us();
        if attackers.is_empty() {
            return false;
        }
        let Some(our_king) = self.king_of(us) else {
            return false;
        };
        let occ = self.occupied;
        for from in attackers {
            let cap_sq = Square::from_coords(ep_to.file(), from.rank());
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(ep_to);
            if !self.is_attacked_by_excluding(our_king, them, occ_after, cap_sq) {
                return true;
            }
        }
        false
    }

    /// Fast lone-king stalemate check (~5 ns, zero move list).
    #[inline]
    #[must_use]
    pub fn is_lone_king_stalemate(&self) -> bool {
        let Some(king_sq) = self.king_of(self.turn) else {
            return false;
        };
        let enemy = !self.turn;
        let occ = self.occupied;
        for sq in attacks::king_attacks(king_sq) {
            if !self.is_attacked_by(sq, enemy, occ) {
                return false;
            }
        }
        true
    }

    /// Fast pre-play direct check test (used by quiescence delta pruning).
    #[inline]
    #[must_use]
    pub fn gives_direct_check(&self, mv: FastMove) -> bool {
        let Some(them_king) = self.king_of(!self.turn) else {
            return false;
        };
        let to = mv.to();
        let role = mv.promotion_role().unwrap_or_else(|| self.moved_role(mv));
        let occ = self.occupied;
        match role {
            Role::Pawn => attacks::pawn_attacks(self.turn, to).contains(them_king),
            Role::Knight => attacks::knight_attacks(to).contains(them_king),
            Role::Bishop => attacks::bishop_attacks(to, occ).contains(them_king),
            Role::Rook => attacks::rook_attacks(to, occ).contains(them_king),
            Role::Queen => attacks::queen_attacks(to, occ).contains(them_king),
            Role::King => false,
        }
    }

    /// Exact pre-play check detection without modifying `self`.
    #[inline]
    #[must_use]
    pub fn gives_check(&self, mv: FastMove) -> bool {
        let us = self.turn;
        let Some(them_king) = self.king_of(!us) else {
            return false;
        };
        let occ = self.occupied;
        let our = self.us();
        let from = mv.from();
        let to = mv.to();

        if mv.is_en_passant() {
            if attacks::pawn_attacks(us, to).contains(them_king) {
                return true;
            }
            let cap_sq = Square::from_coords(to.file(), from.rank());
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(to);
            if (attacks::rook_attacks(them_king, occ_after) & our & self.rooks_and_queens()).any() {
                return true;
            }
            return (attacks::bishop_attacks(them_king, occ_after)
                & our
                & self.bishops_and_queens())
            .any();
        }

        if mv.is_castle() {
            let side = if mv.is_castle_ks() {
                CastlingSide::KingSide
            } else {
                CastlingSide::QueenSide
            };
            let king_to = side.king_to(us);
            let rook_to = side.rook_to(us);
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(to))
                | Bitboard::from_square(king_to)
                | Bitboard::from_square(rook_to);
            if attacks::rook_attacks(rook_to, occ_after).contains(them_king) {
                return true;
            }
            let our_ortho = (our & self.rooks_and_queens()).without(to);
            return (attacks::rook_attacks(them_king, occ_after) & our_ortho).any();
        }

        // Normal move (quiet, double push, capture, promotion).
        let occ_after = (occ ^ Bitboard::from_square(from)) | Bitboard::from_square(to);
        let moved_role = mv
            .promotion_role()
            .unwrap_or_else(|| code_role(self.mailbox[from as usize]));
        let direct = match moved_role {
            Role::Pawn => attacks::pawn_attacks(us, to).contains(them_king),
            Role::Knight => attacks::knight_attacks(to).contains(them_king),
            Role::Bishop => attacks::bishop_attacks(to, occ_after).contains(them_king),
            Role::Rook => attacks::rook_attacks(to, occ_after).contains(them_king),
            Role::Queen => attacks::queen_attacks(to, occ_after).contains(them_king),
            Role::King => false,
        };
        if direct {
            return true;
        }

        // Discovered check: `from` lies on a ray from `them_king` and `to` leaves that ray.
        let ray = attacks::ray(them_king, from);
        if ray.any() && !ray.contains(to) {
            if from.rank() == them_king.rank() || from.file() == them_king.file() {
                let our_ortho = (our & self.rooks_and_queens()).without(from);
                return (attacks::rook_attacks(them_king, occ_after) & our_ortho).any();
            }
            let our_diag = (our & self.bishops_and_queens()).without(from);
            return (attacks::bishop_attacks(them_king, occ_after) & our_diag).any();
        }
        false
    }

    #[inline]
    fn toggle_piece_bb(&mut self, c_idx: usize, r_idx: usize, sq: Square) {
        let bb = Bitboard::from_square(sq);
        self.by_color[c_idx] ^= bb;
        self.by_role[r_idx] ^= bb;
        self.occupied ^= bb;
    }

    /// Play legal move `mv` in place and compute `checkers`.
    #[inline]
    pub fn make_move(&mut self, mv: FastMove) {
        self.make_move_inner(mv, None);
    }

    /// Play legal move `mv` in place using precomputed `gives_check`, skipping
    /// `compute_checkers()` on the ~94% of moves that do not give check.
    #[inline]
    pub fn make_move_with_check(&mut self, mv: FastMove, gives_check: bool) {
        self.make_move_inner(mv, Some(gives_check));
    }

    #[inline]
    fn make_move_inner(&mut self, mv: FastMove, known_gives_check: Option<bool>) {
        let prev = self.cur;
        if self.ply < self.states.len() {
            self.states[self.ply] = prev;
        } else {
            self.states.push(prev);
        }
        let z = self.zobrist;

        let us = self.turn;
        let them = !us;
        let us_idx = color_idx(us);
        let them_idx = us_idx ^ 1;

        let from = mv.from();
        let to = mv.to();
        let from_u = from as usize;
        let to_u = to as usize;

        let mut hash = prev.hash ^ z.turn;
        if prev.ep_in_hash {
            hash ^= z.ep_file[(prev.ep_sq & 7) as usize];
        }
        let mut pawn_hash = prev.pawn_hash;
        let mut non_pawn_hash = prev.non_pawn_hash;
        let mut halfmoves = prev.halfmoves + 1;
        let mut captured_piece = EMPTY;
        let mut new_ep_sq = NO_SQ;

        if mv.is_castle() {
            let side = if mv.is_castle_ks() {
                CastlingSide::KingSide
            } else {
                CastlingSide::QueenSide
            };
            let king_to = side.king_to(us);
            let rook_to = side.rook_to(us);
            let k_code = piece_code(us, Role::King);
            let r_code = piece_code(us, Role::Rook);

            // Clear both origins first, then place both destinations (handles Chess960 overlaps).
            self.toggle_piece_bb(us_idx, 5, from);
            self.toggle_piece_bb(us_idx, 3, to);
            self.mailbox[from_u] = EMPTY;
            self.mailbox[to_u] = EMPTY;

            self.toggle_piece_bb(us_idx, 5, king_to);
            self.toggle_piece_bb(us_idx, 3, rook_to);
            self.mailbox[king_to as usize] = k_code;
            self.mailbox[rook_to as usize] = r_code;

            hash ^= z.piece[k_code as usize][from_u]
                ^ z.piece[k_code as usize][king_to as usize]
                ^ z.piece[r_code as usize][to_u]
                ^ z.piece[r_code as usize][rook_to as usize];
            non_pawn_hash[us_idx] ^=
                PSQ_KEYS[us_idx][3][to_u] ^ PSQ_KEYS[us_idx][3][rook_to as usize];
        } else if mv.is_en_passant() {
            let cap_sq = Square::from_coords(to.file(), from.rank());
            let cap_u = cap_sq as usize;
            let our_pawn = piece_code(us, Role::Pawn);
            let enemy_pawn = piece_code(them, Role::Pawn);
            captured_piece = enemy_pawn;
            halfmoves = 0;

            self.toggle_piece_bb(us_idx, 0, from);
            self.toggle_piece_bb(us_idx, 0, to);
            self.toggle_piece_bb(them_idx, 0, cap_sq);
            self.mailbox[from_u] = EMPTY;
            self.mailbox[to_u] = our_pawn;
            self.mailbox[cap_u] = EMPTY;

            hash ^= z.piece[our_pawn as usize][from_u]
                ^ z.piece[our_pawn as usize][to_u]
                ^ z.piece[enemy_pawn as usize][cap_u];
            pawn_hash ^= PSQ_KEYS[us_idx][0][from_u]
                ^ PSQ_KEYS[us_idx][0][to_u]
                ^ PSQ_KEYS[them_idx][0][cap_u];
        } else {
            let moved = self.mailbox[from_u];
            debug_assert_ne!(moved, EMPTY);
            let moved_r = code_role_idx(moved);
            let cap = self.mailbox[to_u];

            if cap != EMPTY {
                captured_piece = cap;
                halfmoves = 0;
                let cap_r = code_role_idx(cap);
                self.toggle_piece_bb(them_idx, cap_r, to);
                hash ^= z.piece[cap as usize][to_u];
                if cap_r == 0 {
                    pawn_hash ^= PSQ_KEYS[them_idx][0][to_u];
                } else if cap_r < 5 {
                    non_pawn_hash[them_idx] ^= PSQ_KEYS[them_idx][cap_r][to_u];
                }
            }

            if let Some(promo_role) = mv.promotion_role() {
                halfmoves = 0;
                let promo_r = role_idx(promo_role);
                let landed = piece_code(us, promo_role);

                self.toggle_piece_bb(us_idx, 0, from);
                self.toggle_piece_bb(us_idx, promo_r, to);
                self.mailbox[from_u] = EMPTY;
                self.mailbox[to_u] = landed;

                hash ^= z.piece[moved as usize][from_u] ^ z.piece[landed as usize][to_u];
                pawn_hash ^= PSQ_KEYS[us_idx][0][from_u];
                non_pawn_hash[us_idx] ^= PSQ_KEYS[us_idx][promo_r][to_u];
            } else {
                let from_to_bb = Bitboard::from_square(from) | Bitboard::from_square(to);
                self.by_color[us_idx] ^= from_to_bb;
                self.by_role[moved_r] ^= from_to_bb;
                self.occupied ^= from_to_bb;
                self.mailbox[from_u] = EMPTY;
                self.mailbox[to_u] = moved;

                hash ^= z.piece[moved as usize][from_u] ^ z.piece[moved as usize][to_u];
                if moved_r == 0 {
                    halfmoves = 0;
                    pawn_hash ^= PSQ_KEYS[us_idx][0][from_u] ^ PSQ_KEYS[us_idx][0][to_u];
                    if mv.is_double_push() {
                        new_ep_sq = ((from as u8) + (to as u8)) >> 1;
                    }
                } else if moved_r < 5 {
                    non_pawn_hash[us_idx] ^=
                        PSQ_KEYS[us_idx][moved_r][from_u] ^ PSQ_KEYS[us_idx][moved_r][to_u];
                }
            }
        }

        // Update castling rights & castling Zobrist key.
        let new_rights =
            prev.castling_rights & self.castling_mask[from_u] & self.castling_mask[to_u];
        if new_rights != prev.castling_rights {
            hash ^= z.castling[prev.castling_rights as usize] ^ z.castling[new_rights as usize];
        }

        self.turn = them;

        // If double pawn push, check whether opponent has a legal en passant capture.
        let mut ep_in_hash = false;
        if new_ep_sq < 64 {
            let ep = Square::new(u32::from(new_ep_sq));
            if self.has_legal_ep(ep) {
                ep_in_hash = true;
                hash ^= z.ep_file[(new_ep_sq & 7) as usize];
            }
        }

        let checkers = match known_gives_check {
            Some(false) => {
                debug_assert!(self.compute_checkers().is_empty());
                Bitboard::EMPTY
            }
            Some(true) => {
                let c = self.compute_checkers();
                debug_assert!(c.any());
                c
            }
            None => self.compute_checkers(),
        };

        self.cur = StateInfo {
            hash,
            pawn_hash,
            non_pawn_hash,
            castling_rights: new_rights,
            ep_sq: new_ep_sq,
            ep_in_hash,
            halfmoves,
            captured_piece,
            checkers,
        };
        self.ply += 1;
    }

    /// Undo the most recent [`Self::make_move`] / [`Self::make_move_with_check`] in O(1).
    #[inline]
    pub fn unmake_move(&mut self, mv: FastMove) {
        debug_assert!(self.ply > 0);
        let captured_piece = self.cur.captured_piece;
        self.ply -= 1;
        self.cur = self.states[self.ply];
        self.turn = !self.turn;

        let us = self.turn;
        let us_idx = color_idx(us);
        let them_idx = us_idx ^ 1;
        let from = mv.from();
        let to = mv.to();
        let from_u = from as usize;
        let to_u = to as usize;

        if mv.is_castle() {
            let side = if mv.is_castle_ks() {
                CastlingSide::KingSide
            } else {
                CastlingSide::QueenSide
            };
            let king_to = side.king_to(us);
            let rook_to = side.rook_to(us);
            let k_code = piece_code(us, Role::King);
            let r_code = piece_code(us, Role::Rook);

            // Clear both destinations first, then restore both origins (Chess960-safe).
            self.toggle_piece_bb(us_idx, 5, king_to);
            self.toggle_piece_bb(us_idx, 3, rook_to);
            self.mailbox[king_to as usize] = EMPTY;
            self.mailbox[rook_to as usize] = EMPTY;

            self.toggle_piece_bb(us_idx, 5, from);
            self.toggle_piece_bb(us_idx, 3, to);
            self.mailbox[from_u] = k_code;
            self.mailbox[to_u] = r_code;
        } else if mv.is_en_passant() {
            let cap_sq = Square::from_coords(to.file(), from.rank());
            let our_pawn = piece_code(us, Role::Pawn);
            let enemy_pawn = piece_code(!us, Role::Pawn);

            self.toggle_piece_bb(us_idx, 0, to);
            self.toggle_piece_bb(us_idx, 0, from);
            self.toggle_piece_bb(them_idx, 0, cap_sq);
            self.mailbox[to_u] = EMPTY;
            self.mailbox[from_u] = our_pawn;
            self.mailbox[cap_sq as usize] = enemy_pawn;
        } else if let Some(promo_role) = mv.promotion_role() {
            let promo_r = role_idx(promo_role);
            let our_pawn = piece_code(us, Role::Pawn);

            self.toggle_piece_bb(us_idx, promo_r, to);
            self.toggle_piece_bb(us_idx, 0, from);
            self.mailbox[from_u] = our_pawn;
            self.mailbox[to_u] = captured_piece;

            if captured_piece != EMPTY {
                let cap_r = code_role_idx(captured_piece);
                self.toggle_piece_bb(them_idx, cap_r, to);
            }
        } else {
            let moved = self.mailbox[to_u];
            debug_assert_ne!(moved, EMPTY);
            let moved_r = code_role_idx(moved);
            let from_to_bb = Bitboard::from_square(from) | Bitboard::from_square(to);

            self.by_color[us_idx] ^= from_to_bb;
            self.by_role[moved_r] ^= from_to_bb;
            self.occupied ^= from_to_bb;
            self.mailbox[from_u] = moved;
            self.mailbox[to_u] = captured_piece;

            if captured_piece != EMPTY {
                let cap_r = code_role_idx(captured_piece);
                self.toggle_piece_bb(them_idx, cap_r, to);
            }
        }
    }

    /// Play a null move in O(1) (~6 instructions, zero validation or copying).
    ///
    /// Caller must ensure `!self.is_check()`.
    #[inline]
    pub fn make_null_move(&mut self) {
        debug_assert!(!self.is_check());
        let prev = self.cur;
        if self.ply < self.states.len() {
            self.states[self.ply] = prev;
        } else {
            self.states.push(prev);
        }
        let z = self.zobrist;

        let mut hash = prev.hash ^ z.turn;
        if prev.ep_in_hash {
            hash ^= z.ep_file[(prev.ep_sq & 7) as usize];
        }

        self.turn = !self.turn;
        self.cur = StateInfo {
            hash,
            pawn_hash: prev.pawn_hash,
            non_pawn_hash: prev.non_pawn_hash,
            castling_rights: prev.castling_rights,
            ep_sq: NO_SQ,
            ep_in_hash: false,
            halfmoves: prev.halfmoves,
            captured_piece: EMPTY,
            checkers: Bitboard::EMPTY,
        };
        self.ply += 1;
    }

    /// Undo the most recent [`Self::make_null_move`] in O(1).
    #[inline]
    pub fn unmake_null_move(&mut self) {
        debug_assert!(self.ply > 0);
        self.ply -= 1;
        self.cur = self.states[self.ply];
        self.turn = !self.turn;
    }

    /// Decode and validate a 16-bit TT [`PackedMove`] against `self` in O(1)
    /// using the piece mailbox (zero allocations).
    #[must_use]
    pub fn decode_packed_move(&self, pm: PackedMove) -> Option<FastMove> {
        if pm.is_none() {
            return None;
        }
        let raw = pm.raw();
        let from = Square::new(u32::from(raw & 0x3F));
        let to = Square::new(u32::from((raw >> 6) & 0x3F));
        if from == to {
            return None;
        }
        let promo_bits = (raw >> 12) & 0x7;

        let us = self.turn;
        let them = !us;
        let moved_code = self.mailbox[from as usize];
        if moved_code == EMPTY || code_color(moved_code) != us {
            return None;
        }
        let role = code_role(moved_code);

        let promotion = match promo_bits {
            0 => None,
            1 => Some(Role::Knight),
            2 => Some(Role::Bishop),
            3 => Some(Role::Rook),
            4 => Some(Role::Queen),
            _ => return None,
        };

        let our_king = self.king_of(us)?;
        let occ = self.occupied;
        let target_code = self.mailbox[to as usize];

        // Castling: king square -> own rook square, no promotion.
        if role == Role::King && promotion.is_none() && target_code == piece_code(us, Role::Rook) {
            let side = if from.file() < to.file() {
                CastlingSide::KingSide
            } else {
                CastlingSide::QueenSide
            };
            if self.castling_rook(us, side) != Some(to) {
                return None;
            }
            if !self.is_castling_legal(us, from, to, side) {
                return None;
            }
            return Some(if side == CastlingSide::KingSide {
                FastMove::castle_ks(from, to)
            } else {
                FastMove::castle_qs(from, to)
            });
        }

        // En passant: pawn moving diagonally onto raw EP target square.
        if role == Role::Pawn
            && promotion.is_none()
            && from.file() != to.file()
            && self.ep_square_raw() == Some(to)
        {
            if !attacks::pawn_attacks(us, from).contains(to) {
                return None;
            }
            let cap_sq = Square::from_coords(to.file(), from.rank());
            let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(to);
            if self.is_attacked_by_excluding(our_king, them, occ_after, cap_sq) {
                return None;
            }
            return Some(FastMove::en_passant(from, to));
        }

        // Normal move (quiet, double push, capture, or promotion).
        let is_capture = if target_code != EMPTY {
            if code_color(target_code) == us || code_role(target_code) == Role::King {
                return None;
            }
            true
        } else {
            false
        };

        let mut is_double_push = false;
        match role {
            Role::Pawn => {
                let promo_rank = match us {
                    Color::White => Rank::Eighth,
                    Color::Black => Rank::First,
                };
                if (to.rank() == promo_rank) != promotion.is_some() {
                    return None;
                }
                if is_capture {
                    if !attacks::pawn_attacks(us, from).contains(to) {
                        return None;
                    }
                } else {
                    let delta = i32::from(u8::from(to)) - i32::from(u8::from(from));
                    match us {
                        Color::White => {
                            if delta == 8 {
                                // Single push.
                            } else if delta == 16 && from.rank() == Rank::Second {
                                let mid = Square::new(u32::from(from) + 8);
                                if self.mailbox[mid as usize] != EMPTY {
                                    return None;
                                }
                                is_double_push = true;
                            } else {
                                return None;
                            }
                        }
                        Color::Black => {
                            if delta == -8 {
                                // Single push.
                            } else if delta == -16 && from.rank() == Rank::Seventh {
                                let mid = Square::new(u32::from(from) - 8);
                                if self.mailbox[mid as usize] != EMPTY {
                                    return None;
                                }
                                is_double_push = true;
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
        let king_sq = if role == Role::King { to } else { our_king };
        if self.is_attacked_by_excluding(king_sq, them, occ_after, to) {
            return None;
        }

        Some(if let Some(promo) = promotion {
            FastMove::promotion(from, to, promo, is_capture)
        } else if is_capture {
            FastMove::capture(from, to)
        } else if is_double_push {
            FastMove::double_push(from, to)
        } else {
            FastMove::quiet(from, to)
        })
    }

    /// O(1) legality check for a packed quiet move (killers / countermove), returning
    /// `Some(FastMove)` iff `pm` represents a legal non-capture, non-promotion move in `self`
    /// (including Standard and Chess960 castling) without generating any move list.
    #[inline]
    #[must_use]
    pub fn decode_legal_quiet(&self, pm: PackedMove) -> Option<FastMove> {
        self.decode_legal_quiet_inner(pm, None)
    }

    /// O(1) legality check for a packed quiet move (killers / countermove) when
    /// `!self.is_check()`, using a caller-cached `pinned` bitboard so non-king
    /// moves skip `is_attacked_by()` entirely.
    #[inline]
    #[must_use]
    pub fn decode_legal_quiet_with_pinned(
        &self,
        pm: PackedMove,
        pinned: Bitboard,
    ) -> Option<FastMove> {
        debug_assert!(!self.is_check());
        let res = self.decode_legal_quiet_inner(pm, Some(pinned));
        debug_assert_eq!(res, self.decode_legal_quiet(pm));
        res
    }

    #[inline(always)]
    fn decode_legal_quiet_inner(
        &self,
        pm: PackedMove,
        pinned_not_in_check: Option<Bitboard>,
    ) -> Option<FastMove> {
        if pm.is_none() {
            return None;
        }
        let raw = pm.raw();
        // Promotions are never quiet moves.
        if ((raw >> 12) & 0x7) != 0 {
            return None;
        }
        let from = Square::new(u32::from(raw & 0x3F));
        let to = Square::new(u32::from((raw >> 6) & 0x3F));
        if from == to {
            return None;
        }

        let us = self.turn;
        let them = !us;
        let moved_code = self.mailbox[from as usize];
        if moved_code == EMPTY || code_color(moved_code) != us {
            return None;
        }
        let role = code_role(moved_code);
        let target_code = self.mailbox[to as usize];

        // Castling: king square -> own rook square.
        if role == Role::King && target_code == piece_code(us, Role::Rook) {
            let side = if from.file() < to.file() {
                CastlingSide::KingSide
            } else {
                CastlingSide::QueenSide
            };
            if self.castling_rook(us, side) != Some(to) {
                return None;
            }
            if !self.is_castling_legal(us, from, to, side) {
                return None;
            }
            return Some(if side == CastlingSide::KingSide {
                FastMove::castle_ks(from, to)
            } else {
                FastMove::castle_qs(from, to)
            });
        }

        // Quiet moves must land on an empty square.
        if target_code != EMPTY {
            return None;
        }

        let our_king = self.king_of(us)?;
        let occ = self.occupied;
        let mut is_double_push = false;

        match role {
            Role::Pawn => {
                let promo_rank = match us {
                    Color::White => Rank::Eighth,
                    Color::Black => Rank::First,
                };
                if to.rank() == promo_rank {
                    return None;
                }
                let delta = i32::from(u8::from(to)) - i32::from(u8::from(from));
                match us {
                    Color::White => {
                        if delta == 8 {
                            // Single push.
                        } else if delta == 16 && from.rank() == Rank::Second {
                            let mid = Square::new(u32::from(from) + 8);
                            if self.mailbox[mid as usize] != EMPTY {
                                return None;
                            }
                            is_double_push = true;
                        } else {
                            return None;
                        }
                    }
                    Color::Black => {
                        if delta == -8 {
                            // Single push.
                        } else if delta == -16 && from.rank() == Rank::Seventh {
                            let mid = Square::new(u32::from(from) - 8);
                            if self.mailbox[mid as usize] != EMPTY {
                                return None;
                            }
                            is_double_push = true;
                        } else {
                            return None;
                        }
                    }
                }
            }
            Role::Knight => {
                if !attacks::knight_attacks(from).contains(to) {
                    return None;
                }
            }
            Role::Bishop => {
                if !attacks::bishop_attacks(from, occ).contains(to) {
                    return None;
                }
            }
            Role::Rook => {
                if !attacks::rook_attacks(from, occ).contains(to) {
                    return None;
                }
            }
            Role::Queen => {
                if !attacks::queen_attacks(from, occ).contains(to) {
                    return None;
                }
            }
            Role::King => {
                if !attacks::king_attacks(from).contains(to) {
                    return None;
                }
                let occ_no_king = occ ^ Bitboard::from_square(from);
                if self.is_attacked_by(to, them, occ_no_king) {
                    return None;
                }
                return Some(FastMove::quiet(from, to));
            }
        }

        // Legality for non-king quiet moves: when `!in_check` and `pinned` is cached,
        // moving `from -> to` can only expose `our_king` if `from` is pinned and `to`
        // leaves the pin ray; otherwise fall back to full `is_attacked_by`.
        if let Some(pinned) = pinned_not_in_check {
            debug_assert_eq!(pinned, self.compute_pinned(our_king, them));
            if pinned.contains(from) && !attacks::aligned(our_king, from, to) {
                return None;
            }
        } else {
            let occ_after = (occ ^ Bitboard::from_square(from)) | Bitboard::from_square(to);
            if self.is_attacked_by(our_king, them, occ_after) {
                return None;
            }
        }

        Some(if is_double_push {
            FastMove::double_push(from, to)
        } else {
            FastMove::quiet(from, to)
        })
    }

    /// Verify path clearance and king safety for castling (Standard and Chess960).
    #[inline]
    fn is_castling_legal(&self, us: Color, king: Square, rook: Square, side: CastlingSide) -> bool {
        let them = !us;
        let king_to = side.king_to(us);
        let rook_to = side.rook_to(us);
        let occ = self.occupied;
        let king_and_rook = Bitboard::from_square(king) | Bitboard::from_square(rook);

        // Path clearance: all squares between king->king_to and rook->rook_to (plus destinations)
        // except king and rook themselves must be empty.
        let path = (attacks::between(king, king_to)
            | attacks::between(rook, rook_to)
            | Bitboard::from_square(king_to)
            | Bitboard::from_square(rook_to))
            & !king_and_rook;
        if (path & occ).any() {
            return false;
        }

        // King cannot castle out of check or through check.
        let occ_no_king = occ ^ Bitboard::from_square(king);
        let king_path = attacks::between(king, king_to).with(king);
        for sq in king_path {
            if self.is_attacked_by(sq, them, occ_no_king) {
                return false;
            }
        }

        // Final king destination must be safe even after the castling rook vacates `rook`
        // (guards Chess960 backrank x-ray behind the castling rook).
        let occ_after =
            (occ_no_king ^ Bitboard::from_square(rook)) | Bitboard::from_square(rook_to);
        !self.is_attacked_by(king_to, them, occ_after)
    }

    /// Compute all single-blocker pieces lying between `king` and an aligned enemy slider.
    #[inline]
    fn compute_pinned(&self, king: Square, enemy: Color) -> Bitboard {
        let them = self.by_color[color_idx(enemy)];
        let enemy_ortho = them & self.rooks_and_queens();
        let enemy_diag = them & self.bishops_and_queens();
        let snipers = (attacks::rook_attacks(king, Bitboard::EMPTY) & enemy_ortho)
            | (attacks::bishop_attacks(king, Bitboard::EMPTY) & enemy_diag);

        let mut pinned = Bitboard::EMPTY;
        for sniper in snipers {
            let between = attacks::between(king, sniper) & self.occupied;
            if !between.more_than_one() {
                pinned |= between;
            }
        }
        pinned
    }

    /// Generate all legal moves into `moves` in the exact canonical order of
    /// `shakmaty::Chess::legal_moves()` (EP -> Pawns -> N -> B -> R -> Q -> K -> Castling,
    /// or EP -> King evasions -> single-check blocks/captures when in check).
    pub fn generate_legal_moves(&self, moves: &mut FastMoveList) {
        moves.clear();
        let checkers = self.checkers();
        if checkers.is_empty() {
            self.generate_legal_not_in_check(moves);
        } else {
            self.generate_legal_in_check(checkers, moves);
        }
    }

    /// Generate all legal moves knowing `!self.is_check()`.
    pub fn generate_legal_not_in_check(&self, moves: &mut FastMoveList) {
        debug_assert!(!self.is_check());
        let us = self.turn;
        let enemy = !us;
        let us_bb = self.us();
        let them = self.them();
        let occ = self.occupied;
        let target = !us_bb;

        let Some(king) = self.king_of(us) else {
            return;
        };

        let pinned = self.compute_pinned(king, enemy);
        let our_pawns = us_bb & self.by_role[0];

        // 1. Legal en passant captures.
        if let Some(ep_to) = self.ep_square_raw() {
            let ep_attackers = our_pawns & attacks::pawn_attacks(enemy, ep_to);
            let enemy_ortho = them & self.rooks_and_queens();
            let enemy_diag = them & self.bishops_and_queens();
            for from in ep_attackers {
                let cap_sq = Square::from_coords(ep_to.file(), from.rank());
                let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                    | Bitboard::from_square(ep_to);
                if (attacks::rook_attacks(king, occ_after) & enemy_ortho).is_empty()
                    && (attacks::bishop_attacks(king, occ_after) & enemy_diag).is_empty()
                {
                    moves.push(FastMove::en_passant(from, ep_to));
                }
            }
        }

        // 2. Pawn moves (west caps, east caps, single pushes, double pushes).
        self.push_pawn_moves(king, pinned, our_pawns, target, moves);

        // 3. Knights (pinned knights cannot move).
        for from in (us_bb & self.by_role[1]) & !pinned {
            push_piece_moves(from, attacks::knight_attacks(from) & target, them, moves);
        }

        // 4. Bishops.
        for from in us_bb & self.by_role[2] {
            let mut dst = attacks::bishop_attacks(from, occ) & target;
            if pinned.contains(from) {
                dst &= attacks::ray(king, from);
            }
            push_piece_moves(from, dst, them, moves);
        }

        // 5. Rooks.
        for from in us_bb & self.by_role[3] {
            let mut dst = attacks::rook_attacks(from, occ) & target;
            if pinned.contains(from) {
                dst &= attacks::ray(king, from);
            }
            push_piece_moves(from, dst, them, moves);
        }

        // 6. Queens.
        for from in us_bb & self.by_role[4] {
            let mut dst = attacks::queen_attacks(from, occ) & target;
            if pinned.contains(from) {
                dst &= attacks::ray(king, from);
            }
            push_piece_moves(from, dst, them, moves);
        }

        // 7. Safe king moves (king removed from occ for slider x-rays; when not in check,
        //    removing our king cannot uncover an attack from behind our king, matching shakmaty).
        let occ_no_king = occ ^ Bitboard::from_square(king);
        for to in attacks::king_attacks(king) & target {
            if !self.is_attacked_by(to, enemy, occ_no_king) {
                let mv = if them.contains(to) {
                    FastMove::capture(king, to)
                } else {
                    FastMove::quiet(king, to)
                };
                moves.push(mv);
            }
        }

        // 8. Castling (KS then QS).
        let rights = self.castling_rights();
        let ks_bit = if us == Color::White {
            CASTLE_WK
        } else {
            CASTLE_BK
        };
        let qs_bit = if us == Color::White {
            CASTLE_WQ
        } else {
            CASTLE_BQ
        };
        if (rights & ks_bit) != 0
            && let Some(rook) = self.castling_rook(us, CastlingSide::KingSide)
            && self.is_castling_legal(us, king, rook, CastlingSide::KingSide)
        {
            moves.push(FastMove::castle_ks(king, rook));
        }
        if (rights & qs_bit) != 0
            && let Some(rook) = self.castling_rook(us, CastlingSide::QueenSide)
            && self.is_castling_legal(us, king, rook, CastlingSide::QueenSide)
        {
            moves.push(FastMove::castle_qs(king, rook));
        }
    }

    /// Generate all legal check evasions when `checkers` is non-empty.
    fn generate_legal_in_check(&self, checkers: Bitboard, moves: &mut FastMoveList) {
        let us = self.turn;
        let enemy = !us;
        let us_bb = self.us();
        let them = self.them();
        let occ = self.occupied;

        let Some(king) = self.king_of(us) else {
            return;
        };

        let our_pawns = us_bb & self.by_role[0];

        // 1. Legal en passant evasions (capturing a checking pawn or blocking a slider check).
        if let Some(ep_to) = self.ep_square_raw() {
            let ep_attackers = our_pawns & attacks::pawn_attacks(enemy, ep_to);
            for from in ep_attackers {
                let cap_sq = Square::from_coords(ep_to.file(), from.rank());
                let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                    | Bitboard::from_square(ep_to);
                if !self.is_attacked_by_excluding(king, enemy, occ_after, cap_sq) {
                    moves.push(FastMove::en_passant(from, ep_to));
                }
            }
        }

        // 2. Safe king evasions (excluding squares along checking slider rays via occ_no_king).
        let occ_no_king = occ ^ Bitboard::from_square(king);
        for to in attacks::king_attacks(king) & !us_bb {
            if !self.is_attacked_by(to, enemy, occ_no_king) {
                let mv = if them.contains(to) {
                    FastMove::capture(king, to)
                } else {
                    FastMove::quiet(king, to)
                };
                moves.push(mv);
            }
        }

        // 3. In single check, unpinned non-king pieces may capture the checker or interpose.
        let Some(checker) = checkers.single_square() else {
            return;
        };

        let pinned = self.compute_pinned(king, enemy);
        let target = attacks::between(king, checker).with(checker);
        let unpinned_us = us_bb & !pinned;

        // Pinned pieces can never capture or block a check from a different ray.
        self.push_pawn_moves(king, Bitboard::EMPTY, our_pawns & !pinned, target, moves);

        for from in unpinned_us & self.by_role[1] {
            push_piece_moves(from, attacks::knight_attacks(from) & target, them, moves);
        }
        for from in unpinned_us & self.by_role[2] {
            push_piece_moves(
                from,
                attacks::bishop_attacks(from, occ) & target,
                them,
                moves,
            );
        }
        for from in unpinned_us & self.by_role[3] {
            push_piece_moves(from, attacks::rook_attacks(from, occ) & target, them, moves);
        }
        for from in unpinned_us & self.by_role[4] {
            push_piece_moves(
                from,
                attacks::queen_attacks(from, occ) & target,
                them,
                moves,
            );
        }
    }

    /// Generate all legal capture moves (normal captures, capture-promotions, and legal EP).
    pub fn generate_captures(&self, moves: &mut FastMoveList) {
        moves.clear();
        let checkers = self.checkers();
        if checkers.is_empty() {
            self.generate_captures_not_in_check(moves);
        } else {
            self.generate_captures_in_check(checkers, moves);
        }
    }

    /// Fast legal capture generator when `!self.is_check()` (for quiescence search).
    pub fn generate_captures_not_in_check(&self, moves: &mut FastMoveList) {
        debug_assert!(!self.is_check());
        moves.clear();

        let us = self.turn;
        let enemy = !us;
        let us_bb = self.us();
        let them = self.them();
        let occ = self.occupied;

        let Some(king) = self.king_of(us) else {
            return;
        };

        let pinned = self.compute_pinned(king, enemy);
        let our_pawns = us_bb & self.by_role[0];

        // 1. En passant captures.
        if let Some(ep_to) = self.ep_square_raw() {
            let ep_attackers = our_pawns & attacks::pawn_attacks(enemy, ep_to);
            let enemy_ortho = them & self.rooks_and_queens();
            let enemy_diag = them & self.bishops_and_queens();
            for from in ep_attackers {
                let cap_sq = Square::from_coords(ep_to.file(), from.rank());
                let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                    | Bitboard::from_square(ep_to);
                if (attacks::rook_attacks(king, occ_after) & enemy_ortho).is_empty()
                    && (attacks::bishop_attacks(king, occ_after) & enemy_diag).is_empty()
                {
                    moves.push(FastMove::en_passant(from, ep_to));
                }
            }
        }

        // 2. Normal pawn captures and capture-promotions (west then east).
        let (west_caps, west_back, east_caps, east_back) = match us {
            Color::White => (
                Bitboard((our_pawns & NOT_FILE_A).0 << 7) & them,
                -7i32,
                Bitboard((our_pawns & NOT_FILE_H).0 << 9) & them,
                -9i32,
            ),
            Color::Black => (
                Bitboard((our_pawns & NOT_FILE_A).0 >> 9) & them,
                9i32,
                Bitboard((our_pawns & NOT_FILE_H).0 >> 7) & them,
                7i32,
            ),
        };
        push_pawn_captures(king, pinned, west_caps, west_back, moves);
        push_pawn_captures(king, pinned, east_caps, east_back, moves);

        // 3. Knights.
        for from in (us_bb & self.by_role[1]) & !pinned {
            for to in attacks::knight_attacks(from) & them {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 4. Bishops.
        for from in us_bb & self.by_role[2] {
            let mut targets = attacks::bishop_attacks(from, occ) & them;
            if targets.is_empty() {
                continue;
            }
            if pinned.contains(from) {
                targets &= attacks::ray(king, from);
            }
            for to in targets {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 5. Rooks.
        for from in us_bb & self.by_role[3] {
            let mut targets = attacks::rook_attacks(from, occ) & them;
            if targets.is_empty() {
                continue;
            }
            if pinned.contains(from) {
                targets &= attacks::ray(king, from);
            }
            for to in targets {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 6. Queens.
        for from in us_bb & self.by_role[4] {
            let mut targets = attacks::queen_attacks(from, occ) & them;
            if targets.is_empty() {
                continue;
            }
            if pinned.contains(from) {
                targets &= attacks::ray(king, from);
            }
            for to in targets {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 7. King captures.
        self.push_king_captures(king, enemy, them, occ, moves);
    }

    /// Generate all legal captures (normal, EP, capture-promotions) PLUS quiet queen
    /// promotions when `!self.is_check()`. Disjoint from and complementary to
    /// [`Self::generate_legal_quiets_and_underpromos`].
    ///
    /// Returns the computed `pinned` bitboard so callers (e.g. staged `MovePicker`)
    /// can pass it into [`Self::generate_legal_quiets_and_underpromos_with_pinned`]
    /// without recomputing pins.
    pub fn generate_legal_captures_and_qpromos(&self, moves: &mut FastMoveList) -> Bitboard {
        debug_assert!(!self.is_check());
        moves.clear();

        let us = self.turn;
        let enemy = !us;
        let us_bb = self.us();
        let them = self.them();
        let occ = self.occupied;

        let Some(king) = self.king_of(us) else {
            return Bitboard::EMPTY;
        };

        let pinned = self.compute_pinned(king, enemy);
        let our_pawns = us_bb & self.by_role[0];

        // 1. En passant captures.
        if let Some(ep_to) = self.ep_square_raw() {
            let ep_attackers = our_pawns & attacks::pawn_attacks(enemy, ep_to);
            let enemy_ortho = them & self.rooks_and_queens();
            let enemy_diag = them & self.bishops_and_queens();
            for from in ep_attackers {
                let cap_sq = Square::from_coords(ep_to.file(), from.rank());
                let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                    | Bitboard::from_square(ep_to);
                if (attacks::rook_attacks(king, occ_after) & enemy_ortho).is_empty()
                    && (attacks::bishop_attacks(king, occ_after) & enemy_diag).is_empty()
                {
                    moves.push(FastMove::en_passant(from, ep_to));
                }
            }
        }

        // 2. Normal pawn captures and capture-promotions (west then east).
        let (west_caps, west_back, east_caps, east_back) = match us {
            Color::White => (
                Bitboard((our_pawns & NOT_FILE_A).0 << 7) & them,
                -7i32,
                Bitboard((our_pawns & NOT_FILE_H).0 << 9) & them,
                -9i32,
            ),
            Color::Black => (
                Bitboard((our_pawns & NOT_FILE_A).0 >> 9) & them,
                9i32,
                Bitboard((our_pawns & NOT_FILE_H).0 >> 7) & them,
                7i32,
            ),
        };
        push_pawn_captures(king, pinned, west_caps, west_back, moves);
        push_pawn_captures(king, pinned, east_caps, east_back, moves);

        // 3. Quiet queen promotions.
        let empty = !occ;
        let (q_promos, push_back) = match us {
            Color::White => (
                Bitboard((our_pawns & Bitboard::from_rank(Rank::Seventh)).0 << 8) & empty,
                -8i32,
            ),
            Color::Black => (
                Bitboard((our_pawns & Bitboard::from_rank(Rank::Second)).0 >> 8) & empty,
                8i32,
            ),
        };
        for to in q_promos {
            let from = Square::new((to as u32).wrapping_add_signed(push_back));
            if pinned.contains(from) && !attacks::aligned(king, from, to) {
                continue;
            }
            moves.push(FastMove::promotion(from, to, Role::Queen, false));
        }

        // 4. Knight captures.
        for from in (us_bb & self.by_role[1]) & !pinned {
            for to in attacks::knight_attacks(from) & them {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 5. Bishop captures.
        for from in us_bb & self.by_role[2] {
            let mut targets = attacks::bishop_attacks(from, occ) & them;
            if targets.is_empty() {
                continue;
            }
            if pinned.contains(from) {
                targets &= attacks::ray(king, from);
            }
            for to in targets {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 6. Rook captures.
        for from in us_bb & self.by_role[3] {
            let mut targets = attacks::rook_attacks(from, occ) & them;
            if targets.is_empty() {
                continue;
            }
            if pinned.contains(from) {
                targets &= attacks::ray(king, from);
            }
            for to in targets {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 7. Queen captures.
        for from in us_bb & self.by_role[4] {
            let mut targets = attacks::queen_attacks(from, occ) & them;
            if targets.is_empty() {
                continue;
            }
            if pinned.contains(from) {
                targets &= attacks::ray(king, from);
            }
            for to in targets {
                moves.push(FastMove::capture(from, to));
            }
        }

        // 8. King captures.
        self.push_king_captures(king, enemy, them, occ, moves);
        pinned
    }

    /// Generate all legal quiet moves (pawn pushes, double pushes, piece quiets, castling)
    /// PLUS quiet underpromotions (`R, B, N`) when `!self.is_check()`. Disjoint from and
    /// complementary to [`Self::generate_legal_captures_and_qpromos`].
    pub fn generate_legal_quiets_and_underpromos(&self, moves: &mut FastMoveList) {
        debug_assert!(!self.is_check());
        let Some(king) = self.king_of(self.turn) else {
            moves.clear();
            return;
        };
        let pinned = self.compute_pinned(king, !self.turn);
        self.generate_legal_quiets_and_underpromos_with_pinned(pinned, moves);
    }

    /// Same as [`Self::generate_legal_quiets_and_underpromos`] using a caller-cached
    /// `pinned` bitboard from [`Self::generate_legal_captures_and_qpromos`].
    pub fn generate_legal_quiets_and_underpromos_with_pinned(
        &self,
        pinned: Bitboard,
        moves: &mut FastMoveList,
    ) {
        debug_assert!(!self.is_check());
        moves.clear();

        let us = self.turn;
        let enemy = !us;
        let us_bb = self.us();
        let occ = self.occupied;
        let empty = !occ;

        let Some(king) = self.king_of(us) else {
            return;
        };

        debug_assert_eq!(pinned, self.compute_pinned(king, enemy));
        let our_pawns = us_bb & self.by_role[0];

        // 1. Quiet pawn pushes, quiet underpromotions (R/B/N), and double pushes.
        if our_pawns.any() {
            let (single, single_back, double, double_back) = match us {
                Color::White => {
                    let s = Bitboard(our_pawns.0 << 8) & empty;
                    let d = Bitboard((s & Bitboard::from_rank(Rank::Third)).0 << 8) & empty;
                    (s, -8i32, d, -16i32)
                }
                Color::Black => {
                    let s = Bitboard(our_pawns.0 >> 8) & empty;
                    let d = Bitboard((s & Bitboard::from_rank(Rank::Sixth)).0 >> 8) & empty;
                    (s, 8i32, d, 16i32)
                }
            };

            for to in single & !Bitboard::BACKRANKS {
                let from = Square::new((to as u32).wrapping_add_signed(single_back));
                if pinned.contains(from) && !attacks::aligned(king, from, to) {
                    continue;
                }
                moves.push(FastMove::quiet(from, to));
            }
            let underpromos = single & Bitboard::BACKRANKS;
            if underpromos.any() {
                for to in underpromos {
                    let from = Square::new((to as u32).wrapping_add_signed(single_back));
                    if pinned.contains(from) && !attacks::aligned(king, from, to) {
                        continue;
                    }
                    moves.push(FastMove::promotion(from, to, Role::Rook, false));
                    moves.push(FastMove::promotion(from, to, Role::Bishop, false));
                    moves.push(FastMove::promotion(from, to, Role::Knight, false));
                }
            }
            for to in double {
                let from = Square::new((to as u32).wrapping_add_signed(double_back));
                if pinned.contains(from) && !attacks::aligned(king, from, to) {
                    continue;
                }
                moves.push(FastMove::double_push(from, to));
            }
        }

        // 2. Knight quiets.
        for from in (us_bb & self.by_role[1]) & !pinned {
            for to in attacks::knight_attacks(from) & empty {
                moves.push(FastMove::quiet(from, to));
            }
        }

        // 3. Bishop quiets.
        for from in us_bb & self.by_role[2] {
            let mut dst = attacks::bishop_attacks(from, occ) & empty;
            if pinned.contains(from) {
                dst &= attacks::ray(king, from);
            }
            for to in dst {
                moves.push(FastMove::quiet(from, to));
            }
        }

        // 4. Rook quiets.
        for from in us_bb & self.by_role[3] {
            let mut dst = attacks::rook_attacks(from, occ) & empty;
            if pinned.contains(from) {
                dst &= attacks::ray(king, from);
            }
            for to in dst {
                moves.push(FastMove::quiet(from, to));
            }
        }

        // 5. Queen quiets.
        for from in us_bb & self.by_role[4] {
            let mut dst = attacks::queen_attacks(from, occ) & empty;
            if pinned.contains(from) {
                dst &= attacks::ray(king, from);
            }
            for to in dst {
                moves.push(FastMove::quiet(from, to));
            }
        }

        // 6. King quiets.
        let occ_no_king = occ ^ Bitboard::from_square(king);
        for to in attacks::king_attacks(king) & empty {
            if !self.is_attacked_by(to, enemy, occ_no_king) {
                moves.push(FastMove::quiet(king, to));
            }
        }

        // 7. Castling (KS then QS).
        let rights = self.castling_rights();
        let ks_bit = if us == Color::White {
            CASTLE_WK
        } else {
            CASTLE_BK
        };
        let qs_bit = if us == Color::White {
            CASTLE_WQ
        } else {
            CASTLE_BQ
        };
        if (rights & ks_bit) != 0
            && let Some(rook) = self.castling_rook(us, CastlingSide::KingSide)
            && self.is_castling_legal(us, king, rook, CastlingSide::KingSide)
        {
            moves.push(FastMove::castle_ks(king, rook));
        }
        if (rights & qs_bit) != 0
            && let Some(rook) = self.castling_rook(us, CastlingSide::QueenSide)
            && self.is_castling_legal(us, king, rook, CastlingSide::QueenSide)
        {
            moves.push(FastMove::castle_qs(king, rook));
        }
    }

    fn generate_captures_in_check(&self, checkers: Bitboard, moves: &mut FastMoveList) {
        let us = self.turn;
        let enemy = !us;
        let us_bb = self.us();
        let them = self.them();
        let occ = self.occupied;

        let Some(king) = self.king_of(us) else {
            return;
        };
        let our_pawns = us_bb & self.by_role[0];

        // 1. En passant evasions.
        if let Some(ep_to) = self.ep_square_raw() {
            let ep_attackers = our_pawns & attacks::pawn_attacks(enemy, ep_to);
            for from in ep_attackers {
                let cap_sq = Square::from_coords(ep_to.file(), from.rank());
                let occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                    | Bitboard::from_square(ep_to);
                if !self.is_attacked_by_excluding(king, enemy, occ_after, cap_sq) {
                    moves.push(FastMove::en_passant(from, ep_to));
                }
            }
        }

        // 2. King capture evasions.
        self.push_king_captures(king, enemy, them, occ, moves);

        // 3. Single check: unpinned non-king captures of the checker.
        let Some(checker) = checkers.single_square() else {
            return;
        };
        let pinned = self.compute_pinned(king, enemy);
        let target = Bitboard::from_square(checker);
        let (west_caps, west_back, east_caps, east_back) = match us {
            Color::White => (
                Bitboard((our_pawns & NOT_FILE_A).0 << 7) & target,
                -7i32,
                Bitboard((our_pawns & NOT_FILE_H).0 << 9) & target,
                -9i32,
            ),
            Color::Black => (
                Bitboard((our_pawns & NOT_FILE_A).0 >> 9) & target,
                9i32,
                Bitboard((our_pawns & NOT_FILE_H).0 >> 7) & target,
                7i32,
            ),
        };
        push_pawn_captures(king, pinned, west_caps, west_back, moves);
        push_pawn_captures(king, pinned, east_caps, east_back, moves);

        let unpinned_us = us_bb & !pinned;
        for from in attacks::knight_attacks(checker) & unpinned_us & self.by_role[1] {
            moves.push(FastMove::capture(from, checker));
        }
        for from in attacks::bishop_attacks(checker, occ) & unpinned_us & self.by_role[2] {
            moves.push(FastMove::capture(from, checker));
        }
        for from in attacks::rook_attacks(checker, occ) & unpinned_us & self.by_role[3] {
            moves.push(FastMove::capture(from, checker));
        }
        for from in attacks::queen_attacks(checker, occ) & unpinned_us & self.by_role[4] {
            moves.push(FastMove::capture(from, checker));
        }
    }

    #[inline]
    fn push_king_captures(
        &self,
        king: Square,
        enemy: Color,
        them: Bitboard,
        occ: Bitboard,
        moves: &mut FastMoveList,
    ) {
        let king_caps = attacks::king_attacks(king) & them;
        if king_caps.is_empty() {
            return;
        }
        let occ_without_king = occ ^ Bitboard::from_square(king);
        for to in king_caps {
            if !self.is_attacked_by(to, enemy, occ_without_king) {
                moves.push(FastMove::capture(king, to));
            }
        }
    }

    #[inline]
    fn push_pawn_moves(
        &self,
        king: Square,
        pinned: Bitboard,
        our_pawns: Bitboard,
        target: Bitboard,
        moves: &mut FastMoveList,
    ) {
        if our_pawns.is_empty() {
            return;
        }
        let us = self.turn;
        let them = self.them();
        let empty = !self.occupied;

        // 1. Pawn captures (west then east).
        let (west_caps, west_back, east_caps, east_back) = match us {
            Color::White => (
                Bitboard((our_pawns & NOT_FILE_A).0 << 7) & them & target,
                -7i32,
                Bitboard((our_pawns & NOT_FILE_H).0 << 9) & them & target,
                -9i32,
            ),
            Color::Black => (
                Bitboard((our_pawns & NOT_FILE_A).0 >> 9) & them & target,
                9i32,
                Bitboard((our_pawns & NOT_FILE_H).0 >> 7) & them & target,
                7i32,
            ),
        };
        push_pawn_captures(king, pinned, west_caps, west_back, moves);
        push_pawn_captures(king, pinned, east_caps, east_back, moves);

        // 2. Single pushes (and quiet promotions).
        let (single_all, single_back, double_all, double_back) = match us {
            Color::White => {
                let s = Bitboard(our_pawns.0 << 8) & empty;
                let d = Bitboard((s & Bitboard::from_rank(Rank::Third)).0 << 8) & empty;
                (s, -8i32, d, -16i32)
            }
            Color::Black => {
                let s = Bitboard(our_pawns.0 >> 8) & empty;
                let d = Bitboard((s & Bitboard::from_rank(Rank::Sixth)).0 >> 8) & empty;
                (s, 8i32, d, 16i32)
            }
        };

        let single = single_all & target;
        if single.any() {
            for to in single & !Bitboard::BACKRANKS {
                let from = Square::new((to as u32).wrapping_add_signed(single_back));
                if pinned.contains(from) && !attacks::aligned(king, from, to) {
                    continue;
                }
                moves.push(FastMove::quiet(from, to));
            }
            let promos = single & Bitboard::BACKRANKS;
            if promos.any() {
                for to in promos {
                    let from = Square::new((to as u32).wrapping_add_signed(single_back));
                    if pinned.contains(from) && !attacks::aligned(king, from, to) {
                        continue;
                    }
                    push_promotions(from, to, false, moves);
                }
            }
        }

        // 3. Double pushes.
        let double = double_all & target;
        if double.any() {
            for to in double {
                let from = Square::new((to as u32).wrapping_add_signed(double_back));
                if pinned.contains(from) && !attacks::aligned(king, from, to) {
                    continue;
                }
                moves.push(FastMove::double_push(from, to));
            }
        }
    }

    /// Returns `true` if the side to move has at least one legal move (used for
    /// 50-move-in-check and low-piece stalemate checks without building a full move list).
    #[must_use]
    pub fn has_legal_moves(&self) -> bool {
        let us = self.turn;
        let enemy = !us;
        if let Some(king) = self.king_of(us) {
            let occ_no_king = self.occupied ^ Bitboard::from_square(king);
            for to in attacks::king_attacks(king) & !self.us() {
                if !self.is_attacked_by(to, enemy, occ_no_king) {
                    return true;
                }
            }
        }
        let mut list = FastMoveList::new();
        self.generate_legal_moves(&mut list);
        !list.is_empty()
    }
}

#[inline]
fn push_promotions(from: Square, to: Square, is_capture: bool, moves: &mut FastMoveList) {
    // Match shakmaty promotion order: Queen, Rook, Bishop, Knight.
    moves.push(FastMove::promotion(from, to, Role::Queen, is_capture));
    moves.push(FastMove::promotion(from, to, Role::Rook, is_capture));
    moves.push(FastMove::promotion(from, to, Role::Bishop, is_capture));
    moves.push(FastMove::promotion(from, to, Role::Knight, is_capture));
}

#[inline]
fn push_pawn_captures(
    king: Square,
    pinned: Bitboard,
    caps: Bitboard,
    back_offset: i32,
    moves: &mut FastMoveList,
) {
    if caps.is_empty() {
        return;
    }
    for to in caps & !Bitboard::BACKRANKS {
        let from = Square::new((to as u32).wrapping_add_signed(back_offset));
        if pinned.contains(from) && !attacks::aligned(king, from, to) {
            continue;
        }
        moves.push(FastMove::capture(from, to));
    }
    let promos = caps & Bitboard::BACKRANKS;
    if promos.any() {
        for to in promos {
            let from = Square::new((to as u32).wrapping_add_signed(back_offset));
            if pinned.contains(from) && !attacks::aligned(king, from, to) {
                continue;
            }
            push_promotions(from, to, true, moves);
        }
    }
}

#[inline]
fn push_piece_moves(from: Square, targets: Bitboard, them: Bitboard, moves: &mut FastMoveList) {
    let them_bits = them.0;
    for to in targets {
        let flag = (((them_bits >> (to as u32)) & 1) as u16) << 2;
        moves.push(FastMove::new(from, to, flag));
    }
}

/// Fast perft using [`FastPos`] make/unmake and direct legal move generation.
#[must_use]
pub fn fast_perft(pos: &mut FastPos, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut moves = FastMoveList::new();
    pos.generate_legal_moves(&mut moves);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0u64;
    for i in 0..moves.len() {
        let mv = moves[i];
        pos.make_move(mv);
        nodes += fast_perft(pos, depth - 1);
        pos.unmake_move(mv);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use shakmaty::fen::Fen;
    use shakmaty::{CastlingMode, Chess, Position};

    use super::*;
    use crate::engine::eval::nnue::AccumulatorStack;
    use crate::engine::eval::{EvalKind, Evaluator, apply_rule50_dampening};
    use crate::engine::search::corrhist::{non_pawn_hashes, pawn_hash};

    fn parse_fen(fen: &str, mode: CastlingMode) -> Chess {
        fen.parse::<Fen>().unwrap().into_position(mode).unwrap()
    }

    #[test]
    fn fast_eval_nnue_stack_and_corr_hashes_match_chess_bit_for_bit() {
        let nnue_ev = Evaluator::with_backend(EvalKind::Nnue);
        let mat_ev = Evaluator::with_backend(EvalKind::Material);

        let seeds = [
            // Startpos + Kiwipete (castling, promotions, pins, captures)
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                CastlingMode::Standard,
            ),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                CastlingMode::Standard,
            ),
            // En passant + high halfmoves (exercises rule50 + EP)
            (
                "r1bq1rk1/ppp1b1pp/2n1p3/3pPp2/3P4/2N2N2/PPP1BPPP/R1BQ1RK1 w - f6 35 18",
                CastlingMode::Standard,
            ),
            // Quiet & capture promotions + king bucket/mirror crossings
            (
                "1n2k3/2P5/8/8/8/8/6p1/4K2N w - - 0 1",
                CastlingMode::Standard,
            ),
            // Castling crossing king buckets & horizontal mirror (e1->g1, e1->c1, e1->d1)
            (
                "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
                CastlingMode::Standard,
            ),
            // Low-piece endgame scaling (wrong-color bishop, OCB, KNNvK)
            (
                "8/5pk1/3p2p1/2pP1b1p/2P4P/4B1P1/5PK1/8 w - - 24 40",
                CastlingMode::Standard,
            ),
            // Chess960 overlapping castling
            (
                "rk2r2q/pppppppp/8/8/8/8/PPPPPPPP/RK2R2Q w AEae - 0 1",
                CastlingMode::Chess960,
            ),
            ("4k3/8/8/8/8/8/8/R4KR1 w AG - 0 1", CastlingMode::Chess960),
        ];

        for (fen, mode) in seeds {
            let chess = parse_fen(fen, mode);
            let mut fp = FastPos::from_chess(&chess);
            let mut stack = AccumulatorStack::new_fast(&fp);

            assert_eq!(fp.pawn_hash(), pawn_hash(chess.board()));
            assert_eq!(
                fp.non_pawn_hashes(),
                [
                    non_pawn_hashes(chess.board()).0,
                    non_pawn_hashes(chess.board()).1
                ]
            );
            assert_eq!(nnue_ev.evaluate_raw_fast(&fp), nnue_ev.evaluate_raw(&chess));
            assert_eq!(mat_ev.evaluate_raw_fast(&fp), mat_ev.evaluate_raw(&chess));
            assert_eq!(stack.evaluate_raw_fast(&fp), nnue_ev.evaluate_raw(&chess));
            assert_eq!(
                apply_rule50_dampening(stack.evaluate_raw_fast(&fp), fp.halfmoves()),
                nnue_ev.evaluate(&chess)
            );

            // Check null move parity (including halfmoves preservation and NNUE null indirection).
            if !fp.is_check()
                && let Ok(null_chess) = chess.clone().swap_turn()
            {
                stack.push_null();
                fp.make_null_move();
                assert_eq!(fp.halfmoves(), null_chess.halfmoves());
                assert_eq!(
                    stack.evaluate_raw_fast(&fp),
                    nnue_ev.evaluate_raw(&null_chess)
                );
                assert_eq!(
                    mat_ev.evaluate_raw_fast(&fp),
                    mat_ev.evaluate_raw(&null_chess)
                );
                fp.unmake_null_move();
                stack.pop();
            }

            // Check every legal move (promotions, captures, EP, castling, king bucket flips).
            let mut legals = FastMoveList::new();
            fp.generate_legal_moves(&mut legals);
            for &mv in legals.iter() {
                let sm = mv.to_shakmaty(&fp);
                let mut child_chess = chess.clone();
                child_chess.play_unchecked(&sm);

                stack.push_move_fast(&fp, mv);
                fp.make_move(mv);

                assert_eq!(
                    fp.pawn_hash(),
                    pawn_hash(child_chess.board()),
                    "pawn_hash mismatch after {sm:?} on {fen}"
                );
                let (exp_w, exp_b) = non_pawn_hashes(child_chess.board());
                assert_eq!(
                    fp.non_pawn_hashes(),
                    [exp_w, exp_b],
                    "non_pawn_hashes mismatch after {sm:?} on {fen}"
                );
                assert_eq!(
                    stack.evaluate_raw_fast(&fp),
                    nnue_ev.evaluate_raw(&child_chess),
                    "AccumulatorStack::evaluate_raw_fast mismatch after {sm:?} on {fen}"
                );
                assert_eq!(
                    nnue_ev.evaluate_raw_fast(&fp),
                    nnue_ev.evaluate_raw(&child_chess),
                    "Evaluator::evaluate_raw_fast(NNUE) mismatch after {sm:?} on {fen}"
                );
                assert_eq!(
                    mat_ev.evaluate_raw_fast(&fp),
                    mat_ev.evaluate_raw(&child_chess),
                    "Evaluator::evaluate_raw_fast(Material) mismatch after {sm:?} on {fen}"
                );

                // Also test nested null move after dirty/refreshed move transition.
                if !fp.is_check()
                    && let Ok(child_null) = child_chess.clone().swap_turn()
                {
                    stack.push_null();
                    fp.make_null_move();
                    assert_eq!(fp.halfmoves(), child_null.halfmoves());
                    assert_eq!(
                        stack.evaluate_raw_fast(&fp),
                        nnue_ev.evaluate_raw(&child_null),
                        "nested null NNUE mismatch after {sm:?} on {fen}"
                    );
                    fp.unmake_null_move();
                    stack.pop();
                }

                fp.unmake_move(mv);
                stack.pop();
            }

            assert_eq!(stack.evaluate_raw_fast(&fp), nnue_ev.evaluate_raw(&chess));
        }
    }
}
