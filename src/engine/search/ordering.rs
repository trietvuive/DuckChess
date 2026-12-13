//! Move ordering: TT move, SEE-partitioned captures with capture history, promotions,
//! compact killer moves, countermoves, gravity quiet history, and 1-ply/2-ply/4-ply
//! continuation history.

#[cfg(test)]
use shakmaty::{Chess, Move, MoveList, Position};
use shakmaty::{Color, Role, Square};

use crate::engine::board::{FastMove, FastMoveList, FastPos};
use crate::engine::eval::piece_value;
use crate::engine::tt::PackedMove;

#[cfg(test)]
use super::see::see_ge;
use super::see::see_ge_fast;
use super::types::MAX_PLY;

pub(super) const MAX_MOVES: usize = 256;

const TT_MOVE_SCORE: i32 = 1_000_000;
pub(super) const CAPTURE_PROMO_BASE: i32 = 500_000;
pub(super) const QUIET_PROMO_BASE: i32 = 400_000;
pub(super) const GOOD_CAPTURE_BASE: i32 = 200_000;
pub(super) const KILLER_PRIMARY_SCORE: i32 = 90_000;
pub(super) const KILLER_SECONDARY_SCORE: i32 = 80_000;
pub(super) const COUNTERMOVE_SCORE: i32 = 70_000;
pub(super) const QUIET_UNDERPROMO_BASE: i32 = 66_000;
pub(super) const BAD_CAPTURE_BASE: i32 = -100_000;
const MAX_HISTORY: i32 = 16_384;
const MAX_HISTORY_BONUS: i32 = 2_500;
const CONT_SLOTS: usize = 24 * 64;

/// Previous move context stored per ply for countermoves and continuation history.
pub(super) type PrevMove = (Color, Role, Square);

/// Per-`(prev_piece, prev_to)` continuation history slice indexed by `[cur_role][cur_to]`.
type PieceToHistory = [[i16; 64]; 6];

/// Depth-scaled history bonus/malus magnitude calibrated to `MAX_HISTORY = 16_384`.
#[inline]
pub(super) fn history_bonus(depth: i32) -> i32 {
    (300 * depth - 250).clamp(0, MAX_HISTORY_BONUS)
}

/// Apply Stockfish-style gravity update so entries stay strictly within `[-MAX_HISTORY, MAX_HISTORY]`.
#[inline]
fn apply_gravity(entry: &mut i16, delta: i32) {
    let clamped = delta.clamp(-MAX_HISTORY, MAX_HISTORY);
    let cur = i32::from(*entry);
    let updated = cur + clamped - (cur * clamped.abs()) / MAX_HISTORY;
    *entry = updated.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
}

#[inline]
const fn color_idx(color: Color) -> usize {
    match color {
        Color::White => 0,
        Color::Black => 1,
    }
}

#[inline]
const fn role_idx(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

/// Compact 2-slot-per-ply killer table using 2-byte [`PackedMove`]s.
pub(super) struct KillerMoves {
    moves: [[PackedMove; 2]; MAX_PLY],
}

impl KillerMoves {
    pub(super) const fn new() -> Self {
        Self {
            moves: [[PackedMove::NONE; 2]; MAX_PLY],
        }
    }

    pub(super) fn clear(&mut self) {
        self.moves.fill([PackedMove::NONE; 2]);
    }

    #[inline]
    pub(super) fn clear_ply(&mut self, ply: usize) {
        if ply < MAX_PLY {
            self.moves[ply] = [PackedMove::NONE; 2];
        }
    }

    #[inline]
    pub(super) fn add(&mut self, mv: PackedMove, ply: usize) {
        if ply < MAX_PLY && !mv.is_none() && self.moves[ply][0] != mv {
            self.moves[ply][1] = self.moves[ply][0];
            self.moves[ply][0] = mv;
        }
    }

    #[inline]
    pub(super) fn pair(&self, ply: usize) -> [PackedMove; 2] {
        if ply < MAX_PLY {
            self.moves[ply]
        } else {
            [PackedMove::NONE; 2]
        }
    }

    #[inline]
    pub(super) fn is_killer(&self, mv: PackedMove, ply: usize) -> bool {
        ply < MAX_PLY && !mv.is_none() && (self.moves[ply][0] == mv || self.moves[ply][1] == mv)
    }

    #[inline]
    pub(super) fn score(&self, mv: PackedMove, ply: usize) -> Option<i32> {
        if ply >= MAX_PLY || mv.is_none() {
            return None;
        }
        if self.moves[ply][0] == mv {
            Some(KILLER_PRIMARY_SCORE)
        } else if self.moves[ply][1] == mv {
            Some(KILLER_SECONDARY_SCORE)
        } else {
            None
        }
    }
}

/// Countermove heuristic indexed by `(prev_color, prev_piece_role, prev_to_square)`.
pub(super) struct CounterMoveTable {
    table: [[[PackedMove; 64]; 6]; 2],
}

impl CounterMoveTable {
    pub(super) const fn new() -> Self {
        Self {
            table: [[[PackedMove::NONE; 64]; 6]; 2],
        }
    }

    pub(super) fn clear(&mut self) {
        for color in &mut self.table {
            for role in color {
                role.fill(PackedMove::NONE);
            }
        }
    }

    #[inline]
    pub(super) fn set(
        &mut self,
        prev_color: Color,
        prev_role: Role,
        prev_to: Square,
        mv: PackedMove,
    ) {
        self.table[color_idx(prev_color)][role_idx(prev_role)][prev_to as usize] = mv;
    }

    #[inline]
    pub(super) fn get(&self, prev_color: Color, prev_role: Role, prev_to: Square) -> PackedMove {
        self.table[color_idx(prev_color)][role_idx(prev_role)][prev_to as usize]
    }
}

/// Quiet butterfly history table with gravity scaling (`[-MAX_HISTORY, MAX_HISTORY]`).
pub(super) struct HistoryTable {
    table: [[[i16; 64]; 64]; 2],
}

impl HistoryTable {
    pub(super) const fn new() -> Self {
        Self {
            table: [[[0; 64]; 64]; 2],
        }
    }

    pub(super) fn clear(&mut self) {
        for color in &mut self.table {
            for from in color {
                from.fill(0);
            }
        }
    }

    /// Decay all history scores by half toward zero between consecutive searches.
    pub(super) fn age(&mut self) {
        for color in &mut self.table {
            for from in color {
                for entry in from {
                    *entry /= 2;
                }
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn update(&mut self, color: Color, mv: &Move, delta: i32) {
        let Some(from) = mv.from() else {
            return;
        };
        let entry = &mut self.table[color_idx(color)][from as usize][mv.to() as usize];
        apply_gravity(entry, delta);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get(&self, color: Color, mv: &Move) -> i32 {
        let Some(from) = mv.from() else {
            return 0;
        };
        i32::from(self.table[color_idx(color)][from as usize][mv.to() as usize])
    }

    #[inline]
    pub(super) fn update_fast(&mut self, color: Color, mv: FastMove, delta: i32) {
        let entry = &mut self.table[color_idx(color)][mv.from() as usize][mv.to() as usize];
        apply_gravity(entry, delta);
    }

    #[inline]
    pub(super) fn get_fast(&self, color: Color, mv: FastMove) -> i32 {
        i32::from(self.table[color_idx(color)][mv.from() as usize][mv.to() as usize])
    }
}

/// Heap-allocated 1-ply, 2-ply & 4-ply continuation history table (`~1.125 MiB`).
///
/// Indexed by `(cur_color, prev_color, prev_role, prev_to, cur_role, cur_to)` so
/// 1-ply (`prev_color == !cur_color`) and even-ply (`prev_color == cur_color`, shared
/// by 2-ply and 4-ply at zero extra memory) occupy completely disjoint quadrants for
/// both White and Black, while each `(cur_color, prev)` lookup yields a compact
/// 768-byte `[[i16; 64]; 6]` slice.
pub(super) struct ContHistory {
    table: Box<[PieceToHistory]>,
}

impl ContHistory {
    pub(super) fn new() -> Self {
        Self {
            table: vec![[[0i16; 64]; 6]; CONT_SLOTS].into_boxed_slice(),
        }
    }

    pub(super) fn clear(&mut self) {
        for slot in &mut self.table {
            for role in slot {
                role.fill(0);
            }
        }
    }

    /// Decay all continuation history scores by half toward zero between consecutive searches.
    pub(super) fn age(&mut self) {
        for slot in &mut self.table {
            for role in slot {
                for entry in role {
                    *entry /= 2;
                }
            }
        }
    }

    #[inline]
    const fn slot(cur_color: Color, prev_color: Color, prev_role: Role, prev_to: Square) -> usize {
        let prev_piece = color_idx(prev_color) * 6 + role_idx(prev_role);
        (color_idx(cur_color) * 12 + prev_piece) * 64 + prev_to as usize
    }

    #[inline]
    pub(super) fn subtable(
        &self,
        cur_color: Color,
        prev: Option<PrevMove>,
    ) -> Option<&PieceToHistory> {
        let (prev_color, prev_role, prev_to) = prev?;
        Some(&self.table[Self::slot(cur_color, prev_color, prev_role, prev_to)])
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get(&self, cur_color: Color, prev: Option<PrevMove>, mv: &Move) -> i32 {
        let Some(sub) = self.subtable(cur_color, prev) else {
            return 0;
        };
        i32::from(sub[role_idx(mv.role())][mv.to() as usize])
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn update(
        &mut self,
        cur_color: Color,
        prev: Option<PrevMove>,
        mv: &Move,
        delta: i32,
    ) {
        let Some((prev_color, prev_role, prev_to)) = prev else {
            return;
        };
        let slot = Self::slot(cur_color, prev_color, prev_role, prev_to);
        let entry = &mut self.table[slot][role_idx(mv.role())][mv.to() as usize];
        apply_gravity(entry, delta);
    }

    #[inline]
    pub(super) fn get_fast(
        &self,
        cur_color: Color,
        prev: Option<PrevMove>,
        role: Role,
        to: Square,
    ) -> i32 {
        let Some(sub) = self.subtable(cur_color, prev) else {
            return 0;
        };
        i32::from(sub[role_idx(role)][to as usize])
    }

    #[inline]
    pub(super) fn update_fast(
        &mut self,
        cur_color: Color,
        prev: Option<PrevMove>,
        role: Role,
        to: Square,
        delta: i32,
    ) {
        let Some((prev_color, prev_role, prev_to)) = prev else {
            return;
        };
        let slot = Self::slot(cur_color, prev_color, prev_role, prev_to);
        let entry = &mut self.table[slot][role_idx(role)][to as usize];
        apply_gravity(entry, delta);
    }
}

/// Capture history indexed by `(color, attacker_role, to_square, captured_role)`.
pub(super) struct CaptureHistory {
    table: [[[[i16; 6]; 64]; 6]; 2],
}

impl CaptureHistory {
    pub(super) const fn new() -> Self {
        Self {
            table: [[[[0; 6]; 64]; 6]; 2],
        }
    }

    pub(super) fn clear(&mut self) {
        for color in &mut self.table {
            for role in color {
                for sq in role {
                    sq.fill(0);
                }
            }
        }
    }

    /// Decay all capture history scores by half toward zero between consecutive searches.
    pub(super) fn age(&mut self) {
        for color in &mut self.table {
            for role in color {
                for sq in role {
                    for entry in sq {
                        *entry /= 2;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn update(&mut self, color: Color, mv: &Move, delta: i32) {
        let Some(victim) = captured_role(mv) else {
            return;
        };
        let entry = &mut self.table[color_idx(color)][role_idx(mv.role())][mv.to() as usize]
            [role_idx(victim)];
        apply_gravity(entry, delta);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get(&self, color: Color, mv: &Move) -> i32 {
        let Some(victim) = captured_role(mv) else {
            return 0;
        };
        i32::from(
            self.table[color_idx(color)][role_idx(mv.role())][mv.to() as usize][role_idx(victim)],
        )
    }

    #[inline]
    pub(super) fn update_fast(
        &mut self,
        color: Color,
        attacker: Role,
        to: Square,
        victim: Role,
        delta: i32,
    ) {
        let entry =
            &mut self.table[color_idx(color)][role_idx(attacker)][to as usize][role_idx(victim)];
        apply_gravity(entry, delta);
    }

    #[inline]
    pub(super) fn get_fast(&self, color: Color, attacker: Role, to: Square, victim: Role) -> i32 {
        i32::from(self.table[color_idx(color)][role_idx(attacker)][to as usize][role_idx(victim)])
    }
}

/// Role captured by `mv` (including en passant pawns).
#[cfg(test)]
#[inline]
pub(super) const fn captured_role(mv: &Move) -> Option<Role> {
    match mv {
        Move::Normal { capture, .. } => *capture,
        Move::EnPassant { .. } => Some(Role::Pawn),
        Move::Castle { .. } | Move::Put { .. } => None,
    }
}

/// Role promoted to by `mv`, if any.
#[cfg(test)]
#[inline]
pub(super) const fn promotion_role(mv: &Move) -> Option<Role> {
    match mv {
        Move::Normal { promotion, .. } => *promotion,
        Move::EnPassant { .. } | Move::Castle { .. } | Move::Put { .. } => None,
    }
}

#[cfg(test)]
#[inline]
pub(super) fn mvv_lva(mv: &Move) -> i32 {
    let victim = match captured_role(mv) {
        Some(role) => piece_value(role),
        None => 0,
    };
    let attacker = piece_value(mv.role());
    victim * 10 - attacker
}

/// Score all moves in `legals` into `scores` without heap allocations.
///
/// Captures are split via [`see_ge`] into good captures (above killers) and bad
/// captures (below quiet moves).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn score_moves(
    pos: &Chess,
    legals: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: PackedMove,
    ply: usize,
    killers: &KillerMoves,
    countermove: PackedMove,
    history: &HistoryTable,
    cont_history: &ContHistory,
    prev1: Option<PrevMove>,
    prev2: Option<PrevMove>,
    prev4: Option<PrevMove>,
    capture_history: &CaptureHistory,
) {
    let color = pos.turn();
    let sub1 = cont_history.subtable(color, prev1);
    let sub2 = cont_history.subtable(color, prev2);
    let sub4 = cont_history.subtable(color, prev4);
    let count = legals.len().min(MAX_MOVES);
    for i in 0..count {
        let mv = &legals[i];
        let packed = PackedMove::from_move(mv);
        scores[i] = if !tt_move.is_none() && packed == tt_move {
            TT_MOVE_SCORE
        } else if let Some(promo) = promotion_role(mv) {
            if mv.is_capture() {
                if see_ge(pos, mv, 0) {
                    CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva(mv)
                } else {
                    BAD_CAPTURE_BASE + piece_value(promo) + mvv_lva(mv)
                }
            } else if promo == Role::Queen {
                QUIET_PROMO_BASE + piece_value(promo)
            } else {
                QUIET_UNDERPROMO_BASE + piece_value(promo)
            }
        } else if mv.is_capture() {
            let cap_hist = capture_history.get(color, mv);
            if see_ge(pos, mv, 0) {
                GOOD_CAPTURE_BASE + mvv_lva(mv) * 16 + cap_hist
            } else {
                BAD_CAPTURE_BASE + mvv_lva(mv) + cap_hist / 4
            }
        } else if let Some(killer_score) = killers.score(packed, ply) {
            killer_score
        } else if !countermove.is_none() && packed == countermove {
            COUNTERMOVE_SCORE
        } else {
            let r = role_idx(mv.role());
            let to = mv.to() as usize;
            let c1 = sub1.map_or(0, |t| i32::from(t[r][to]));
            let c2 = sub2.map_or(0, |t| i32::from(t[r][to]));
            let c4 = sub4.map_or(0, |t| i32::from(t[r][to]));
            history.get(color, mv) + c1 + c2 + c4
        };
    }
}

/// Score a tactical move for quiescence search.
#[cfg(test)]
#[allow(dead_code)]
#[inline]
pub(super) fn score_tactical_move(
    mv: &Move,
    color: Color,
    tt_move: PackedMove,
    capture_history: &CaptureHistory,
) -> i32 {
    if tt_move.matches(mv) {
        TT_MOVE_SCORE
    } else if let Some(promo) = promotion_role(mv) {
        if mv.is_capture() {
            CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva(mv)
        } else if promo == Role::Queen {
            QUIET_PROMO_BASE + piece_value(promo)
        } else {
            QUIET_UNDERPROMO_BASE + piece_value(promo)
        }
    } else if mv.is_capture() {
        GOOD_CAPTURE_BASE + mvv_lva(mv) * 16 + capture_history.get(color, mv)
    } else {
        0
    }
}

/// Incremental selection sort: swap the highest-scoring move in `start..count` into `start`.
#[cfg(test)]
#[allow(dead_code)]
#[inline]
pub(super) fn pick_next_move(legals: &mut MoveList, scores: &mut [i32; MAX_MOVES], start: usize) {
    let count = legals.len().min(MAX_MOVES);
    let mut best_idx = start;
    let mut best_score = scores[start];
    for (i, &score) in scores.iter().enumerate().take(count).skip(start + 1) {
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    if best_idx != start {
        legals.swap(start, best_idx);
        scores.swap(start, best_idx);
    }
}

#[inline]
pub(super) fn mvv_lva_fast(pos: &FastPos, mv: FastMove) -> i32 {
    let victim = pos.captured_role(mv).map_or(0, piece_value);
    let attacker = piece_value(pos.moved_role(mv));
    victim * 10 - attacker
}

/// Score all moves in `legals` directly on [`FastPos`] without heap allocations.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_moves_fast(
    pos: &FastPos,
    legals: &FastMoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: PackedMove,
    ply: usize,
    killers: &KillerMoves,
    countermove: PackedMove,
    history: &HistoryTable,
    cont_history: &ContHistory,
    prev1: Option<PrevMove>,
    prev2: Option<PrevMove>,
    prev4: Option<PrevMove>,
    capture_history: &CaptureHistory,
) {
    let color = pos.turn();
    let sub1 = cont_history.subtable(color, prev1);
    let sub2 = cont_history.subtable(color, prev2);
    let sub4 = cont_history.subtable(color, prev4);
    let count = legals.len().min(MAX_MOVES);
    for i in 0..count {
        let mv = legals[i];
        let packed = mv.to_packed();
        scores[i] = if !tt_move.is_none() && packed == tt_move {
            TT_MOVE_SCORE
        } else if let Some(promo) = mv.promotion_role() {
            if mv.is_capture() {
                if see_ge_fast(pos, mv, 0) {
                    CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva_fast(pos, mv)
                } else {
                    BAD_CAPTURE_BASE + piece_value(promo) + mvv_lva_fast(pos, mv)
                }
            } else if promo == Role::Queen {
                QUIET_PROMO_BASE + piece_value(promo)
            } else {
                QUIET_UNDERPROMO_BASE + piece_value(promo)
            }
        } else if mv.is_capture() {
            let cap_hist = pos.captured_role(mv).map_or(0, |victim| {
                capture_history.get_fast(color, pos.moved_role(mv), mv.to(), victim)
            });
            if see_ge_fast(pos, mv, 0) {
                GOOD_CAPTURE_BASE + mvv_lva_fast(pos, mv) * 16 + cap_hist
            } else {
                BAD_CAPTURE_BASE + mvv_lva_fast(pos, mv) + cap_hist / 4
            }
        } else if let Some(killer_score) = killers.score(packed, ply) {
            killer_score
        } else if !countermove.is_none() && packed == countermove {
            COUNTERMOVE_SCORE
        } else {
            let r = role_idx(pos.moved_role(mv));
            let to = mv.to() as usize;
            let c1 = sub1.map_or(0, |t| i32::from(t[r][to]));
            let c2 = sub2.map_or(0, |t| i32::from(t[r][to]));
            let c4 = sub4.map_or(0, |t| i32::from(t[r][to]));
            history.get_fast(color, mv) + c1 + c2 + c4
        };
    }
}

/// Score a tactical move for quiescence search directly on [`FastPos`].
#[inline]
pub(super) fn score_tactical_move_fast(
    pos: &FastPos,
    mv: FastMove,
    color: Color,
    tt_move: PackedMove,
    capture_history: &CaptureHistory,
) -> i32 {
    if !tt_move.is_none() && mv.to_packed() == tt_move {
        TT_MOVE_SCORE
    } else if let Some(promo) = mv.promotion_role() {
        if mv.is_capture() {
            CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva_fast(pos, mv)
        } else if promo == Role::Queen {
            QUIET_PROMO_BASE + piece_value(promo)
        } else {
            QUIET_UNDERPROMO_BASE + piece_value(promo)
        }
    } else if mv.is_capture() {
        let cap_hist = pos.captured_role(mv).map_or(0, |victim| {
            capture_history.get_fast(color, pos.moved_role(mv), mv.to(), victim)
        });
        GOOD_CAPTURE_BASE + mvv_lva_fast(pos, mv) * 16 + cap_hist
    } else {
        0
    }
}

/// Incremental selection sort on [`FastMoveList`].
#[inline]
pub(super) fn pick_next_move_fast(
    legals: &mut FastMoveList,
    scores: &mut [i32; MAX_MOVES],
    start: usize,
) {
    let count = legals.len().min(MAX_MOVES);
    let mut best_idx = start;
    let mut best_score = scores[start];
    for (i, &score) in scores.iter().enumerate().take(count).skip(start + 1) {
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    if best_idx != start {
        legals.swap(start, best_idx);
        scores.swap(start, best_idx);
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::{CastlingMode, fen::Fen, uci::UciMove};

    use super::*;

    fn uci(pos: &Chess, s: &str) -> Move {
        s.parse::<UciMove>().unwrap().to_move(pos).unwrap()
    }

    #[test]
    fn history_bonus_scaling_and_clamp() {
        assert_eq!(history_bonus(0), 0);
        assert_eq!(history_bonus(-3), 0);
        assert_eq!(history_bonus(1), 50);
        assert_eq!(history_bonus(2), 350);
        assert_eq!(history_bonus(5), 1_250);
        assert_eq!(history_bonus(9), 2_450);
        assert_eq!(history_bonus(10), MAX_HISTORY_BONUS);
        assert_eq!(history_bonus(30), MAX_HISTORY_BONUS);
    }

    #[test]
    fn history_and_capture_history_gravity_bounds() {
        let pos = Chess::default();
        let e2e4 = uci(&pos, "e2e4");
        let mut hist = HistoryTable::new();

        for _ in 0..200 {
            hist.update(Color::White, &e2e4, history_bonus(12));
        }
        let peak = hist.get(Color::White, &e2e4);
        assert!(
            peak > MAX_HISTORY - 100,
            "expected saturation near MAX_HISTORY, got {peak}"
        );
        assert!(peak <= MAX_HISTORY);

        for _ in 0..200 {
            hist.update(Color::White, &e2e4, -history_bonus(12));
        }
        let trough = hist.get(Color::White, &e2e4);
        assert!(
            trough < -MAX_HISTORY + 100,
            "expected saturation near -MAX_HISTORY, got {trough}"
        );
        assert!(trough >= -MAX_HISTORY);

        // Capture history gravity bounds.
        let cap_pos: Chess = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let exd5 = uci(&cap_pos, "e4d5");
        let mut cap_hist = CaptureHistory::new();
        for _ in 0..200 {
            cap_hist.update(Color::White, &exd5, history_bonus(12));
        }
        assert!(cap_hist.get(Color::White, &exd5) <= MAX_HISTORY);
        assert!(cap_hist.get(Color::White, &exd5) > MAX_HISTORY - 100);

        for _ in 0..200 {
            cap_hist.update(Color::White, &exd5, -history_bonus(12));
        }
        assert!(cap_hist.get(Color::White, &exd5) >= -MAX_HISTORY);
        assert!(cap_hist.get(Color::White, &exd5) < -MAX_HISTORY + 100);
    }

    #[test]
    fn cont_history_disjoint_quadrants_gravity_and_null_reset() {
        let pos = Chess::default();
        let nf3 = uci(&pos, "g1f3");
        let mut cont = ContHistory::new();

        // None (root or null move) always reads 0 and ignores updates.
        assert_eq!(cont.get(Color::White, None, &nf3), 0);
        cont.update(Color::White, None, &nf3, 2_000);
        assert_eq!(cont.get(Color::White, None, &nf3), 0);

        // Same `(prev_role, prev_to)` across all 4 quadrants must be completely disjoint:
        // (White 1-ply after Black, White 2-ply after White, Black 1-ply after White, Black 2-ply after Black).
        let prev_white = Some((Color::White, Role::Pawn, Square::E4));
        let prev_black = Some((Color::Black, Role::Pawn, Square::E4));

        cont.update(Color::White, prev_black, &nf3, 1_100); // White 1-ply
        cont.update(Color::White, prev_white, &nf3, -700); // White 2-ply
        cont.update(Color::Black, prev_white, &nf3, 1_900); // Black 1-ply
        cont.update(Color::Black, prev_black, &nf3, -1_500); // Black 2-ply

        assert_eq!(cont.get(Color::White, prev_black, &nf3), 1_100);
        assert_eq!(cont.get(Color::White, prev_white, &nf3), -700);
        assert_eq!(cont.get(Color::Black, prev_white, &nf3), 1_900);
        assert_eq!(cont.get(Color::Black, prev_black, &nf3), -1_500);

        // Gravity saturation stays strictly within [-MAX_HISTORY, MAX_HISTORY].
        for _ in 0..200 {
            cont.update(Color::White, prev_black, &nf3, MAX_HISTORY_BONUS);
        }
        assert!(cont.get(Color::White, prev_black, &nf3) <= MAX_HISTORY);
        assert!(cont.get(Color::White, prev_black, &nf3) > MAX_HISTORY - 100);
    }

    #[test]
    fn score_moves_combines_history_and_cont_history_within_tier_bounds() {
        let pos = Chess::default();
        let legals = pos.legal_moves();
        let e2e4 = uci(&pos, "e2e4");
        let d2d4 = uci(&pos, "d2d4");

        let mut hist = HistoryTable::new();
        let mut cont = ContHistory::new();
        let cap_hist = CaptureHistory::new();
        let killers = KillerMoves::new();

        let prev1 = Some((Color::Black, Role::Pawn, Square::E5));
        let prev2 = Some((Color::White, Role::Knight, Square::F3));
        let prev4 = Some((Color::White, Role::Bishop, Square::C4));

        // Saturate e2e4 positively and d2d4 negatively across all four tables.
        for _ in 0..200 {
            hist.update(Color::White, &e2e4, MAX_HISTORY_BONUS);
            cont.update(Color::White, prev1, &e2e4, MAX_HISTORY_BONUS);
            cont.update(Color::White, prev2, &e2e4, MAX_HISTORY_BONUS);
            cont.update(Color::White, prev4, &e2e4, MAX_HISTORY_BONUS);

            hist.update(Color::White, &d2d4, -MAX_HISTORY_BONUS);
            cont.update(Color::White, prev1, &d2d4, -MAX_HISTORY_BONUS);
            cont.update(Color::White, prev2, &d2d4, -MAX_HISTORY_BONUS);
            cont.update(Color::White, prev4, &d2d4, -MAX_HISTORY_BONUS);
        }

        let mut scores = [0i32; MAX_MOVES];
        score_moves(
            &pos,
            &legals,
            &mut scores,
            PackedMove::NONE,
            4,
            &killers,
            PackedMove::NONE,
            &hist,
            &cont,
            prev1,
            prev2,
            prev4,
            &cap_hist,
        );

        let e4_idx = legals.iter().position(|m| m == &e2e4).unwrap();
        let d4_idx = legals.iter().position(|m| m == &d2d4).unwrap();

        assert!(scores[e4_idx] > 60_000 && scores[e4_idx] < QUIET_UNDERPROMO_BASE);
        assert!(scores[d4_idx] < -60_000 && scores[d4_idx] > BAD_CAPTURE_BASE + 15_000);
        // Underpromo tier must stay strictly below countermove tier.
        assert!(QUIET_UNDERPROMO_BASE + piece_value(Role::Rook) < COUNTERMOVE_SCORE);
    }

    #[test]
    fn history_tables_age_symmetrically_and_clear_completely() {
        let pos = Chess::default();
        let e2e4 = uci(&pos, "e2e4");
        let d2d4 = uci(&pos, "d2d4");

        let mut hist = HistoryTable::new();
        hist.update(Color::White, &e2e4, 1_000);
        hist.update(Color::White, &d2d4, -1_000);
        assert_eq!(hist.get(Color::White, &e2e4), 1_000);
        assert_eq!(hist.get(Color::White, &d2d4), -1_000);

        hist.age();
        assert_eq!(hist.get(Color::White, &e2e4), 500);
        assert_eq!(hist.get(Color::White, &d2d4), -500);

        // Repeated aging converges symmetrically to zero without negative-bias drift.
        for _ in 0..16 {
            hist.age();
        }
        assert_eq!(hist.get(Color::White, &e2e4), 0);
        assert_eq!(hist.get(Color::White, &d2d4), 0);

        hist.update(Color::White, &e2e4, 2_000);
        hist.clear();
        assert_eq!(hist.get(Color::White, &e2e4), 0);

        // Continuation history aging and clear.
        let mut cont = ContHistory::new();
        let prev = Some((Color::Black, Role::Pawn, Square::E5));
        cont.update(Color::White, prev, &e2e4, 1_200);
        cont.update(Color::White, prev, &d2d4, -800);
        cont.age();
        assert_eq!(cont.get(Color::White, prev, &e2e4), 600);
        assert_eq!(cont.get(Color::White, prev, &d2d4), -400);
        cont.clear();
        assert_eq!(cont.get(Color::White, prev, &e2e4), 0);
        assert_eq!(cont.get(Color::White, prev, &d2d4), 0);

        // Capture history aging and clear.
        let cap_pos: Chess = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let exd5 = uci(&cap_pos, "e4d5");
        let mut cap_hist = CaptureHistory::new();
        cap_hist.update(Color::White, &exd5, 1_000);
        cap_hist.age();
        assert_eq!(cap_hist.get(Color::White, &exd5), 500);
        cap_hist.clear();
        assert_eq!(cap_hist.get(Color::White, &exd5), 0);

        // Killers and countermoves clear cleanly.
        let packed = PackedMove::from_move(&e2e4);
        let mut killers = KillerMoves::new();
        killers.add(packed, 2);
        assert!(killers.is_killer(packed, 2));
        killers.clear();
        assert!(!killers.is_killer(packed, 2));

        let mut cm = CounterMoveTable::new();
        cm.set(Color::Black, Role::Pawn, Square::E5, packed);
        assert_eq!(cm.get(Color::Black, Role::Pawn, Square::E5), packed);
        cm.clear();
        assert_eq!(
            cm.get(Color::Black, Role::Pawn, Square::E5),
            PackedMove::NONE
        );
    }
}
