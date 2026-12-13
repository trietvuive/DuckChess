//! Zero-allocation staged move picker for Stage-2 alpha-beta search.
//!
//! Normal (`!in_check`) nodes proceed through:
//! 1. `GenCaptures` -> `GoodCaptures`: generate captures + quiet queen promotions,
//!    score with MVV-LVA + capture history, lazily run `see_ge_fast(0)` at pick time,
//!    yield good captures/queen-promos immediately and defer `SEE < 0` captures.
//! 2. `Killer1` -> `Killer2` -> `CounterMove`: validate via O(1) `decode_legal_quiet`
//!    without generating quiet moves.
//! 3. `GenQuiets` -> `Quiets`: only reached if no capture/killer/countermove caused a
//!    beta cutoff; generates quiets + underpromotions (reusing the cached `pinned`
//!    bitboard), skips duplicates, scores with quiet history + 1-ply/2-ply/4-ply
//!    continuation history.
//! 4. `BadCaptures`: yield deferred `SEE < 0` captures in descending capture-score order.
//!
//! In-check nodes generate legal evasions directly and yield them best-first.
//!
//! All large move/score arrays live in per-ply [`PlyMoveBuf`] slots owned by
//! `SearchWorker` so entering Stage 2 (or quiescence) zeroes zero bytes on the stack.

use shakmaty::{Bitboard, Role};

use crate::engine::board::{FastMove, FastMoveList, FastPos, role_idx};
use crate::engine::eval::piece_value;
use crate::engine::tt::PackedMove;

use super::ordering::{
    BAD_CAPTURE_BASE, CAPTURE_PROMO_BASE, COUNTERMOVE_SCORE, CaptureHistory, ContHistory,
    GOOD_CAPTURE_BASE, HistoryTable, KILLER_PRIMARY_SCORE, KILLER_SECONDARY_SCORE, MAX_MOVES,
    PrevMove, QUIET_PROMO_BASE, QUIET_UNDERPROMO_BASE, mvv_lva_fast,
};
use super::see::see_ge_fast;

/// Maximum deferred losing captures or tracked tried captures in a single position.
pub(super) const MAX_BAD_CAPTURES: usize = 128;

/// Reusable per-ply scratch buffers owned by `SearchWorker`.
///
/// Keeping these out of stack frames avoids zero-initializing ~2.5 KiB on every
/// Stage-2 negamax and quiescence node while staying hot in L1/L2 cache across plies.
pub(super) struct PlyMoveBuf {
    pub moves: FastMoveList,
    pub scores: [i32; MAX_MOVES],
    pub bad_captures: [FastMove; MAX_BAD_CAPTURES],
    pub tried_quiets: [FastMove; MAX_MOVES],
    pub tried_captures: [FastMove; MAX_BAD_CAPTURES],
}

impl PlyMoveBuf {
    pub(super) const fn new() -> Self {
        Self {
            moves: FastMoveList::new(),
            scores: [0; MAX_MOVES],
            bad_captures: [FastMove::NONE; MAX_BAD_CAPTURES],
            tried_quiets: [FastMove::NONE; MAX_MOVES],
            tried_captures: [FastMove::NONE; MAX_BAD_CAPTURES],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    GenCaptures,
    GoodCaptures,
    Killer1,
    Killer2,
    CounterMove,
    GenQuiets,
    Quiets,
    BadCaptures,
    GenEvasions,
    Evasions,
    Done,
}

/// Move yielded by [`MovePicker::next`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct PickedMove {
    pub mv: FastMove,
    /// `true` iff `mv` already failed `see_ge_fast(pos, mv, 0)` (deferred bad capture).
    pub is_bad_capture: bool,
}

/// Compact stack-resident staged move selector backed by a per-ply [`PlyMoveBuf`].
pub(super) struct MovePicker {
    stage: Stage,
    tt_move: FastMove,
    excluded: PackedMove,
    killers: [PackedMove; 2],
    countermove: PackedMove,
    tried_special: [FastMove; 3],
    pinned: Bitboard,
    idx: u16,
    bad_len: u16,
}

#[inline(always)]
fn pick_best(buf: &mut PlyMoveBuf, start: usize, count: usize) -> FastMove {
    let scores = &mut buf.scores[..count];
    let mut best_idx = start;
    let mut best_score = scores[start];
    for (offset, &s) in scores[start + 1..].iter().enumerate() {
        if s > best_score {
            best_score = s;
            best_idx = start + 1 + offset;
        }
    }
    if best_idx != start {
        buf.moves.swap(start, best_idx);
        scores.swap(start, best_idx);
    }
    buf.moves[start]
}

impl MovePicker {
    /// Construct a staged picker for Stage 2 (after Stage 1 has already tried `tt_move`).
    #[inline]
    #[must_use]
    pub(super) const fn new(
        tt_move: Option<FastMove>,
        excluded: PackedMove,
        killers: [PackedMove; 2],
        countermove: PackedMove,
        in_check: bool,
    ) -> Self {
        let tt_mv = match tt_move {
            Some(m) => m,
            None => FastMove::NONE,
        };
        Self {
            stage: if in_check {
                Stage::GenEvasions
            } else {
                Stage::GenCaptures
            },
            tt_move: tt_mv,
            excluded,
            killers,
            countermove,
            tried_special: [FastMove::NONE; 3],
            pinned: Bitboard::EMPTY,
            idx: 0,
            bad_len: 0,
        }
    }

    #[inline(always)]
    fn is_skipped(&self, mv: FastMove) -> bool {
        mv == self.tt_move || (!self.excluded.is_none() && mv.to_packed() == self.excluded)
    }

    fn gen_captures(
        &mut self,
        pos: &FastPos,
        buf: &mut PlyMoveBuf,
        capture_history: &CaptureHistory,
    ) {
        self.pinned = pos.generate_legal_captures_and_qpromos(&mut buf.moves);
        let color = pos.turn();
        let raw_len = buf.moves.len().min(MAX_MOVES);
        let tt = self.tt_move;
        let excluded = self.excluded;
        let has_excluded = !excluded.is_none();
        let mv_slice = buf.moves.as_mut_slice();
        let mut write = 0usize;
        for read in 0..raw_len {
            let mv = mv_slice[read];
            if mv == tt || (has_excluded && mv.to_packed() == excluded) {
                continue;
            }
            mv_slice[write] = mv;
            buf.scores[write] = if let Some(promo) = mv.promotion_role() {
                if mv.is_capture() {
                    CAPTURE_PROMO_BASE + piece_value(promo) + mvv_lva_fast(pos, mv)
                } else {
                    QUIET_PROMO_BASE + piece_value(promo)
                }
            } else {
                let moved = pos.moved_role(mv);
                let victim = pos.captured_role(mv);
                let mvv_lva = victim.map_or(0, piece_value) * 10 - piece_value(moved);
                let cap_hist =
                    victim.map_or(0, |v| capture_history.get_fast(color, moved, mv.to(), v));
                GOOD_CAPTURE_BASE + mvv_lva * 16 + cap_hist
            };
            write += 1;
        }
        buf.moves.truncate(write);
        self.idx = 0;
        self.stage = Stage::GoodCaptures;
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_quiets(
        &mut self,
        pos: &FastPos,
        buf: &mut PlyMoveBuf,
        history: &HistoryTable,
        cont_history: &ContHistory,
        prev1: Option<PrevMove>,
        prev2: Option<PrevMove>,
        prev4: Option<PrevMove>,
    ) {
        pos.generate_legal_quiets_and_underpromos_with_pinned(self.pinned, &mut buf.moves);
        let color = pos.turn();
        let sub1 = cont_history.subtable(color, prev1);
        let sub2 = cont_history.subtable(color, prev2);
        let sub4 = cont_history.subtable(color, prev4);
        let raw_len = buf.moves.len().min(MAX_MOVES);
        let tt = self.tt_move;
        let excluded = self.excluded;
        let has_excluded = !excluded.is_none();
        let [t0, t1, t2] = self.tried_special;
        let mv_slice = buf.moves.as_mut_slice();
        let mut write = 0usize;
        for read in 0..raw_len {
            let mv = mv_slice[read];
            if mv == tt
                || mv == t0
                || mv == t1
                || mv == t2
                || (has_excluded && mv.to_packed() == excluded)
            {
                continue;
            }
            mv_slice[write] = mv;
            buf.scores[write] = if let Some(promo) = mv.promotion_role() {
                QUIET_UNDERPROMO_BASE + piece_value(promo)
            } else {
                let r = role_idx(pos.moved_role(mv));
                let to = mv.to() as usize;
                let c1 = sub1.map_or(0, |t| i32::from(t[r][to]));
                let c2 = sub2.map_or(0, |t| i32::from(t[r][to]));
                let c4 = sub4.map_or(0, |t| i32::from(t[r][to]));
                history.get_fast(color, mv) + c1 + c2 + c4
            };
            write += 1;
        }
        buf.moves.truncate(write);
        self.idx = 0;
        self.stage = Stage::Quiets;
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_evasions(
        &mut self,
        pos: &FastPos,
        buf: &mut PlyMoveBuf,
        history: &HistoryTable,
        cont_history: &ContHistory,
        prev1: Option<PrevMove>,
        prev2: Option<PrevMove>,
        prev4: Option<PrevMove>,
        capture_history: &CaptureHistory,
    ) {
        pos.generate_legal_moves(&mut buf.moves);
        let color = pos.turn();
        let sub1 = cont_history.subtable(color, prev1);
        let sub2 = cont_history.subtable(color, prev2);
        let sub4 = cont_history.subtable(color, prev4);
        let raw_len = buf.moves.len().min(MAX_MOVES);
        let mv_slice = buf.moves.as_mut_slice();
        let mut write = 0usize;
        for read in 0..raw_len {
            let mv = mv_slice[read];
            if self.is_skipped(mv) {
                continue;
            }
            let packed = mv.to_packed();
            mv_slice[write] = mv;
            buf.scores[write] = if let Some(promo) = mv.promotion_role() {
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
                let moved = pos.moved_role(mv);
                let victim = pos.captured_role(mv);
                let mvv_lva = victim.map_or(0, piece_value) * 10 - piece_value(moved);
                let cap_hist =
                    victim.map_or(0, |v| capture_history.get_fast(color, moved, mv.to(), v));
                if see_ge_fast(pos, mv, 0) {
                    GOOD_CAPTURE_BASE + mvv_lva * 16 + cap_hist
                } else {
                    BAD_CAPTURE_BASE + mvv_lva + cap_hist / 4
                }
            } else if !self.killers[0].is_none() && packed == self.killers[0] {
                KILLER_PRIMARY_SCORE
            } else if !self.killers[1].is_none() && packed == self.killers[1] {
                KILLER_SECONDARY_SCORE
            } else if !self.countermove.is_none() && packed == self.countermove {
                COUNTERMOVE_SCORE
            } else {
                let r = role_idx(pos.moved_role(mv));
                let to = mv.to() as usize;
                let c1 = sub1.map_or(0, |t| i32::from(t[r][to]));
                let c2 = sub2.map_or(0, |t| i32::from(t[r][to]));
                let c4 = sub4.map_or(0, |t| i32::from(t[r][to]));
                history.get_fast(color, mv) + c1 + c2 + c4
            };
            write += 1;
        }
        buf.moves.truncate(write);
        self.idx = 0;
        self.stage = Stage::Evasions;
    }

    /// Yield the next legal move in staged priority order, or `None` when exhausted.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn next(
        &mut self,
        pos: &FastPos,
        buf: &mut PlyMoveBuf,
        history: &HistoryTable,
        cont_history: &ContHistory,
        prev1: Option<PrevMove>,
        prev2: Option<PrevMove>,
        prev4: Option<PrevMove>,
        capture_history: &CaptureHistory,
    ) -> Option<PickedMove> {
        loop {
            match self.stage {
                Stage::GenCaptures => {
                    self.gen_captures(pos, buf, capture_history);
                }
                Stage::GoodCaptures => {
                    let count = buf.moves.len().min(MAX_MOVES);
                    while usize::from(self.idx) < count {
                        let mv = pick_best(buf, usize::from(self.idx), count);
                        self.idx += 1;
                        // Quiet queen promotions always belong in the good tactical stage.
                        if !mv.is_capture() || see_ge_fast(pos, mv, 0) {
                            return Some(PickedMove {
                                mv,
                                is_bad_capture: false,
                            });
                        }
                        let bl = usize::from(self.bad_len);
                        if bl < MAX_BAD_CAPTURES {
                            buf.bad_captures[bl] = mv;
                            self.bad_len += 1;
                        }
                    }
                    self.stage = Stage::Killer1;
                }
                Stage::Killer1 => {
                    self.stage = Stage::Killer2;
                    let k1 = self.killers[0];
                    if !k1.is_none()
                        && k1 != self.excluded
                        && let Some(mv) = pos.decode_legal_quiet_with_pinned(k1, self.pinned)
                        && mv != self.tt_move
                    {
                        self.tried_special[0] = mv;
                        return Some(PickedMove {
                            mv,
                            is_bad_capture: false,
                        });
                    }
                }
                Stage::Killer2 => {
                    self.stage = Stage::CounterMove;
                    let k2 = self.killers[1];
                    if !k2.is_none()
                        && k2 != self.killers[0]
                        && k2 != self.excluded
                        && let Some(mv) = pos.decode_legal_quiet_with_pinned(k2, self.pinned)
                        && mv != self.tt_move
                        && mv != self.tried_special[0]
                    {
                        self.tried_special[1] = mv;
                        return Some(PickedMove {
                            mv,
                            is_bad_capture: false,
                        });
                    }
                }
                Stage::CounterMove => {
                    self.stage = Stage::GenQuiets;
                    let cm = self.countermove;
                    if !cm.is_none()
                        && cm != self.killers[0]
                        && cm != self.killers[1]
                        && cm != self.excluded
                        && let Some(mv) = pos.decode_legal_quiet_with_pinned(cm, self.pinned)
                        && mv != self.tt_move
                        && mv != self.tried_special[0]
                        && mv != self.tried_special[1]
                    {
                        self.tried_special[2] = mv;
                        return Some(PickedMove {
                            mv,
                            is_bad_capture: false,
                        });
                    }
                }
                Stage::GenQuiets => {
                    self.gen_quiets(pos, buf, history, cont_history, prev1, prev2, prev4);
                }
                Stage::Quiets => {
                    let count = buf.moves.len().min(MAX_MOVES);
                    let cur = usize::from(self.idx);
                    if cur < count {
                        let mv = pick_best(buf, cur, count);
                        self.idx += 1;
                        return Some(PickedMove {
                            mv,
                            is_bad_capture: false,
                        });
                    }
                    self.idx = 0;
                    self.stage = Stage::BadCaptures;
                }
                Stage::BadCaptures => {
                    let cur = usize::from(self.idx);
                    if cur < usize::from(self.bad_len) {
                        let mv = buf.bad_captures[cur];
                        self.idx += 1;
                        return Some(PickedMove {
                            mv,
                            is_bad_capture: true,
                        });
                    }
                    self.stage = Stage::Done;
                }
                Stage::GenEvasions => {
                    self.gen_evasions(
                        pos,
                        buf,
                        history,
                        cont_history,
                        prev1,
                        prev2,
                        prev4,
                        capture_history,
                    );
                }
                Stage::Evasions => {
                    let count = buf.moves.len().min(MAX_MOVES);
                    let cur = usize::from(self.idx);
                    if cur < count {
                        let mv = pick_best(buf, cur, count);
                        self.idx += 1;
                        return Some(PickedMove {
                            mv,
                            is_bad_capture: false,
                        });
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::fen::Fen;
    use shakmaty::{CastlingMode, Chess};

    use crate::uci::debug::BENCH_FENS;

    use super::*;

    fn parse_fen(fen: &str, mode: CastlingMode) -> Chess {
        fen.parse::<Fen>().unwrap().into_position(mode).unwrap()
    }

    fn collect_all(
        pos: &FastPos,
        tt_move: Option<FastMove>,
        excluded: PackedMove,
        killers: [PackedMove; 2],
        countermove: PackedMove,
    ) -> Vec<PickedMove> {
        let hist = HistoryTable::new();
        let cont = ContHistory::new();
        let cap_hist = CaptureHistory::new();
        let mut buf = PlyMoveBuf::new();
        let mut picker = MovePicker::new(tt_move, excluded, killers, countermove, pos.is_check());
        let mut out = Vec::new();
        while let Some(pm) = picker.next(pos, &mut buf, &hist, &cont, None, None, None, &cap_hist) {
            out.push(pm);
        }
        out
    }

    fn assert_exact_set_and_no_dups(
        pos: &FastPos,
        tt_move: Option<FastMove>,
        excluded: PackedMove,
        killers: [PackedMove; 2],
        countermove: PackedMove,
        label: &str,
    ) {
        let mut expected_list = FastMoveList::new();
        pos.generate_legal_moves(&mut expected_list);
        let mut expected: Vec<u16> = expected_list
            .iter()
            .copied()
            .filter(|&m| Some(m) != tt_move && (excluded.is_none() || m.to_packed() != excluded))
            .map(FastMove::raw)
            .collect();
        expected.sort_unstable();

        let picked = collect_all(pos, tt_move, excluded, killers, countermove);
        let mut actual: Vec<u16> = picked.iter().map(|p| p.mv.raw()).collect();
        let raw_len = actual.len();
        actual.sort_unstable();
        actual.dedup();
        assert_eq!(
            actual.len(),
            raw_len,
            "MovePicker emitted duplicate moves on {label}"
        );
        assert_eq!(actual, expected, "MovePicker move set mismatch on {label}");

        // Verify `is_bad_capture` accuracy for normal (!in_check) nodes.
        if !pos.is_check() {
            for p in &picked {
                if p.is_bad_capture {
                    assert!(p.mv.is_capture(), "non-capture flagged as bad on {label}");
                    assert!(
                        !see_ge_fast(pos, p.mv, 0),
                        "SEE>=0 capture flagged as bad on {label}"
                    );
                } else if p.mv.is_capture() {
                    assert!(
                        see_ge_fast(pos, p.mv, 0),
                        "SEE<0 capture not flagged as bad on {label}"
                    );
                }
            }
        }
    }

    #[test]
    fn movepicker_exact_coverage_no_duplicates_across_all_scenarios() {
        let mut fens: Vec<(&str, CastlingMode)> = BENCH_FENS
            .iter()
            .map(|&f| (f, CastlingMode::Standard))
            .collect();
        fens.extend([
            // Promotions (quiet + capture, Q + underpromos), EP, pins, checks, double check, mate, stalemate
            (
                "1n2k3/2P5/8/8/8/8/6p1/4K2N w - - 0 1",
                CastlingMode::Standard,
            ),
            (
                "1n2k3/2P5/8/8/8/8/6p1/4K2N b - - 0 1",
                CastlingMode::Standard,
            ),
            ("8/8/8/KPp4r/8/8/8/7k w - c6 0 1", CastlingMode::Standard),
            ("8/8/8/3pP3/5K2/8/8/7k w - d6 0 1", CastlingMode::Standard),
            ("4r2k/8/8/8/6b1/8/8/4K3 w - - 0 1", CastlingMode::Standard),
            ("4r2k/8/8/8/8/4N3/3R4/4K3 w - - 0 1", CastlingMode::Standard),
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", CastlingMode::Standard),
            ("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1", CastlingMode::Standard),
            // Chess960 castling (including overlapping squares & pinned backrank rook)
            (
                "rk2r2q/pppppppp/8/8/8/8/PPPPPPPP/RK2R2Q w AEae - 0 1",
                CastlingMode::Chess960,
            ),
            ("6k1/8/8/8/8/8/8/rR3K1R w BH - 0 1", CastlingMode::Chess960),
            ("4k3/8/8/8/8/8/8/R4KR1 w AG - 0 1", CastlingMode::Chess960),
        ]);

        for (fen, mode) in fens {
            let chess = parse_fen(fen, mode);
            let fp = FastPos::from_chess(&chess);
            let mut legals = FastMoveList::new();
            fp.generate_legal_moves(&mut legals);

            // 1. No TT, no excluded, no killers/countermove.
            assert_exact_set_and_no_dups(
                &fp,
                None,
                PackedMove::NONE,
                [PackedMove::NONE; 2],
                PackedMove::NONE,
                fen,
            );

            // 2. With TT move + colliding/duplicate/illegal killers & countermove + excluded move.
            let first = legals.iter().copied().next();
            let first_quiet = legals.iter().copied().find(|m| m.is_quiet());
            let second_quiet = legals.iter().copied().filter(|m| m.is_quiet()).nth(1);
            let first_cap = legals.iter().copied().find(|m| m.is_capture());
            let bogus_killer = PackedMove::from_raw(0x0123);

            let k1 = first_quiet.map_or(bogus_killer, FastMove::to_packed);
            let k2 = second_quiet.map_or(k1, FastMove::to_packed);
            let cm = first_cap
                .or(first_quiet)
                .map_or(bogus_killer, FastMove::to_packed);

            // Colliding TT + killer + countermove.
            assert_exact_set_and_no_dups(&fp, first, PackedMove::NONE, [k1, k2], cm, fen);
            assert_exact_set_and_no_dups(&fp, first_quiet, PackedMove::NONE, [k1, k1], k1, fen);
            assert_exact_set_and_no_dups(
                &fp,
                first_cap,
                PackedMove::NONE,
                [cm, bogus_killer],
                k2,
                fen,
            );

            // Excluded move (Singular Extensions).
            if let Some(ex) = first {
                assert_exact_set_and_no_dups(&fp, None, ex.to_packed(), [k1, k2], cm, fen);
            }
            if let Some(ex_q) = first_quiet {
                assert_exact_set_and_no_dups(&fp, None, ex_q.to_packed(), [k1, k2], cm, fen);
            }
        }
    }

    #[test]
    fn movepicker_defers_quiet_generation_when_cut_on_good_capture_or_killer() {
        // Kiwipete has winning captures and quiet moves; good captures must arrive before killers,
        // killers before other quiets, and bad captures strictly last.
        let chess = parse_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            CastlingMode::Standard,
        );
        let fp = FastPos::from_chess(&chess);
        let mut legals = FastMoveList::new();
        fp.generate_legal_moves(&mut legals);

        let quiets: Vec<FastMove> = legals.iter().copied().filter(|m| m.is_quiet()).collect();
        assert!(quiets.len() >= 3);
        let k1 = quiets[0].to_packed();
        let k2 = quiets[1].to_packed();
        let cm = quiets[2].to_packed();

        let picked = collect_all(&fp, None, PackedMove::NONE, [k1, k2], cm);
        let good_cap_end = picked
            .iter()
            .position(|p| !p.mv.is_capture() && !p.mv.is_promotion())
            .unwrap();
        let bad_cap_start = picked.iter().position(|p| p.is_bad_capture).unwrap();

        // All moves before `good_cap_end` must be good captures or quiet queen promos.
        for p in &picked[..good_cap_end] {
            assert!(!p.is_bad_capture);
            assert!(p.mv.is_capture() || p.mv.promotion_role() == Some(Role::Queen));
        }
        // Immediately after good captures come k1, k2, cm in exact order.
        assert_eq!(picked[good_cap_end].mv, quiets[0]);
        assert_eq!(picked[good_cap_end + 1].mv, quiets[1]);
        assert_eq!(picked[good_cap_end + 2].mv, quiets[2]);
        // All moves from `bad_cap_start` onward must be bad captures.
        for p in &picked[bad_cap_start..] {
            assert!(p.is_bad_capture);
            assert!(p.mv.is_capture());
            assert!(!see_ge_fast(&fp, p.mv, 0));
        }
    }

    #[test]
    fn movepicker_orders_quiets_and_evasions_using_4ply_cont_history() {
        use shakmaty::{Color, Square};

        // Normal node: boost a quiet move exclusively via `prev4`.
        let start = FastPos::from_chess(&Chess::default());
        let hist = HistoryTable::new();
        let mut cont = ContHistory::new();
        let cap_hist = CaptureHistory::new();
        let prev4 = Some((Color::White, Role::Bishop, Square::C4));
        let boosted = FastMove::quiet(Square::G1, Square::F3);
        cont.update_fast(Color::White, prev4, Role::Knight, Square::F3, 2_000);

        let mut buf = PlyMoveBuf::new();
        let mut picker = MovePicker::new(
            None,
            PackedMove::NONE,
            [PackedMove::NONE; 2],
            PackedMove::NONE,
            false,
        );
        let first_with_prev4 = picker
            .next(&start, &mut buf, &hist, &cont, None, None, prev4, &cap_hist)
            .unwrap()
            .mv;
        assert_eq!(
            first_with_prev4, boosted,
            "4-ply continuation history should promote Nf3 to first quiet"
        );

        // When prev4 is None (ply < 4 or null move at ply - 4), all quiets have score 0
        // and the boosted entry is not read.
        let mut picker_none = MovePicker::new(
            None,
            PackedMove::NONE,
            [PackedMove::NONE; 2],
            PackedMove::NONE,
            false,
        );
        let mut picked_none = Vec::new();
        while let Some(pm) =
            picker_none.next(&start, &mut buf, &hist, &cont, None, None, None, &cap_hist)
        {
            picked_none.push(pm.mv);
        }
        assert_eq!(picked_none.len(), 20);
        assert_ne!(picked_none[0], boosted);

        // In-check evasion node: boost a quiet king evasion exclusively via `prev4`.
        let check_chess = parse_fen("4r2k/8/8/8/8/8/8/4K3 w - - 0 1", CastlingMode::Standard);
        let check_pos = FastPos::from_chess(&check_chess);
        let kf1 = FastMove::quiet(Square::E1, Square::F1);
        cont.update_fast(Color::White, prev4, Role::King, Square::F1, 2_000);

        let mut evasion_picker = MovePicker::new(
            None,
            PackedMove::NONE,
            [PackedMove::NONE; 2],
            PackedMove::NONE,
            true,
        );
        let first_evasion = evasion_picker
            .next(
                &check_pos, &mut buf, &hist, &cont, None, None, prev4, &cap_hist,
            )
            .unwrap()
            .mv;
        assert_eq!(
            first_evasion, kf1,
            "4-ply continuation history should order quiet check evasions"
        );
    }
}
