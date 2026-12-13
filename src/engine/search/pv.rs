//! Flat, zero-allocation triangular principal variation (PV) table.
//!
//! Stores compact 2-byte [`PackedMove`] entries per ply during search so PV
//! updates are simple stack copies with zero heap allocations. Exact [`Move`]
//! vectors are materialized only when reporting completed root iterations.

use shakmaty::Move;

use crate::engine::board::FastPos;
use crate::engine::tt::PackedMove;

use super::types::MAX_PLY;

pub(super) struct PvTable {
    table: [[PackedMove; MAX_PLY]; MAX_PLY + 1],
    lengths: [usize; MAX_PLY + 1],
}

impl PvTable {
    pub(super) const fn new() -> Self {
        Self {
            table: [[PackedMove::NONE; MAX_PLY]; MAX_PLY + 1],
            lengths: [0; MAX_PLY + 1],
        }
    }

    pub(super) fn clear(&mut self) {
        self.lengths.fill(0);
    }

    #[inline]
    pub(super) fn clear_ply(&mut self, ply: usize) {
        if ply <= MAX_PLY {
            self.lengths[ply] = 0;
        }
    }

    /// Set the PV at `ply` to `[mv, ...pv[ply + 1]]`.
    #[inline]
    pub(super) fn update(&mut self, ply: usize, mv: PackedMove) {
        if ply >= MAX_PLY {
            return;
        }
        let child_len = self.lengths[ply + 1].min(MAX_PLY - 1);
        self.table[ply][0] = mv;
        if child_len > 0 {
            let (head, tail) = self.table.split_at_mut(ply + 1);
            head[ply][1..=child_len].copy_from_slice(&tail[0][..child_len]);
        }
        self.lengths[ply] = child_len + 1;
    }

    /// Reconstruct the legal root PV line starting from `root_pos`.
    pub(super) fn root_pv(&self, root_pos: &FastPos) -> Vec<Move> {
        let len = self.lengths[0];
        let mut out = Vec::with_capacity(len);
        let mut cur = root_pos.clone();
        for &packed in &self.table[0][..len] {
            let Some(mv) = cur.decode_packed_move(packed) else {
                break;
            };
            let sm = mv.to_shakmaty(&cur);
            cur.make_move(mv);
            out.push(sm);
        }
        out
    }
}
