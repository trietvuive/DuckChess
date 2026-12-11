//! Triangular principal variation (PV) table.
//!
//! Stores exact legal PV lines per ply during search so PV reporting and root
//! move extraction never rely on fragile transposition table walks.

use shakmaty::Move;

use super::types::MAX_PLY;

pub(super) struct PvTable {
    lines: Vec<Vec<Move>>,
}

impl PvTable {
    pub(super) fn new() -> Self {
        let mut lines = Vec::with_capacity(MAX_PLY + 1);
        for _ in 0..=MAX_PLY {
            lines.push(Vec::with_capacity(MAX_PLY));
        }
        Self { lines }
    }

    #[inline]
    pub(super) fn clear_ply(&mut self, ply: usize) {
        if let Some(line) = self.lines.get_mut(ply) {
            line.clear();
        }
    }

    /// Set the PV at `ply` to `[mv, ...pv[ply + 1]]`.
    pub(super) fn update(&mut self, ply: usize, mv: &Move) {
        if ply + 1 >= self.lines.len() {
            return;
        }
        let (head, tail) = self.lines.split_at_mut(ply + 1);
        let cur = &mut head[ply];
        let child = &tail[0];
        cur.clear();
        cur.push(mv.clone());
        cur.extend_from_slice(child);
    }

    pub(super) fn root_pv(&self) -> Vec<Move> {
        self.lines[0].clone()
    }
}
