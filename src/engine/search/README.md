# Search

Alpha-beta negamax search engine with:

- **Iterative Deepening & Aspiration Windows**: Progressive depth search with widening bounds.
- **Principal Variation Search (PVS) & Late Move Reductions (LMR)**: Null-window probing and depth reduction on late quiet moves with full re-search on fail-high.
- **Null-Move Pruning (NMP) & Check Extensions**: Safe pruning outside pawn endgames and bounded check extensions up to `MAX_PLY`.
- **Quiescence Search**: Fail-soft tactical search with in-check evasion handling, MVV-LVA capture/promotion ordering, and delta pruning.
- **Lockless Transposition Table**: Zero-`unsafe` atomic Hyatt-XOR table with mate-score ply adjustment and generation aging.
- **Draw Detection**: Repetition (game history + search tree), 50-move rule (preserving checkmate priority), and insufficient material.
- **Triangular PV Table, MultiPV, Randomness, and Lazy SMP**: Exact PV reporting via callback and multi-threaded search with depth diversity.
