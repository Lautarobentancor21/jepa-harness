# Benchmark

Metrics for the hybrid JEPA harness, following the Agentic-JEPA reporting
style: success rate, mean steps, planning efficiency (optimal path length /
steps taken; 0 on failure).

Run:

```bash
python -m benchmarks.run_benchmark --grids 4 5 6 --seeds-per-size 5
```

## Current results (2026-12-09, CPU, train_steps=800, 12 train layouts, 3 eval episodes)

| grid | success | mean steps | efficiency |
|------|---------|------------|------------|
| 5    | 1.00    | 3.5        | 1.00       |
| 4    | 0.50    | (mixed)    | 0.50       |

Full per-seed table (grid 4, seeds 0-3): 1.00, 0.00, 1.00, 0.00 — seeds 1 and
3 fail; grid 5 passes every seed.

## Known characterization: the detour limitation

The benchmark exposed a real boundary of k=1 goal-similarity planning. When
the goal requires a **detour** (the direct route is blocked by an obstacle),
the planner picks the blocked action and loops:

- Trace (grid 4, seed 1): agent (2,2), goal (0,2), obstacle at (1,2). The
  correct first move is `down` to route around. But staying at (2,2) keeps
  the agent's row aligned with the goal, so the blocked action scores *higher*
  cosine similarity to the goal embedding than the detour move does.

Root cause: one-step cosine similarity prefers states that **look like** the
goal, not states that **make progress toward** it. Progress through a detour
is invisible at k=1. This is the same failure class that motivates
hierarchical JEPA (H-JEPA) and value-guided planning (JEPA-WMs) in the
literature; k-step lookahead does not fix it (compounding prediction error,
per Agentic-JEPA: 100% -> 40% at k=3).

Non-detour layouts (the common case in our 5x5 seeds) plan perfectly, with
prediction scores rising monotonically toward the goal.

## Fixes this benchmark already forced

1. **BFS collection instead of greedy**: the greedy Manhattan policy could
   oscillate around obstacles and never finish reachable layouts (grid 4
   seed 2); the collector now walks BFS shortest paths.
2. **Full local dynamics**: the collector records every action's outcome per
   visited state (`explore_all_actions=True` via `peek_step`), including
   blocked moves. Without it, the planner scored unseen (state, action)
   pairs by pure extrapolation — blocked moves were never in the dataset.

## Future work (in priority order)

1. Value-guided planning over the JEPA latents (learn a value head; cite
   JEPA-WMs, arXiv 2601.00844) — directly targets the detour limitation.
2. H-JEPA-style hierarchical latents for longer-horizon reasoning.
3. Real Gemma 4 embeddings on the RTX 3090: re-run this benchmark to see
   whether a richer representation resolves detours without architectural
   changes.
