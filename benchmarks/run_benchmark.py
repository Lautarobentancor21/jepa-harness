"""Benchmark runner: full pipeline across grid sizes and seeds (T9).

Deterministic: fixed seeds per row, no downloads, CPU-friendly at default
sizes. Results are dicts so they serialize straight into the benchmark table.

Usage:
    python -m benchmarks.run_benchmark --grids 4 5 6 --seeds-per-size 5
"""

from __future__ import annotations

import argparse
import statistics
from typing import Dict, Iterable, List

from jepa_harness.encoder import MockEncoder
from jepa_harness.envs import HybridGridWorld
from jepa_harness.evaluation import evaluate_policy
from jepa_harness.planner import LatentPlanner
from jepa_harness.training import collect_training_batch, train_world_model


def run_benchmark(
    grid_sizes: Iterable[int],
    seeds_per_size: int,
    eval_episodes: int,
    train_steps: int,
) -> List[Dict]:
    """Run collect -> train -> evaluate per (grid size, seed); return rows."""
    from tests.test_planner import StructuredPositionEncoder

    rows: List[Dict] = []
    for grid in grid_sizes:
        for seed in range(seeds_per_size):
            envs = [
                HybridGridWorld(width=grid, height=grid, seed=s)
                for s in range(12)
            ]
            state_encoder = StructuredPositionEncoder()
            action_encoder = MockEncoder(dim=32, salt="action")
            states, actions, next_states = collect_training_batch(
                envs, state_encoder, action_encoder
            )
            model = train_world_model(states, actions, next_states, steps=train_steps)
            planner = LatentPlanner(model, action_encoder)
            metrics = evaluate_policy(
                model=model,
                planner=planner,
                env=envs[seed],
                state_encoder=state_encoder,
                goal_from_state=lambda s: s.goal_pos,
                num_episodes=eval_episodes,
                max_steps=50,
            )
            rows.append(
                {
                    "grid": grid,
                    "seed": seed,
                    "success_rate": round(metrics.success_rate, 3),
                    # None when no episode succeeded: mean steps is undefined,
                    # not zero. Under-trained models hit this (see BENCHMARK.md).
                    "mean_steps": round(metrics.mean_steps, 2)
                    if metrics.mean_steps == metrics.mean_steps
                    else None,
                    "planning_efficiency": round(metrics.planning_efficiency, 3),
                }
            )
    return rows


def summarize(rows: List[Dict]) -> Dict[int, Dict[str, float]]:
    """Aggregate rows by grid size."""
    summary: Dict[int, Dict[str, float]] = {}
    by_grid: Dict[int, List[Dict]] = {}
    for row in rows:
        by_grid.setdefault(row["grid"], []).append(row)
    for grid, group in sorted(by_grid.items()):
        summary[grid] = {
            "success_rate": statistics.mean(r["success_rate"] for r in group),
            "planning_efficiency": statistics.mean(
                r["planning_efficiency"] for r in group
            ),
        }
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="JEPA harness benchmark")
    parser.add_argument("--grids", type=int, nargs="+", default=(4, 5, 6))
    parser.add_argument("--seeds-per-size", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--train-steps", type=int, default=800)
    args = parser.parse_args(argv)

    rows = run_benchmark(
        grid_sizes=args.grids,
        seeds_per_size=args.seeds_per_size,
        eval_episodes=args.episodes,
        train_steps=args.train_steps,
    )
    print(f"{'grid':>5} {'seed':>5} {'success':>8} {'steps':>7} {'eff':>6}")
    for row in rows:
        steps = f"{row['mean_steps']:>7.1f}" if row["mean_steps"] is not None else "    ---"
        print(
            f"{row['grid']:>5} {row['seed']:>5} {row['success_rate']:>8.2f} "
            f"{steps} {row['planning_efficiency']:>6.2f}"
        )
    print("\nby grid size:")
    for grid, stats in summarize(rows).items():
        print(
            f"  grid {grid}: success={stats['success_rate']:.2f} "
            f"efficiency={stats['planning_efficiency']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
