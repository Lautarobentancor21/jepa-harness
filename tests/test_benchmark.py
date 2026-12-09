"""Tests for the benchmark runner (T9).

Runs the full pipeline (collect -> train -> evaluate) across grid sizes and
seeds, reporting one result row per seed. Deterministic given fixed params.
"""

import pytest


@pytest.fixture(scope="module")
def benchmark_results():
    from benchmarks.run_benchmark import run_benchmark

    return run_benchmark(
        grid_sizes=(4, 5),
        seeds_per_size=3,
        eval_episodes=3,
        train_steps=600,
    )


class TestBenchmark:
    def test_one_row_per_seed(self, benchmark_results):
        assert len(benchmark_results) == 6  # 2 grid sizes x 3 seeds

    def test_rows_have_valid_metrics(self, benchmark_results):
        for row in benchmark_results:
            assert 0.0 <= row["success_rate"] <= 1.0
            # None when no episode succeeded (mean steps is undefined, not 0).
            assert row["mean_steps"] is None or row["mean_steps"] >= 0
            assert 0.0 <= row["planning_efficiency"] <= 1.0
            assert row["grid"] in (4, 5)
            assert 0 <= row["seed"] < 3

    def test_deterministic(self):
        from benchmarks.run_benchmark import run_benchmark

        a = run_benchmark(grid_sizes=(4,), seeds_per_size=2, eval_episodes=2,
                          train_steps=600)
        b = run_benchmark(grid_sizes=(4,), seeds_per_size=2, eval_episodes=2,
                          train_steps=600)
        assert a == b
