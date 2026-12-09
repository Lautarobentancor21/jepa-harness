"""End-to-end demo tests (T6, spec S4).

The demo must be reproducible: fixed seeds, CPU-only, no external model
downloads. It trains the world model, evaluates the planner, narrates one
episode, and optionally saves the final rendered frame.
"""

import pytest
from PIL import Image


@pytest.fixture(scope="module")
def demo_result():
    from jepa_harness.demo import run_demo

    return run_demo(num_episodes=5, seed=0)


class TestDemoEndToEnd:
    def test_demo_solves_grid_world(self, demo_result):
        metrics, _ = demo_result
        assert metrics.success_rate >= 0.8
        assert 0 <= metrics.planning_efficiency <= 1.0

    def test_demo_narrates_episode(self, demo_result):
        _, narration = demo_result
        assert len(narration) >= 2
        # Planning lines carry action+score; the last line is the terminal status.
        for line in narration[:-1]:
            assert "action=" in line and "score=" in line

    def test_demo_is_reproducible(self):
        from jepa_harness.demo import run_demo

        metrics_a, _ = run_demo(num_episodes=3, seed=0)
        metrics_b, _ = run_demo(num_episodes=3, seed=0)
        assert metrics_a == metrics_b

    def test_demo_can_save_final_frame(self, tmp_path):
        from jepa_harness.demo import run_demo

        image_path = tmp_path / "final_frame.png"
        _, narration = run_demo(num_episodes=3, seed=0, final_image_path=image_path)
        assert image_path.exists()
        assert isinstance(Image.open(image_path), Image.Image)
