"""Tests for the latent planner and evaluation harness (T5, spec S3).

Planning is k=1: score every candidate action by cosine similarity between the
world model's predicted next-state embedding and the goal embedding. All tests
run on CPU.
"""

import pytest
import torch


@pytest.fixture
def world_model():
    from jepa_harness.predictor import JEPAWorldModel

    torch.manual_seed(0)
    return JEPAWorldModel(dim=32, hidden=64, num_layers=2)


class TestPlannerMechanics:
    def test_returns_action_from_candidates(self, world_model):
        from jepa_harness.planner import LatentPlanner

        planner = LatentPlanner(world_model, action_encoder=None)
        state_emb = torch.randn(32)
        goal_emb = world_model.goal_embedding(torch.randn(32))
        action, scores = planner.plan_action(
            state_emb, goal_emb, ["up", "down", "left", "right"]
        )
        assert action in ("up", "down", "left", "right")
        assert set(scores) == {"up", "down", "left", "right"}
        assert all(torch.isfinite(s) for s in scores.values())

    def test_picks_action_with_best_prediction(self, world_model):
        """Stub world model: each action predicts a distinct next embedding."""
        from jepa_harness.planner import LatentPlanner

        predictions = {
            "up": torch.tensor([1.0, 0.0]),
            "down": torch.tensor([0.9, 0.1]),  # closest to goal
            "left": torch.tensor([0.0, 1.0]),
            "right": torch.tensor([0.0, 0.5]),
        }

        class StubModel:
            def predict_next(self, state_emb, action_emb):
                for action, emb in predictions.items():
                    if torch.equal(action_emb, _action_emb(action)):
                        return emb
                raise AssertionError("unexpected action embedding")

        def _action_emb(action):
            base = torch.zeros(32)
            base[list(predictions).index(action)] = 1.0
            return base

        class StubActionEncoder:
            def encode_text(self, text):
                return _action_emb(text)

        planner = LatentPlanner(StubModel(), StubActionEncoder())
        goal = torch.tensor([0.85, 0.15])
        action, scores = planner.plan_action(
            torch.randn(32), goal, ["up", "down", "left", "right"]
        )
        assert action == "down"
        assert scores["down"] == max(scores.values())

    def test_deterministic_for_fixed_model(self, world_model):
        from jepa_harness.planner import LatentPlanner

        planner = LatentPlanner(world_model, action_encoder=None)
        torch.manual_seed(3)
        state_emb = torch.randn(32)
        goal_emb = world_model.goal_embedding(torch.randn(32))
        a1, s1 = planner.plan_action(state_emb, goal_emb, ["up", "down"])
        a2, s2 = planner.plan_action(state_emb, goal_emb, ["up", "down"])
        assert a1 == a2
        for action in s1:
            assert torch.allclose(s1[action], s2[action])

    def test_rejects_empty_candidates(self, world_model):
        from jepa_harness.planner import LatentPlanner

        planner = LatentPlanner(world_model, action_encoder=None)
        with pytest.raises(ValueError):
            planner.plan_action(
                torch.randn(32), world_model.goal_embedding(torch.randn(32)), []
            )


class StructuredPositionEncoder:
    """Test fixture: encodes grid text into a structured vector.

    Layout (dim 32): dims 0-3 = x, y, goal_x, goal_y (scaled /4);
    dims 4-28 = obstacle occupancy bits per cell.
    Structural, unlike the hash-based MockEncoder, so planning-by-similarity
    can actually work after training.
    """

    dim = 32

    def encode_text(self, text: str) -> torch.Tensor:
        import re

        vec = torch.zeros(self.dim)
        agent = re.search(r"agent at (\d+),(\d+)", text)
        goal = re.search(r"goal at (\d+),(\d+)", text)
        obstacles = re.search(r"obstacles at ([\d ,;]+)", text)
        if agent:
            vec[0] = int(agent.group(1)) / 4
            vec[1] = int(agent.group(2)) / 4
        if goal:
            vec[2] = int(goal.group(1)) / 4
            vec[3] = int(goal.group(2)) / 4
        if obstacles:
            pairs = re.findall(r"(\d+),(\d+)", obstacles.group(1))
            for x, y in pairs:
                vec[4 + int(x) * 5 + int(y)] = 1.0
        return vec

    def encode(self, obs):
        return self.encode_text(obs)


class TestIntegratedPlanningLoop:
    """Train the JEPA world model on grid transitions, then plan to the goal."""

    @pytest.fixture(scope="class")
    def trained_setup(self):
        from jepa_harness.encoder import MockEncoder
        from jepa_harness.envs import HybridGridWorld, TrajectoryCollector
        from jepa_harness.predictor import JEPAWorldModel

        # Diverse layouts: one deterministic episode per seed. A single seed
        # yields ~2 unique states and the world model collapses to a constant.
        envs = [HybridGridWorld(width=5, height=5, seed=seed) for seed in range(12)]
        merged = []
        for env_i in envs:
            collector_i = TrajectoryCollector(env_i)
            collector_i.run_episode(max_steps=40)
            merged.extend(collector_i.transitions)
        env = envs[0]
        state_encoder = StructuredPositionEncoder()
        action_encoder = MockEncoder(dim=32, salt="action")
        merged_collector = TrajectoryCollector(envs[0])
        merged_collector.transitions = merged
        states, actions, next_states = merged_collector.to_training_batch(
            state_encoder, action_encoder
        )
        torch.manual_seed(0)
        model = JEPAWorldModel(dim=32, hidden=64, num_layers=2)
        initial_loss = model.loss(states, actions, next_states).item()
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
        for _ in range(800):
            optimizer.zero_grad()
            loss = model.loss(states, actions, next_states)
            loss.backward()
            model.update_target(momentum=0.996)
            optimizer.step()
        final_loss = model.loss(states, actions, next_states).item()
        assert final_loss < 0.2 * initial_loss, (
            f"world model training failed: {initial_loss:.3f} -> {final_loss:.3f}"
        )
        return env, model, state_encoder, action_encoder

    def test_planner_solves_grid_world(self, trained_setup):
        from jepa_harness.evaluation import evaluate_policy
        from jepa_harness.planner import LatentPlanner

        env, model, state_encoder, action_encoder = trained_setup
        planner = LatentPlanner(model, action_encoder)
        metrics = evaluate_policy(
            model=model,
            planner=planner,
            env=env,
            state_encoder=state_encoder,
            goal_from_state=lambda s: s.goal_pos,
            num_episodes=5,
            max_steps=50,
        )
        assert metrics.success_rate >= 0.8, (
            f"planner failed: success_rate={metrics.success_rate:.2f}, "
            f"steps={metrics.mean_steps:.1f}"
        )
        assert 0 <= metrics.planning_efficiency <= 1.0

    def test_metrics_fields_are_valid(self, trained_setup):
        from jepa_harness.evaluation import evaluate_policy
        from jepa_harness.planner import LatentPlanner

        env, model, state_encoder, action_encoder = trained_setup
        planner = LatentPlanner(model, action_encoder)
        metrics = evaluate_policy(
            model=model,
            planner=planner,
            env=env,
            state_encoder=state_encoder,
            goal_from_state=lambda s: s.goal_pos,
            num_episodes=3,
            max_steps=50,
        )
        assert 0.0 <= metrics.success_rate <= 1.0
        assert metrics.mean_steps >= 0
        assert 0.0 <= metrics.planning_efficiency <= 1.0

    def test_decisions_are_logged(self, trained_setup, tmp_path):
        from jepa_harness.evaluation import evaluate_policy
        from jepa_harness.planner import LatentPlanner
        from jepa_harness.session_log import SessionLog

        env, model, state_encoder, action_encoder = trained_setup
        planner = LatentPlanner(model, action_encoder)
        log_path = tmp_path / "session.jsonl"
        evaluate_policy(
            model=model,
            planner=planner,
            env=env,
            state_encoder=state_encoder,
            goal_from_state=lambda s: s.goal_pos,
            num_episodes=2,
            max_steps=50,
            session_log=SessionLog(log_path),
        )
        entries = list(SessionLog(log_path).read())
        assert len(entries) >= 4
        for entry in entries:
            assert entry["chosen"] in entry["candidates"]
            assert set(entry["candidates"]) == set(entry["scores"])
        # Replayable: the trajectory derives from the log alone.
        assert entries[0]["step"] == 0
