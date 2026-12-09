"""Tests for the hybrid environment and trajectory collector (T4, spec S1).

The environment mixes text and image observations of a deterministic grid
world. All tests run on CPU with the MockEncoder.
"""

import pytest
import torch
from PIL import Image


@pytest.fixture
def env():
    from jepa_harness.envs import HybridGridWorld

    return HybridGridWorld(width=5, height=5, seed=7)


class TestEnvironmentDynamics:
    def test_reset_is_deterministic(self, env):
        obs_a = env.reset()
        obs_b = env.reset()
        assert obs_a.agent_pos == obs_b.agent_pos
        assert obs_a.text == obs_b.text

    def test_reset_is_randomizable(self):
        from jepa_harness.envs import HybridGridWorld

        env_a = HybridGridWorld(width=5, height=5, seed=1)
        env_b = HybridGridWorld(width=5, height=5, seed=2)
        assert env_a.reset().agent_pos != env_b.reset().agent_pos

    def test_valid_action_moves_agent(self, env):
        obs = env.reset()
        start = obs.agent_pos
        next_obs, done = env.step("right")
        if start[0] + 1 < env.width and env.is_free((start[0] + 1, start[1])):
            assert next_obs.agent_pos == (start[0] + 1, start[1])
        else:
            assert next_obs.agent_pos == start

    def test_invalid_action_raises(self, env):
        env.reset()
        with pytest.raises(ValueError):
            env.step("jump")

    def test_reaching_goal_is_done(self, env):
        env.reset()
        steps = 0
        done = False
        while not done and steps < 200:
            _, done = env.step(env.action_toward_goal())
            steps += 1
        assert done
        assert steps <= 200


class TestHybridObservations:
    def test_text_observation_describes_state(self, env):
        obs = env.reset()
        assert str(obs.agent_pos[0]) in obs.text
        assert str(obs.agent_pos[1]) in obs.text
        assert "goal" in obs.text.lower()

    def test_text_changes_when_agent_moves(self, env):
        obs = env.reset()
        start_text = obs.text
        next_obs, _ = env.step("down")
        if next_obs.agent_pos != obs.agent_pos:
            assert next_obs.text != start_text

    def test_image_observation_deterministic(self, env):
        env.reset()
        img_a = env.render_image()
        img_b = env.render_image()
        assert isinstance(img_a, Image.Image)
        assert img_a.tobytes() == img_b.tobytes()

    def test_image_changes_when_scene_changes(self, env):
        obs = env.reset()
        img_before = env.render_image()
        next_obs, _ = env.step("down")
        if next_obs.agent_pos != obs.agent_pos:
            img_after = env.render_image()
            assert img_before.tobytes() != img_after.tobytes()


class TestTrajectoryCollector:
    def test_collects_transitions(self, env):
        from jepa_harness.envs import TrajectoryCollector

        collector = TrajectoryCollector(env)
        collector.run_episode(max_steps=20)
        assert len(collector.transitions) > 0
        for state, action, next_state in collector.transitions:
            assert state.text != ""
            assert action in ("up", "down", "left", "right")

    def test_transitions_chain(self, env):
        from jepa_harness.envs import TrajectoryCollector

        collector = TrajectoryCollector(env)
        collector.run_episode(max_steps=10)
        for i in range(len(collector.transitions) - 1):
            assert collector.transitions[i][2] is collector.transitions[i + 1][0]

    def test_peek_step_does_not_mutate_env(self, env):
        env.reset()
        before = env.render_image().tobytes()
        peeked, _ = env.peek_step("down")
        assert env.render_image().tobytes() == before
        real, real_done = env.step("down")
        assert peeked.text == real.text
        assert peeked.agent_pos == real.agent_pos

    def test_peek_step_rejects_invalid_action(self, env):
        env.reset()
        with pytest.raises(ValueError):
            env.peek_step("jump")

    def test_full_dynamics_records_all_actions(self, env):
        """explore_all_actions: every visited state records all 4 actions,
        including blocked ones (state -> same state)."""
        from jepa_harness.envs import ACTIONS

        from jepa_harness.envs import TrajectoryCollector

        collector = TrajectoryCollector(env)
        collector.run_episode(max_steps=10, explore_all_actions=True)
        by_state: dict = {}
        for state, action, next_state in collector.transitions:
            by_state.setdefault(state.text, {})[action] = next_state
        for state_text, actions_seen in by_state.items():
            assert set(actions_seen) == set(ACTIONS)
        blocked = [
            (s, a, n)
            for s, a, n in collector.transitions
            if s.agent_pos == n.agent_pos and n.text != ""
        ]
        assert blocked, "no blocked transitions recorded"

    def test_collector_reaches_goal_on_every_reachable_layout(self):
        """BFS-based collection: reachable layouts always finish (no greedy loops)."""
        from jepa_harness.envs import HybridGridWorld, TrajectoryCollector
        from jepa_harness.evaluation import shortest_path_length

        for grid in (4, 5, 6):
            for seed in range(10):
                env = HybridGridWorld(width=grid, height=grid, seed=seed)
                obs = env.reset()
                optimal = shortest_path_length(env, obs.agent_pos, obs.goal_pos)
                if optimal <= 0:
                    continue  # unreachable layout: nothing to assert
                collector = TrajectoryCollector(env)
                assert collector.run_episode(max_steps=40), (
                    f"grid {grid} seed {seed} reachable but collector never finished"
                )

    def test_to_training_batch_uses_mock_encoder(self, env):
        from jepa_harness.encoder import MockEncoder
        from jepa_harness.envs import TrajectoryCollector

        collector = TrajectoryCollector(env)
        collector.run_episode(max_steps=15)
        state_encoder = MockEncoder(dim=64)
        action_encoder = MockEncoder(dim=64, salt="action")
        states, actions, next_states = collector.to_training_batch(
            state_encoder, action_encoder
        )
        assert states.shape == (len(collector.transitions), 64)
        assert actions.shape == (len(collector.transitions), 64)
        assert next_states.shape == (len(collector.transitions), 64)
        assert torch.isfinite(states).all()
