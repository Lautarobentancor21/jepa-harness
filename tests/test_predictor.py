"""Tests for the JEPA latent world model (predictor + EMA target).

Specs: odd/tasks/jepa-hybrid-harness.md S3 — lightweight transformer predictor
mapping [state_emb; action_emb] -> predicted next-state embedding, with an EMA
target pathway to prevent representation collapse. Runs fully on CPU.
"""

import copy

import pytest
import torch

DIM = 64
HIDDEN = 128


@pytest.fixture
def model():
    from jepa_harness.predictor import JEPAWorldModel

    torch.manual_seed(0)
    return JEPAWorldModel(dim=DIM, hidden=HIDDEN, num_layers=2)


@pytest.fixture
def synthetic_batch():
    """Deterministic fake transitions: next state = rotate(state) + action_bias."""

    def make(batch_size: int = 32):
        torch.manual_seed(42)
        states = torch.randn(batch_size, DIM)
        actions = torch.randn(batch_size, DIM)
        angle = 0.3
        cos, sin = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
        rot = torch.eye(DIM)
        rot[0, 0], rot[0, 1] = cos, -sin
        rot[1, 0], rot[1, 1] = sin, cos
        next_states = (states @ rot.T) + 0.25 * actions
        return states, actions, next_states

    return make


class TestForward:
    def test_single_step_output_shape(self, model):
        state = torch.randn(DIM)
        action = torch.randn(DIM)
        predicted = model.predict_next(state, action)
        # Predictions live in the latent (hidden) space, like Agentic-JEPA.
        assert predicted.shape == (HIDDEN,)
        assert torch.isfinite(predicted).all()

    def test_batch_output_shape(self, model):
        states = torch.randn(8, DIM)
        actions = torch.randn(8, DIM)
        predicted = model.predict_next(states, actions)
        assert predicted.shape == (8, HIDDEN)


class TestEMATarget:
    def test_target_adapter_is_frozen(self, model):
        assert all(
            not p.requires_grad for p in model.target_state_adapter.parameters()
        )

    def test_target_tracks_state_adapter(self, model):
        before = copy.deepcopy(model.target_state_adapter.weight)
        model.update_target(momentum=0.9)
        blend = 0.1 * model.state_adapter.weight + 0.9 * before
        assert torch.allclose(model.target_state_adapter.weight, blend)

    def test_target_does_not_receive_optimizer_gradients(self, model, synthetic_batch):
        states, actions, next_states = synthetic_batch()
        loss = model.loss(states, actions, next_states)
        loss.backward()
        for p in model.target_state_adapter.parameters():
            assert p.grad is None


class TestSelfSupervisedTraining:
    def test_loss_decreases_on_synthetic_dynamics(self, model, synthetic_batch):
        states, actions, next_states = synthetic_batch()
        initial_loss = model.loss(states, actions, next_states).item()
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
        for _ in range(500):
            optimizer.zero_grad()
            loss = model.loss(states, actions, next_states)
            loss.backward()
            model.update_target(momentum=0.996)
            optimizer.step()
        final_loss = model.loss(states, actions, next_states).item()
        assert final_loss < 0.1 * initial_loss, (
            f"training did not converge: {initial_loss:.4f} -> {final_loss:.4f}"
        )

    def test_loss_is_finite_and_nonnegative(self, model, synthetic_batch):
        states, actions, next_states = synthetic_batch()
        loss = model.loss(states, actions, next_states)
        assert torch.isfinite(loss)
        assert loss >= 0
