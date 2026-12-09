"""Shared self-supervised training loop for the JEPA world model.

Single source of truth used by the demo, the benchmark, and any future
training entry point: Adam, fixed steps, EMA target update every step.
"""

from __future__ import annotations

from typing import Tuple

import torch

from .predictor import JEPAWorldModel

TRAIN_SEED = 0
LEARNING_RATE = 2e-3
TARGET_MOMENTUM = 0.996


def train_world_model(
    states: torch.Tensor,
    actions: torch.Tensor,
    next_states: torch.Tensor,
    steps: int = 800,
    learning_rate: float = LEARNING_RATE,
    momentum: float = TARGET_MOMENTUM,
) -> JEPAWorldModel:
    """Train a JEPAWorldModel on transition tensors; returns the trained model."""
    torch.manual_seed(TRAIN_SEED)
    model = JEPAWorldModel(dim=states.shape[-1], hidden=64, num_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model.loss(states, actions, next_states)
        loss.backward()
        model.update_target(momentum=momentum)
        optimizer.step()
    return model


def collect_training_batch(
    envs,
    state_encoder,
    action_encoder,
    max_steps: int = 40,
    explore_all_actions: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One deterministic episode per env, all transitions merged into tensors.

    ``explore_all_actions=True`` (default) records every action's outcome per
    visited state, so the planner never scores extrapolated (state, action)
    pairs — the failure mode that made grid-4 layouts unplanable.
    """
    from .envs import TrajectoryCollector

    merged = []
    for env in envs:
        collector = TrajectoryCollector(env)
        collector.run_episode(max_steps=max_steps, explore_all_actions=explore_all_actions)
        merged.extend(collector.transitions)
    batch_collector = TrajectoryCollector(envs[0])
    batch_collector.transitions = merged
    return batch_collector.to_training_batch(state_encoder, action_encoder)
