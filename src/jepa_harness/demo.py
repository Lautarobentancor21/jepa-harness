"""End-to-end demo: train the JEPA world model, evaluate the planner, narrate.

Reproducible by construction: fixed seeds, CPU-only, no model downloads.
The real Gemma 4 encoder is exercised later on the RTX 3090 machine; the demo
uses the structured test encoder plus the mock action encoder.

Usage:
    python -m jepa_harness.demo [--image final_frame.png]

See odd/tasks/jepa-hybrid-harness.md (T6, S4).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from .envs import ACTIONS, HybridGridWorld, TrajectoryCollector
from .evaluation import Metrics, evaluate_policy
from .planner import LatentPlanner
from .predictor import JEPAWorldModel

TRAIN_SEEDS = range(12)
TRAIN_STEPS = 800
LEARNING_RATE = 2e-3
TARGET_MOMENTUM = 0.996


def run_demo(
    num_episodes: int = 5,
    seed: int = 0,
    final_image_path: Optional[Path] = None,
) -> Tuple[Metrics, List[str]]:
    """Train on grid transitions, evaluate the planner, narrate one episode.

    Returns (metrics, narration_lines).
    """
    # Structured test encoder: grid text -> position vector (dim 32).
    from tests.test_planner import StructuredPositionEncoder
    from .encoder import MockEncoder

    # 1. Collect transitions from diverse layouts.
    envs = [HybridGridWorld(width=5, height=5, seed=s) for s in TRAIN_SEEDS]
    merged: list = []
    for env in envs:
        collector = TrajectoryCollector(env)
        collector.run_episode(max_steps=40)
        merged.extend(collector.transitions)
    train_env = envs[seed % len(envs)]

    state_encoder = StructuredPositionEncoder()
    action_encoder = MockEncoder(dim=32, salt="action")
    merged_collector = TrajectoryCollector(train_env)
    merged_collector.transitions = merged
    states, actions, next_states = merged_collector.to_training_batch(
        state_encoder, action_encoder
    )

    # 2. Train the world model (self-supervised JEPA objective).
    torch.manual_seed(0)
    model = JEPAWorldModel(dim=32, hidden=64, num_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(TRAIN_STEPS):
        optimizer.zero_grad()
        loss = model.loss(states, actions, next_states)
        loss.backward()
        model.update_target(momentum=TARGET_MOMENTUM)
        optimizer.step()

    # 3. Evaluate the planner.
    planner = LatentPlanner(model, action_encoder)
    metrics = evaluate_policy(
        model=model,
        planner=planner,
        env=train_env,
        state_encoder=state_encoder,
        goal_from_state=lambda s: s.goal_pos,
        num_episodes=num_episodes,
        max_steps=50,
    )

    # 4. Narrate one episode step by step.
    narration = _narrate_episode(model, planner, train_env, state_encoder)
    if final_image_path is not None:
        train_env.render_image().save(final_image_path)
    return metrics, narration


def _narrate_episode(model, planner, env, state_encoder) -> List[str]:
    lines: List[str] = []
    obs = env.reset()
    goal_emb = model.goal_embedding(
        state_encoder.encode_text(env.goal_observation().text)
    )
    done = False
    step = 0
    while not done and step < 50:
        state_emb = state_encoder.encode_text(obs.text)
        action, scores = planner.plan_action(state_emb, goal_emb, list(ACTIONS))
        best = scores[action].item()
        lines.append(
            f"step={step} pos={obs.agent_pos} action={action} score={best:.4f}"
        )
        obs, done = env.step(action)
        step += 1
    status = "goal reached" if done else "step budget exhausted"
    lines.append(f"step={step} pos={obs.agent_pos} {status}")
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid JEPA harness demo")
    parser.add_argument("--image", type=Path, default=None,
                        help="save the final rendered frame to this path")
    parser.add_argument("--episodes", type=int, default=5,
                        help="evaluation episodes")
    args = parser.parse_args(argv)
    metrics, narration = run_demo(
        num_episodes=args.episodes, final_image_path=args.image
    )
    print(f"success_rate:        {metrics.success_rate:.2f}")
    print(f"mean_steps:          {metrics.mean_steps:.1f}")
    print(f"planning_efficiency: {metrics.planning_efficiency:.2f}")
    print("\nepisode narration:")
    for line in narration:
        print(f"  {line}")
    if args.image is not None:
        print(f"\nfinal frame saved to: {args.image}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
