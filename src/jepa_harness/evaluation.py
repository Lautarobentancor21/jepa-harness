"""Evaluation harness for the JEPA planner (odd/tasks/jepa-hybrid-harness.md T5).

Metrics follow the Agentic-JEPA reporting style: success rate, mean steps, and
planning efficiency (optimal path length / steps taken, 0 on failure).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Protocol, Tuple

import torch

Action = str


@dataclass
class Metrics:
    success_rate: float
    mean_steps: float
    planning_efficiency: float


class _Env(Protocol):
    width: int
    height: int

    def reset(self): ...
    def step(self, action: Action) -> Tuple[object, bool]: ...
    def is_free(self, pos: Tuple[int, int]) -> bool: ...
    def goal_observation(self): ...


class _Planner(Protocol):
    def plan_action(
        self, state_emb: torch.Tensor, goal_emb: torch.Tensor, candidate_actions: List[Action]
    ) -> Tuple[Action, dict]: ...


def shortest_path_length(
    env: _Env, start: Tuple[int, int], goal: Tuple[int, int]
) -> int:
    """BFS length of the shortest obstacle-free path; -1 if unreachable."""
    if start == goal:
        return 0
    visited = {start}
    queue = deque([(start, 0)])
    deltas = ((0, -1), (0, 1), (-1, 0), (1, 0))
    while queue:
        (x, y), dist = queue.popleft()
        for dx, dy in deltas:
            nxt = (x + dx, y + dy)
            if not (0 <= nxt[0] < env.width and 0 <= nxt[1] < env.height):
                continue
            if nxt in visited or not env.is_free(nxt):
                continue
            if nxt == goal:
                return dist + 1
            visited.add(nxt)
            queue.append((nxt, dist + 1))
    return -1


def evaluate_policy(
    model,
    planner: _Planner,
    env: _Env,
    state_encoder,
    goal_from_state: Callable[[object], Tuple[int, int]],
    num_episodes: int,
    max_steps: int,
    candidate_actions: Tuple[Action, ...] = ("up", "down", "left", "right"),
    session_log=None,
) -> Metrics:
    """Roll out the planner for num_episodes and aggregate metrics.

    When ``session_log`` (a ``SessionLog``) is provided, every planner decision
    is appended to it: "model-visible means logged" (adapted from the DeepSeek
    Harness architecture).
    """
    successes = 0
    steps_list: List[int] = []
    efficiencies: List[float] = []
    decision_index = 0
    for _ in range(num_episodes):
        obs = env.reset()
        goal_pos = goal_from_state(obs)
        optimal = shortest_path_length(env, obs.agent_pos, goal_pos)
        goal_emb = model.goal_embedding(state_encoder.encode_text(env.goal_observation().text))
        steps = 0
        done = False
        while not done and steps < max_steps:
            state_emb = state_encoder.encode_text(obs.text)
            action, scores = planner.plan_action(
                state_emb, goal_emb, list(candidate_actions)
            )
            if session_log is not None:
                session_log.append_decision(
                    step=decision_index,
                    observation=obs.text,
                    candidates=list(candidate_actions),
                    scores={a: float(s) for a, s in scores.items()},
                    chosen=action,
                )
                decision_index += 1
            obs, done = env.step(action)
            steps += 1
        if done:
            successes += 1
            steps_list.append(steps)
            efficiencies.append(optimal / steps if optimal > 0 else 0.0)
        else:
            efficiencies.append(0.0)
    total = num_episodes
    return Metrics(
        success_rate=successes / total if total else 0.0,
        mean_steps=sum(steps_list) / successes if successes else float("nan"),
        planning_efficiency=sum(efficiencies) / total if total else 0.0,
    )
