"""Hybrid grid world environment with text + image observations.

A deterministic 5x5-style grid world where the same state is observable as a
text description and as a rendered image. The JEPA harness trains on
transitions (state, action, next_state) collected by ``TrajectoryCollector``;
it is reward-free — reaching the goal only marks the episode as done.

See odd/tasks/jepa-hybrid-harness.md (T4, S1).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

import torch
from PIL import Image, ImageDraw

Action = str
Position = Tuple[int, int]

ACTIONS: Tuple[Action, ...] = ("up", "down", "left", "right")
DELTAS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
CELL_PX = 24
IMAGE_COLORS = {"empty": (250, 250, 250), "obstacle": (128, 128, 128),
                "agent": (220, 40, 40), "goal": (40, 180, 60)}


@dataclass
class HybridObservation:
    """One state, observable as text and (on demand) as an image."""

    agent_pos: Position
    goal_pos: Position
    obstacles: Tuple[Position, ...]
    text: str

    def __post_init__(self) -> None:
        if self.text == "":
            self.text = self._describe()

    def _describe(self) -> str:
        rows = [f"agent at {self.agent_pos[0]},{self.agent_pos[1]}",
                f"goal at {self.goal_pos[0]},{self.goal_pos[1]}"]
        if self.obstacles:
            cells = " ".join(f"{x},{y}" for x, y in sorted(self.obstacles))
            rows.append(f"obstacles at {cells}")
        return "; ".join(rows)


class Stepper(Protocol):
    """Minimal environment interface the collector needs."""

    def step(self, action: Action) -> Tuple[HybridObservation, bool]: ...


class HybridGridWorld:
    """Grid world with border walls, static obstacles, agent and goal."""

    def __init__(self, width: int = 5, height: int = 5, seed: Optional[int] = None,
                 num_obstacles: int = 3) -> None:
        self.width = width
        self.height = height
        self.num_obstacles = num_obstacles
        self._seed = seed
        self._state: Optional[HybridObservation] = None

    # -- setup ------------------------------------------------------------
    def reset(self) -> HybridObservation:
        # Rebuild the RNG from the stored seed on every reset so that resets
        # are reproducible (same env -> same layout, spec S4).
        self._rng = random.Random(self._seed)
        free: List[Position] = [
            (x, y) for x in range(self.width) for y in range(self.height)
        ]
        self._rng.shuffle(free)
        goal_pos = free[0]
        agent_pos = free[1]
        obstacles = tuple(free[2 : 2 + self.num_obstacles])
        self._state = HybridObservation(
            agent_pos=agent_pos,
            goal_pos=goal_pos,
            obstacles=obstacles,
            text="",
        )
        return self._state

    # -- dynamics ---------------------------------------------------------
    def step(self, action: Action) -> Tuple[HybridObservation, bool]:
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        if action not in DELTAS:
            raise ValueError(
                f"invalid action {action!r}; expected one of {', '.join(ACTIONS)}"
            )
        dx, dy = DELTAS[action]
        x, y = self._state.agent_pos
        target = (x + dx, y + dy)
        if self._in_bounds(target) and self.is_free(target):
            self._state = HybridObservation(
                agent_pos=target,
                goal_pos=self._state.goal_pos,
                obstacles=self._state.obstacles,
                text="",
            )
        done = self._state.agent_pos == self._state.goal_pos
        return self._state, done

    def action_toward_goal(self) -> Action:
        """Greedy action reducing Manhattan distance to the goal."""
        assert self._state is not None
        x, y = self._state.agent_pos
        gx, gy = self._state.goal_pos
        candidates: List[Action] = []
        if gx > x:
            candidates.append("right")
        if gx < x:
            candidates.append("left")
        if gy > y:
            candidates.append("down")
        if gy < y:
            candidates.append("up")
        for action in candidates:
            target = (x + DELTAS[action][0], y + DELTAS[action][1])
            if self._in_bounds(target) and self.is_free(target):
                return action
        # Blocked: fall back to any legal move.
        for action in ACTIONS:
            target = (x + DELTAS[action][0], y + DELTAS[action][1])
            if self._in_bounds(target) and self.is_free(target):
                return action
        return "up"

    def is_free(self, pos: Position) -> bool:
        return pos not in self._state.obstacles  # type: ignore[union-attr]

    def goal_observation(self) -> HybridObservation:
        """Observation as if the agent stood on the goal (used for goal embeddings)."""
        if self._state is None:
            raise RuntimeError("call reset() before goal_observation()")
        return HybridObservation(
            agent_pos=self._state.goal_pos,
            goal_pos=self._state.goal_pos,
            obstacles=self._state.obstacles,
            text="",
        )

    def _in_bounds(self, pos: Position) -> bool:
        return 0 <= pos[0] < self.width and 0 <= pos[1] < self.height

    # -- observations ------------------------------------------------------
    def render_image(self) -> Image.Image:
        if self._state is None:
            raise RuntimeError("call reset() before render_image()")
        image = Image.new(
            "RGB", (self.width * CELL_PX, self.height * CELL_PX), IMAGE_COLORS["empty"]
        )
        draw = ImageDraw.Draw(image)
        for x, y in self._state.obstacles:
            draw.rectangle([x * CELL_PX, y * CELL_PX,
                            (x + 1) * CELL_PX - 1, (y + 1) * CELL_PX - 1],
                           fill=IMAGE_COLORS["obstacle"])
        gx, gy = self._state.goal_pos
        draw.rectangle([gx * CELL_PX, gy * CELL_PX,
                        (gx + 1) * CELL_PX - 1, (gy + 1) * CELL_PX - 1],
                       fill=IMAGE_COLORS["goal"])
        ax, ay = self._state.agent_pos
        draw.rectangle([ax * CELL_PX, ay * CELL_PX,
                        (ax + 1) * CELL_PX - 1, (ay + 1) * CELL_PX - 1],
                       fill=IMAGE_COLORS["agent"])
        return image


class TrajectoryCollector:
    """Runs episodes and records (state, action, next_state) transitions.

    Successive states share object identity (transition i's next_state is
    transition i+1's state), mirroring how the same observation is reused.
    """

    def __init__(self, env: Stepper) -> None:
        self.env = env
        self.transitions: List[Tuple[HybridObservation, Action, HybridObservation]] = []

    def run_episode(self, max_steps: int = 50) -> bool:
        state = self.env.reset()
        for _ in range(max_steps):
            action = self.env.action_toward_goal()  # type: ignore[attr-defined]
            next_state, done = self.env.step(action)
            self.transitions.append((state, action, next_state))
            state = next_state
            if done:
                return True
        return False

    def to_training_batch(
        self, state_encoder, action_encoder
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode collected transitions into tensors for the JEPA trainer."""
        states = torch.stack(
            [state_encoder.encode_text(s.text) for s, _, _ in self.transitions]
        )
        actions = torch.stack(
            [action_encoder.encode_text(a) for _, a, _ in self.transitions]
        )
        next_states = torch.stack(
            [state_encoder.encode_text(n.text) for _, _, n in self.transitions]
        )
        return states, actions, next_states
