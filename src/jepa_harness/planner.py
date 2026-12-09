"""k=1 latent planner (odd/tasks/jepa-hybrid-harness.md S3).

Scores every candidate action by cosine similarity between the world model's
predicted next-state embedding and the goal embedding, then picks the argmax.
Deeper lookahead is intentionally omitted: Agentic-JEPA measured that k-step
rollouts degrade (100% -> 40% at k=3) from compounding prediction error.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Tuple

import torch
import torch.nn.functional as F

Action = str


class _WorldModel(Protocol):
    def predict_next(
        self, state_emb: torch.Tensor, action_emb: torch.Tensor
    ) -> torch.Tensor: ...


class _ActionEncoder(Protocol):
    def encode_text(self, text: str) -> torch.Tensor: ...


class LatentPlanner:
    def __init__(
        self,
        world_model: _WorldModel,
        action_encoder: Optional[_ActionEncoder] = None,
    ) -> None:
        self.world_model = world_model
        self.action_encoder = action_encoder

    @torch.no_grad()
    def plan_action(
        self,
        state_emb: torch.Tensor,
        goal_emb: torch.Tensor,
        candidate_actions: List[Action],
    ) -> Tuple[Action, Dict[Action, torch.Tensor]]:
        """Return (best_action, {action: cosine score}) for k=1 planning."""
        if not candidate_actions:
            raise ValueError("candidate_actions must not be empty")
        scores: Dict[Action, torch.Tensor] = {}
        for action in candidate_actions:
            action_emb = self._encode_action(action, state_emb)
            predicted = self.world_model.predict_next(state_emb, action_emb)
            scores[action] = F.cosine_similarity(
                predicted.float(), goal_emb.float(), dim=0
            )
        best = max(candidate_actions, key=lambda a: scores[a].item())
        return best, scores

    def _encode_action(self, action: Action, state_emb: torch.Tensor) -> torch.Tensor:
        if self.action_encoder is None:
            return torch.zeros_like(state_emb)
        return self.action_encoder.encode_text(action)
