"""JEPA latent world model: predictor + EMA target pathway.

Architecture (odd/tasks/jepa-hybrid-harness.md S3, following Agentic-JEPA):

- Frozen observation encoders (e.g. Gemma 4) produce state/action embeddings.
- A state adapter and a (separate) action adapter project them into the model's
  latent space; Agentic-JEPA showed a shared encoder collapses.
- A small transformer predictor over the 2-token sequence [state; action] emits
  the predicted next-state embedding in latent space.
- A detached EMA copy of the state adapter supplies the regression target for
  the true next observation, preventing shortcut solutions.
- A VICReg-style variance term guards against representation collapse.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

# VICReg variance floor: per-dimension standard deviation the latent space is
# pushed to maintain, preventing collapse to a constant representation.
# Kept below 1.0: the adapter-projected latents settle near std ~0.6, and an
# absolute floor of 1.0 fights the MSE objective instead of guarding it.
VARIANCE_FLOOR = 0.5


class JEPAWorldModel(nn.Module):
    def __init__(self, dim: int, hidden: int, num_layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.hidden = hidden

        self.state_adapter = nn.Linear(dim, hidden)
        self.action_adapter = nn.Linear(dim, hidden)
        self.target_state_adapter = nn.Linear(dim, hidden)
        self._reset_target()

        # Learned slot embeddings distinguish the state token from the action
        # token: a bare transformer is permutation-equivariant without them.
        self.slot_embeddings = nn.Parameter(torch.randn(2, hidden) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=2 * hidden,
            batch_first=True,
            # Deterministic planning requires no dropout: in train mode the
            # default 0.1 dropout makes two identical forward passes diverge.
            dropout=0.0,
        )
        self.predictor = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def _reset_target(self) -> None:
        for p in self.target_state_adapter.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        """EMA update: target <- momentum * target + (1 - momentum) * source."""
        for target_p, source_p in zip(
            self.target_state_adapter.parameters(), self.state_adapter.parameters()
        ):
            target_p.mul_(momentum).add_(source_p.detach(), alpha=1.0 - momentum)

    def _adapt(self, obs_emb: torch.Tensor, adapter: nn.Linear) -> torch.Tensor:
        """(B, dim) -> (B, 1, hidden); also accepts a single (dim,) vector."""
        single = obs_emb.ndim == 1
        if single:
            obs_emb = obs_emb.unsqueeze(0)
        h = adapter(obs_emb).unsqueeze(1)
        return h, single

    def predict_next(
        self, state_emb: torch.Tensor, action_emb: torch.Tensor
    ) -> torch.Tensor:
        """Predict the next state's embedding in latent space.

        Args:
            state_emb: (dim,) or (B, dim) frozen-encoder state embedding.
            action_emb: same shape convention.

        Returns:
            (hidden,) or (B, hidden) predicted next-state embedding.
        """
        h_state, single = self._adapt(state_emb, self.state_adapter)
        h_action, _ = self._adapt(action_emb, self.action_adapter)
        tokens = torch.cat([h_state, h_action], dim=1) + self.slot_embeddings
        out = self.predictor(tokens)
        predicted = out[:, 0, :]
        return predicted[0] if single else predicted

    def loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
        variance_weight: float = 1.0,
    ) -> torch.Tensor:
        """Self-supervised JEPA loss over a batch of transitions.

        Targets come from the detached EMA state adapter (never from
        gradients), and a variance term keeps the latent space spread out.
        """
        predicted = self.predict_next(states, actions)
        with torch.no_grad():
            target = self.target_state_adapter(next_states)
            variance = F.relu(VARIANCE_FLOOR - predicted.detach().std(dim=0)).pow(2).mean()
        mse = F.mse_loss(predicted, target)
        return mse + variance_weight * variance

    @torch.no_grad()
    def goal_embedding(self, state_emb: torch.Tensor) -> torch.Tensor:
        """Latent-space embedding of a goal state, comparable with predictions."""
        goal, single = self._adapt(state_emb, self.target_state_adapter)
        goal = goal.squeeze(1)
        return goal[0] if single else goal
