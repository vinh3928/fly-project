from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class NextStateWorldModel(nn.Module):
    """Predict latent_state(t+1) from latent_state(t) and action(t).

    Phase-7 starter: single-step MLP. Later phases can add multi-step Dreamer-style rollouts.
    """

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.latent_dim + self.action_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

    def _fit_action(self, action: torch.Tensor) -> torch.Tensor:
        """Pad/truncate action trailing dims so jump growth does not break rollouts."""
        need = int(self.action_dim)
        if action.shape[-1] == need:
            return action
        if action.shape[-1] > need:
            return action[..., :need]
        pad_shape = list(action.shape[:-1]) + [need - action.shape[-1]]
        pad = action.new_zeros(pad_shape)
        return torch.cat([action, pad], dim=-1)

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([latent, self._fit_action(action)], dim=-1))

    def rollout(
        self,
        latent: torch.Tensor,
        actions: torch.Tensor,
        *,
        horizon: int | None = None,
    ) -> torch.Tensor:
        """Multi-step latent rollout. ``actions`` is (..., H, action_dim) or (..., action_dim)."""
        if actions.dim() == latent.dim():
            actions = actions.unsqueeze(-2)
        steps = int(actions.shape[-2] if horizon is None else min(horizon, actions.shape[-2]))
        state = latent
        for t in range(steps):
            state = self.forward(state, actions[..., t, :])
        return state

    def prediction_loss(
        self, latent: torch.Tensor, action: torch.Tensor, next_latent: torch.Tensor
    ) -> torch.Tensor:
        predicted = self.forward(latent, action)
        return torch.mean((predicted - next_latent) ** 2)

    def load_compatible_state_dict(
        self, state: Mapping[str, Any] | dict[str, Any], *, strict: bool = True
    ) -> None:
        """Load a checkpoint, resizing the first linear layer when action_dim changed.

        Old 5-d action checkpoints (in_features = latent+5) pad with zeros into a
        6-d model so jump starts with no predicted effect until retrained.
        """
        payload = state["model"] if isinstance(state, dict) and "model" in state else state
        if not isinstance(payload, Mapping):
            self.load_state_dict(payload, strict=strict)  # type: ignore[arg-type]
            return
        adapted: dict[str, Any] = {str(k): v for k, v in payload.items()}
        key_w = "net.0.weight"
        key_b = "net.0.bias"
        if key_w in adapted and isinstance(adapted[key_w], torch.Tensor):
            src = adapted[key_w]
            dst = self.net[0].weight
            if src.shape != dst.shape:
                if src.shape[0] != dst.shape[0]:
                    raise RuntimeError(
                        f"world model hidden mismatch: ckpt {tuple(src.shape)} vs "
                        f"model {tuple(dst.shape)}"
                    )
                resized = dst.detach().clone().zero_()
                cols = min(int(src.shape[1]), int(dst.shape[1]))
                resized[:, :cols] = src[:, :cols]
                adapted[key_w] = resized
        if key_b in adapted and isinstance(adapted[key_b], torch.Tensor):
            src_b = adapted[key_b]
            dst_b = self.net[0].bias
            if src_b.shape != dst_b.shape:
                resized_b = dst_b.detach().clone().zero_()
                rows = min(int(src_b.shape[0]), int(dst_b.shape[0]))
                resized_b[:rows] = src_b[:rows]
                adapted[key_b] = resized_b
        self.load_state_dict(adapted, strict=strict)
