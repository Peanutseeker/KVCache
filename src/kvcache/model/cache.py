from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

PastKeyValue = tuple[torch.Tensor, torch.Tensor]


class CachePolicy(Protocol):
    def compress(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> PastKeyValue:
        ...


@dataclass
class StreamingLLMCachePolicy:
    """Keep attention sinks plus the most recent window."""

    num_sink: int = 4
    window_size: int = 256

    def compress(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> PastKeyValue:
        seq_len = key.size(-2)
        budget = self.num_sink + self.window_size
        if seq_len <= budget:
            return key, value

        sink_k = key[..., : self.num_sink, :]
        sink_v = value[..., : self.num_sink, :]
        recent_k = key[..., -self.window_size :, :]
        recent_v = value[..., -self.window_size :, :]
        return torch.cat((sink_k, recent_k), dim=-2), torch.cat((sink_v, recent_v), dim=-2)


@dataclass
class SnapKVCachePolicy:
    """Select important KV positions from attention scores."""

    max_capacity_prompt: int = 256
    observation_window: int = 16

    def compress(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> PastKeyValue:
        if attn_weights is None:
            return key, value
        return _attention_topk_compress(
            key=key,
            value=value,
            attn_weights=attn_weights,
            budget=self.max_capacity_prompt,
            observation_window=self.observation_window,
        )


@dataclass
class PyramidKVCachePolicy:
    """Use a larger KV budget in lower layers and a smaller one in upper layers."""

    num_layers: int
    max_budget: int = 512
    min_budget: int = 64
    observation_window: int = 16

    def compress(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
    ) -> PastKeyValue:
        if attn_weights is None:
            return key, value
        if self.num_layers <= 1:
            budget = self.max_budget
        else:
            budget = int(
                self.max_budget
                - (self.max_budget - self.min_budget) * layer_idx / (self.num_layers - 1)
            )
        return _attention_topk_compress(
            key=key,
            value=value,
            attn_weights=attn_weights,
            budget=budget,
            observation_window=self.observation_window,
        )


def _attention_topk_compress(
    key: torch.Tensor,
    value: torch.Tensor,
    attn_weights: torch.Tensor,
    budget: int,
    observation_window: int,
) -> PastKeyValue:
    seq_len = key.size(-2)
    if seq_len <= budget:
        return key, value

    obs = min(observation_window, attn_weights.size(-2))
    scores = attn_weights[..., -obs:, :seq_len].mean(dim=-2)
    keep_k = min(budget, scores.size(-1), seq_len)
    if keep_k <= 0:
        return key, value

    _, top_indices = scores.topk(keep_k, dim=-1, largest=True)
    top_indices = top_indices.sort(dim=-1)[0]
    idx = top_indices.unsqueeze(-1).expand(*top_indices.shape, key.size(-1))
    return key.gather(-2, idx), value.gather(-2, idx)
