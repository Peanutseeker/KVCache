from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

PastKeyValue = tuple[torch.Tensor, ...]


class CachePolicy(Protocol):
    def compress(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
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
        valid_mask: torch.Tensor | None = None,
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
        valid_mask: torch.Tensor | None = None,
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
        valid_mask: torch.Tensor | None = None,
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


@dataclass
class HeadAdaptiveKVCachePolicy:
    """
    Head-wise heterogeneous KV cache policy.

    Pythia-70M has 8 heads per layer. By default we split them into:
      - global heads: sink tokens + a larger recent window
      - local heads: recent-only medium window
      - tiny heads: recent-only small window

    We store a shared cache of sink + global_window tokens, then use grouped
    attention in decode so each head group attends to a different subset.
    """

    num_heads: int
    num_sink: int = 4
    global_window: int = 256
    local_window: int = 128
    tiny_window: int = 32
    global_heads: int = 2
    tiny_heads: int = 2

    def compress(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> PastKeyValue:
        seq_len = key.size(-2)
        budget = self.num_sink + self.global_window
        if seq_len <= budget:
            return key, value

        sink = min(self.num_sink, seq_len, budget)
        recent = max(0, budget - sink)
        sink_k = key[..., :sink, :]
        sink_v = value[..., :sink, :]
        recent_k = key[..., -recent:, :]
        recent_v = value[..., -recent:, :]
        return torch.cat((sink_k, recent_k), dim=-2), torch.cat((sink_v, recent_v), dim=-2)

    def groups(self) -> list[tuple[int, int, str, int]]:
        global_end = min(self.global_heads, self.num_heads)
        tiny_start = max(global_end, self.num_heads - self.tiny_heads)
        groups = []
        if global_end > 0:
            groups.append((0, global_end, "global", self.num_sink + self.global_window))
        if tiny_start > global_end:
            groups.append((global_end, tiny_start, "local", self.local_window))
        if tiny_start < self.num_heads:
            groups.append((tiny_start, self.num_heads, "tiny", self.tiny_window))
        return groups

    def indices_for_group(self, group_type: str, seq_len: int, device: torch.device) -> torch.Tensor:
        if group_type == "global":
            budget = min(self.num_sink + self.global_window, seq_len)
            sink = min(self.num_sink, seq_len, budget)
            recent = max(0, budget - sink)
            sink_idx = torch.arange(sink, dtype=torch.long, device=device)
            recent_start = max(sink, seq_len - recent)
            recent_idx = torch.arange(recent_start, seq_len, dtype=torch.long, device=device)
            indices = torch.cat((sink_idx, recent_idx), dim=0)
            return torch.unique_consecutive(indices)

        window = self.local_window if group_type == "local" else self.tiny_window
        keep = min(window, seq_len)
        return torch.arange(seq_len - keep, seq_len, dtype=torch.long, device=device)


@dataclass
class HybridKVCachePolicy:
    """
    Layer-wise StreamingLLM.

    This combines StreamingLLM's sink+recent cache layout with PyramidKV's
    layer-wise budget schedule. It avoids attention-score topk and per-head
    grouped kernels, making it a stable fusion baseline for small CPU tests.
    """

    num_layers: int
    num_sink: int = 4
    max_window: int = 256
    min_window: int = 64

    def compress(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_weights: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> PastKeyValue:
        seq_len = key.size(-2)
        window = self.window_for_layer(layer_idx)
        budget = self.num_sink + window
        if seq_len <= budget:
            return key, value

        sink = min(self.num_sink, seq_len, budget)
        recent = max(0, budget - sink)
        sink_k = key[..., :sink, :]
        sink_v = value[..., :sink, :]
        recent_k = key[..., -recent:, :]
        recent_v = value[..., -recent:, :]
        return torch.cat((sink_k, recent_k), dim=-2), torch.cat((sink_v, recent_v), dim=-2)

    def window_for_layer(self, layer_idx: int) -> int:
        if self.num_layers <= 1:
            return self.max_window
        return int(
            self.max_window
            - (self.max_window - self.min_window) * layer_idx / (self.num_layers - 1)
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
