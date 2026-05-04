"""
SnapKV — 基于 attention score 的 KV Cache 压缩方法。

核心思路：
  在 prefill 阶段，用最后 observation_window 个 query 对所有 key 打分，
  选出每个 head 中 attention 最高的 top-k 个位置的 KV 保留下来。
  decode 阶段新产生的 KV 照常追加（不压缩）。

论文: SnapKV: LLM Knows What You are Looking for Before Generation (Li et al., 2024)
https://arxiv.org/abs/2404.14469
"""

from typing import Tuple
import torch
import torch.nn as nn
from transformers import PreTrainedModel


class SnapKVWrapper(nn.Module):
    def __init__(self, model: PreTrainedModel, max_capacity_prompt: int = 256, observation_window: int = 16):
        super().__init__()
        self.model = model
        self.max_capacity = max_capacity_prompt
        self.obs_window = observation_window
        self._patch_attention()

    def _patch_attention(self):
        max_capacity = self.max_capacity
        obs_window = self.obs_window

        for layer in self.model.gpt_neox.layers:
            attn = layer.attention
            orig_forward = attn.forward

            def make_patched(orig_fwd):
                def patched_forward(
                    hidden_states,
                    attention_mask=None,
                    position_ids=None,
                    head_mask=None,
                    layer_past=None,
                    use_cache=False,
                    output_attentions=False,
                    **kwargs,
                ):
                    # 强制获取 attention weights 用于打分
                    outputs = orig_fwd(
                        hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        head_mask=head_mask,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        output_attentions=True,
                    )
                    # transformers 4.36: outputs = (attn_out, present, attn_weights)
                    # present = (key, value) if use_cache else None
                    attn_out = outputs[0]
                    present_kv = outputs[1]
                    attn_weights = outputs[2]  # (batch, heads, q_len, k_len)

                    if use_cache and present_kv is not None:
                        present_kv = _snapkv_compress(present_kv, attn_weights, max_capacity, obs_window)

                    if output_attentions:
                        return (attn_out, present_kv, attn_weights)
                    return (attn_out, present_kv)

                return patched_forward

            attn.forward = make_patched(orig_forward)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def _snapkv_compress(
    present_kv: Tuple[torch.Tensor, torch.Tensor],
    attn_weights: torch.Tensor,
    max_capacity: int,
    obs_window: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, v = present_kv
    seq_len = k.size(-2)
    if seq_len <= max_capacity:
        return present_kv

    obs = min(obs_window, attn_weights.size(-2))
    scores = attn_weights[..., -obs:, :seq_len].mean(dim=-2)  # (batch, heads, k_len)

    keep_k = min(max_capacity, scores.size(-1))
    if keep_k <= 0:
        return present_kv

    _, top_indices = scores.topk(keep_k, dim=-1, largest=True)
    top_indices = top_indices.sort(dim=-1)[0]

    idx = top_indices.unsqueeze(-1).expand(*top_indices.shape, k.size(-1))
    return k.gather(-2, idx), v.gather(-2, idx)
