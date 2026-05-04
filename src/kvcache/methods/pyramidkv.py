"""
PyramidKV — 分层动态 KV Cache 压缩方法。

核心思路：
  底层（靠近输入的层）对长期依赖贡献更大，应分配更多 KV budget；
  高层（靠近输出的层）更关注局部信息，可分配更少 KV budget。
  按"金字塔"形状线性递减：
      budget_l = max_budget - (max_budget - min_budget) * l / (L - 1)

论文: PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling (Cai et al., 2024)
https://arxiv.org/abs/2406.02069
"""

from typing import Tuple
import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb


class PyramidKVWrapper(nn.Module):
    def __init__(self, model: PreTrainedModel, max_budget: int = 512, min_budget: int = 64, observation_window: int = 16):
        super().__init__()
        self.model = model
        self.max_budget = max_budget
        self.min_budget = min_budget
        self.obs_window = observation_window
        self._patch_attention()

    def _patch_attention(self):
        layers = self.model.gpt_neox.layers
        num_layers = len(layers)
        max_budget = self.max_budget
        min_budget = self.min_budget
        obs_window = self.obs_window

        for layer_idx, layer in enumerate(layers):
            budget = max_budget if num_layers == 1 else int(
                max_budget - (max_budget - min_budget) * layer_idx / (num_layers - 1)
            )

            attn = layer.attention
            def make_patched(attn_module, layer_budget):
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
                    outputs = _gpt_neox_attention_forward(
                        attn_module,
                        hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        head_mask=head_mask,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        output_attentions=True,
                    )
                    attn_out = outputs[0]
                    present_kv = outputs[1]
                    attn_weights = outputs[2]

                    if use_cache and present_kv is not None:
                        present_kv = _pyramid_compress(present_kv, attn_weights, layer_budget, obs_window)

                    if output_attentions:
                        return (attn_out, present_kv, attn_weights)
                    return (attn_out, present_kv)

                return patched_forward

            attn.forward = make_patched(attn, budget)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def _gpt_neox_attention_forward(
    attn,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    head_mask: torch.Tensor | None = None,
    layer_past: Tuple[torch.Tensor, torch.Tensor] | None = None,
    use_cache: bool = False,
    output_attentions: bool = False,
):
    """GPT-NeoX attention with RoPE sized for absolute generation positions."""
    has_layer_past = layer_past is not None

    qkv = attn.query_key_value(hidden_states)
    new_qkv_shape = qkv.size()[:-1] + (attn.num_attention_heads, 3 * attn.head_size)
    qkv = qkv.view(*new_qkv_shape)

    query = qkv[..., : attn.head_size].permute(0, 2, 1, 3)
    key = qkv[..., attn.head_size : 2 * attn.head_size].permute(0, 2, 1, 3)
    value = qkv[..., 2 * attn.head_size :].permute(0, 2, 1, 3)

    query_rot = query[..., : attn.rotary_ndims]
    query_pass = query[..., attn.rotary_ndims :]
    key_rot = key[..., : attn.rotary_ndims]
    key_pass = key[..., attn.rotary_ndims :]

    if position_ids is None:
        past_len = layer_past[0].shape[-2] if has_layer_past else 0
        position_ids = torch.arange(
            past_len,
            past_len + hidden_states.shape[1],
            dtype=torch.long,
            device=hidden_states.device,
        ).unsqueeze(0)

    seq_len = key.shape[-2]
    if has_layer_past:
        seq_len += layer_past[0].shape[-2]
    if position_ids is not None and position_ids.numel() > 0:
        seq_len = max(seq_len, int(position_ids.max().item()) + 1)

    cos, sin = attn.rotary_emb(value, seq_len=seq_len)
    query, key = apply_rotary_pos_emb(query_rot, key_rot, cos, sin, position_ids)
    query = torch.cat((query, query_pass), dim=-1)
    key = torch.cat((key, key_pass), dim=-1)

    if has_layer_past:
        past_key = layer_past[0]
        past_value = layer_past[1]
        key = torch.cat((past_key, key), dim=-2)
        value = torch.cat((past_value, value), dim=-2)
    present = (key, value) if use_cache else None

    attention_mask = _align_attention_mask(attention_mask, key.size(-2))
    attn_output, attn_weights = attn._attn(query, key, value, attention_mask, head_mask)

    attn_output = attn._merge_heads(attn_output, attn.num_attention_heads, attn.head_size)
    attn_output = attn.dense(attn_output)

    outputs = (attn_output, present)
    if output_attentions:
        outputs += (attn_weights,)
    return outputs


def _align_attention_mask(
    attention_mask: torch.Tensor | None,
    key_len: int,
) -> torch.Tensor | None:
    if attention_mask is None or attention_mask.size(-1) == key_len:
        return attention_mask

    mask_len = attention_mask.size(-1)
    if mask_len > key_len:
        return attention_mask[..., -key_len:]

    pad_shape = attention_mask.shape[:-1] + (key_len - mask_len,)
    pad = torch.zeros(pad_shape, dtype=attention_mask.dtype, device=attention_mask.device)
    return torch.cat((pad, attention_mask), dim=-1)


def _pyramid_compress(
    present_kv: Tuple[torch.Tensor, torch.Tensor],
    attn_weights: torch.Tensor,
    budget: int,
    obs_window: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, v = present_kv
    seq_len = k.size(-2)
    if seq_len <= budget:
        return present_kv

    obs = min(obs_window, attn_weights.size(-2))
    scores = attn_weights[..., -obs:, :seq_len].mean(dim=-2)

    keep_k = min(budget, scores.size(-1))
    if keep_k <= 0:
        return present_kv

    _, top_indices = scores.topk(keep_k, dim=-1, largest=True)
    top_indices = top_indices.sort(dim=-1)[0]

    idx = top_indices.unsqueeze(-1).expand(*top_indices.shape, k.size(-1))
    return k.gather(-2, idx), v.gather(-2, idx)
