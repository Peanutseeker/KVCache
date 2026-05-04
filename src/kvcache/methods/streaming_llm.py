"""
StreamingLLM — KV Cache 序列压缩方法。

核心思路：
  只保留 sink tokens（最初的几个 token）和 recent window 内的 KV，
  总保留数量 = num_sink + window_size。

论文: Efficient Streaming Language Models with Attention Sinks (Xiao et al., 2023)
https://arxiv.org/abs/2309.17453
"""

from typing import Tuple
import torch
import torch.nn as nn
from transformers import PreTrainedModel


class StreamingLLMWrapper(nn.Module):
    def __init__(self, model: PreTrainedModel, num_sink: int = 4, window_size: int = 256):
        super().__init__()
        self.model = model
        self.num_sink = num_sink
        self.window_size = window_size
        self._patch_attention()

    def _patch_attention(self):
        num_sink = self.num_sink
        window_size = self.window_size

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
                    if layer_past is not None:
                        layer_past = _trim_kv(layer_past, num_sink, window_size)
                    return orig_fwd(
                        hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        head_mask=head_mask,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                    )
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


def _trim_kv(
    layer_past: Tuple[torch.Tensor, torch.Tensor],
    num_sink: int,
    window_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, v = layer_past
    seq_len = k.size(-2)
    if seq_len <= num_sink + window_size:
        return layer_past
    return (
        torch.cat([k[..., :num_sink, :], k[..., -window_size:, :]], dim=-2),
        torch.cat([v[..., :num_sink, :], v[..., -window_size:, :]], dim=-2),
    )
