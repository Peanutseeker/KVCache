from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from .cache import CachePolicy, HeadAdaptiveKVCachePolicy
from .config import PythiaConfig

PastKeyValue = tuple[torch.Tensor, ...]


@dataclass
class PythiaModelOutput:
    last_hidden_state: torch.Tensor
    past_key_values: Optional[tuple[PastKeyValue, ...]] = None


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    past_key_values: Optional[tuple[PastKeyValue, ...]] = None


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int, base: int):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2).float() / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(max_position_embeddings, inv_freq.device, torch.get_default_dtype())

    def _set_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len, x.device, x.dtype)
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype, device=x.device),
            self.sin_cached[:seq_len].to(dtype=x.dtype, device=x.device),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class PythiaAttention(nn.Module):
    def __init__(self, config: PythiaConfig):
        super().__init__()
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_size = config.head_size
        self.rotary_ndims = config.rotary_ndims
        self.norm_factor = self.head_size**-0.5
        self.query_key_value = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.attention_dropout = nn.Dropout(config.attention_dropout)
        self.rotary_emb = RotaryEmbedding(
            self.rotary_ndims,
            config.max_position_embeddings,
            config.rotary_emb_base,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        layer_past: Optional[PastKeyValue] = None,
        use_cache: bool = False,
        cache_policy: Optional[CachePolicy] = None,
        layer_idx: int = 0,
    ) -> tuple[torch.Tensor, Optional[PastKeyValue]]:
        batch_size, query_length, _ = hidden_states.shape
        has_layer_past = layer_past is not None
        past_len = layer_past[0].shape[-2] if has_layer_past else 0
        past_valid_mask = layer_past[2] if has_layer_past and len(layer_past) > 2 else None

        qkv = self.query_key_value(hidden_states)
        qkv = qkv.view(batch_size, query_length, self.num_attention_heads, 3 * self.head_size)
        query = qkv[..., : self.head_size].permute(0, 2, 1, 3)
        key = qkv[..., self.head_size : 2 * self.head_size].permute(0, 2, 1, 3)
        value = qkv[..., 2 * self.head_size :].permute(0, 2, 1, 3)

        query_rot = query[..., : self.rotary_ndims]
        query_pass = query[..., self.rotary_ndims :]
        key_rot = key[..., : self.rotary_ndims]
        key_pass = key[..., self.rotary_ndims :]

        if position_ids is None:
            position_ids = torch.arange(
                past_len,
                past_len + query_length,
                dtype=torch.long,
                device=hidden_states.device,
            ).unsqueeze(0)
        kv_seq_len = max(past_len + key.shape[-2], int(position_ids.max().item()) + 1)
        cos, sin = self.rotary_emb(value, seq_len=kv_seq_len)
        query, key = apply_rotary_pos_emb(query_rot, key_rot, cos, sin, position_ids)
        query = torch.cat((query, query_pass), dim=-1)
        key = torch.cat((key, key_pass), dim=-1)

        if has_layer_past:
            key = torch.cat((layer_past[0], key), dim=-2)
            value = torch.cat((layer_past[1], value), dim=-2)
        valid_mask = None
        if past_valid_mask is not None:
            current_mask = torch.ones(
                batch_size,
                self.num_attention_heads,
                query_length,
                dtype=torch.bool,
                device=hidden_states.device,
            )
            valid_mask = torch.cat((past_valid_mask, current_mask), dim=-1)

        if (
            isinstance(cache_policy, HeadAdaptiveKVCachePolicy)
            and query_length == 1
            and has_layer_past
        ):
            attn_output, attn_weights = self._grouped_head_adaptive_attn(
                query,
                key,
                value,
                cache_policy,
            )
        else:
            attn_output, attn_weights = self._attn(
                query,
                key,
                value,
                attention_mask,
                past_len,
                valid_mask=valid_mask,
            )
        attn_output = self._merge_heads(attn_output)
        attn_output = self.dense(attn_output)
        present = None
        if use_cache:
            present = (key, value)
            if cache_policy is not None:
                present = cache_policy.compress(layer_idx, key, value, attn_weights, valid_mask)
        return attn_output, present

    def _attn(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_len: int,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_heads, query_length, head_size = query.shape
        key_length = key.shape[-2]

        query = query.reshape(batch_size * num_heads, query_length, head_size)
        key_ = key.reshape(batch_size * num_heads, key_length, head_size)
        attn_scores = torch.zeros(
            batch_size * num_heads,
            query_length,
            key_length,
            dtype=query.dtype,
            device=query.device,
        )
        attn_scores = torch.baddbmm(
            attn_scores,
            query,
            key_.transpose(1, 2),
            beta=1.0,
            alpha=self.norm_factor,
        )
        attn_scores = attn_scores.view(batch_size, num_heads, query_length, key_length)

        query_positions = past_len + torch.arange(query_length, device=query.device)
        key_positions = torch.arange(key_length, device=query.device)
        causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        mask_value = torch.tensor(
            torch.finfo(attn_scores.dtype).min,
            dtype=attn_scores.dtype,
            device=attn_scores.device,
        )
        attn_scores = torch.where(causal_mask.view(1, 1, query_length, key_length), attn_scores, mask_value)

        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask[:, -key_length:]
                attention_mask = (1.0 - attention_mask[:, None, None, :].to(attn_scores.dtype)) * mask_value
            attn_scores = attn_scores + attention_mask

        if valid_mask is not None:
            attn_scores = torch.where(
                valid_mask[:, :, None, :],
                attn_scores,
                mask_value,
            )

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = attn_weights.to(value.dtype)
        attn_weights = self.attention_dropout(attn_weights)
        return torch.matmul(attn_weights, value), attn_weights

    def _grouped_head_adaptive_attn(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cache_policy: HeadAdaptiveKVCachePolicy,
    ) -> tuple[torch.Tensor, None]:
        outputs = torch.empty_like(query)
        seq_len = key.size(-2)
        for start, end, group_type, _budget in cache_policy.groups():
            if start >= end:
                continue
            indices = cache_policy.indices_for_group(group_type, seq_len, key.device)
            group_query = query[:, start:end, :, :]
            group_key = key[:, start:end, :, :].index_select(-2, indices)
            group_value = value[:, start:end, :, :].index_select(-2, indices)
            group_output, _ = self._attn(
                group_query,
                group_key,
                group_value,
                attention_mask=None,
                past_len=group_key.size(-2) - group_query.size(-2),
            )
            outputs[:, start:end, :, :] = group_output
        return outputs, None

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.permute(0, 2, 1, 3).contiguous()
        return tensor.view(tensor.size(0), tensor.size(1), self.hidden_size)


class PythiaMLP(nn.Module):
    def __init__(self, config: PythiaConfig):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dense_4h_to_h = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense_h_to_4h(hidden_states)
        hidden_states = F.gelu(hidden_states)
        return self.dense_4h_to_h(hidden_states)


class PythiaLayer(nn.Module):
    def __init__(self, config: PythiaConfig):
        super().__init__()
        self.use_parallel_residual = config.use_parallel_residual
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attention_dropout = nn.Dropout(config.hidden_dropout)
        self.post_mlp_dropout = nn.Dropout(config.hidden_dropout)
        self.attention = PythiaAttention(config)
        self.mlp = PythiaMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        layer_past: Optional[PastKeyValue] = None,
        use_cache: bool = False,
        cache_policy: Optional[CachePolicy] = None,
    ) -> tuple[torch.Tensor, Optional[PastKeyValue]]:
        attn_output, present = self.attention(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            layer_past=layer_past,
            use_cache=use_cache,
            cache_policy=cache_policy,
            layer_idx=layer_idx,
        )
        attn_output = self.post_attention_dropout(attn_output)

        if self.use_parallel_residual:
            mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
            mlp_output = self.post_mlp_dropout(mlp_output)
            hidden_states = hidden_states + attn_output + mlp_output
        else:
            hidden_states = hidden_states + attn_output
            mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
            hidden_states = hidden_states + self.post_mlp_dropout(mlp_output)

        return hidden_states, present


class PythiaModel(nn.Module):
    def __init__(self, config: PythiaConfig):
        super().__init__()
        self.config = config
        self.embed_in = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([PythiaLayer(config) for _ in range(config.num_hidden_layers)])
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[tuple[PastKeyValue, ...]] = None,
        use_cache: bool = False,
        cache_policy: Optional[CachePolicy] = None,
    ) -> PythiaModelOutput:
        hidden_states = self.embed_in(input_ids)
        presents = [] if use_cache else None

        if past_key_values is None:
            past_key_values = (None,) * len(self.layers)

        for layer_idx, (layer, layer_past) in enumerate(zip(self.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                layer_idx=layer_idx,
                attention_mask=attention_mask,
                position_ids=position_ids,
                layer_past=layer_past,
                use_cache=use_cache,
                cache_policy=cache_policy,
            )
            if use_cache:
                presents.append(present)

        hidden_states = self.final_layer_norm(hidden_states)
        return PythiaModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=tuple(presents) if use_cache else None,
        )


class PythiaForCausalLM(nn.Module):
    def __init__(self, config: PythiaConfig, cache_policy: Optional[CachePolicy] = None):
        super().__init__()
        self.config = config
        self.cache_policy = cache_policy
        self.gpt_neox = PythiaModel(config)
        self.embed_out = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        cache_policy: Optional[CachePolicy] = None,
    ) -> "PythiaForCausalLM":
        checkpoint_dir = Path(checkpoint_dir)
        config = PythiaConfig.from_json(checkpoint_dir / "config.json")
        model = cls(config, cache_policy=cache_policy)
        state_dict = load_file(str(checkpoint_dir / "model.safetensors"))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Failed to load checkpoint cleanly. missing={missing}, unexpected={unexpected}"
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device=device, dtype=dtype)
        model.eval()
        return model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[tuple[PastKeyValue, ...]] = None,
        use_cache: bool = False,
        **_: object,
    ) -> CausalLMOutput:
        outputs = self.gpt_neox(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_policy=self.cache_policy,
        )
        logits = self.embed_out(outputs.last_hidden_state)
        return CausalLMOutput(logits=logits, past_key_values=outputs.past_key_values)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        use_cache: bool = True,
        **_: object,
    ) -> torch.Tensor:
        if do_sample:
            raise NotImplementedError("Custom dense model currently supports greedy generation only.")

        generated = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        past_key_values = None
        for step in range(max_new_tokens):
            if use_cache and past_key_values is not None:
                model_input = generated[:, -1:]
                position_ids = torch.full(
                    (generated.shape[0], 1),
                    generated.shape[1] - 1,
                    dtype=torch.long,
                    device=generated.device,
                )
            else:
                model_input = generated
                position_ids = torch.arange(
                    generated.shape[1],
                    dtype=torch.long,
                    device=generated.device,
                ).unsqueeze(0)

            outputs = self(
                input_ids=model_input,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            past_key_values = outputs.past_key_values if use_cache else None
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token), dim=-1)
            attention_mask = torch.cat((attention_mask, torch.ones_like(next_token)), dim=-1)

        return generated
