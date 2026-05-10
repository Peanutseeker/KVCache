from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class PythiaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    max_position_embeddings: int
    rotary_pct: float
    rotary_emb_base: int
    layer_norm_eps: float
    attention_dropout: float
    hidden_dropout: float
    hidden_act: str
    use_parallel_residual: bool
    use_cache: bool
    bos_token_id: int
    eos_token_id: int
    tie_word_embeddings: bool

    @classmethod
    def from_json(cls, path: str | Path) -> "PythiaConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PythiaConfig":
        return cls(
            vocab_size=data["vocab_size"],
            hidden_size=data["hidden_size"],
            intermediate_size=data["intermediate_size"],
            num_hidden_layers=data["num_hidden_layers"],
            num_attention_heads=data["num_attention_heads"],
            max_position_embeddings=data["max_position_embeddings"],
            rotary_pct=data["rotary_pct"],
            rotary_emb_base=data["rotary_emb_base"],
            layer_norm_eps=data["layer_norm_eps"],
            attention_dropout=data["attention_dropout"],
            hidden_dropout=data["hidden_dropout"],
            hidden_act=data["hidden_act"],
            use_parallel_residual=data["use_parallel_residual"],
            use_cache=data["use_cache"],
            bos_token_id=data["bos_token_id"],
            eos_token_id=data["eos_token_id"],
            tie_word_embeddings=data["tie_word_embeddings"],
        )

    @property
    def head_size(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def rotary_ndims(self) -> int:
        return int(self.head_size * self.rotary_pct)
