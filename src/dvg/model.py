"""One transformer for both models.

The block structure, RMSNorm, rotary embeddings, weight tying and initialisation
are copied from the owner's `gpt-from-scratch-toolcalling` repository so that the
GPT here is the same network as the one trained there. Two switches turn it into
the diffusion model and nothing else changes:

- `causal`: lower-triangular attention for the GPT, full attention for diffusion.
- `mask_token`: diffusion adds one input row for the `[MASK]` id. The output
  matrix is tied to the input embedding, so the mask also gets an output logit;
  the model never predicts it (its logit is set to minus infinity).

There is no time embedding. Following RADD and the LLaDA paper, the network does
not need the noise level, because the fraction of masks in the input already
reveals it.
"""

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192
    mlp_ratio: int = 4
    rope_base: float = 10_000.0
    causal: bool = True
    mask_token: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("rotary embeddings need an even head dimension")

    @property
    def rows(self) -> int:
        """Embedding rows: the tokenizer's vocabulary plus the mask, if any."""
        return self.vocab_size + int(self.mask_token)

    @property
    def mask_id(self) -> int:
        if not self.mask_token:
            raise ValueError("this model has no mask token")
        return self.vocab_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def gpt_config(**overrides: Any) -> ModelConfig:
    return ModelConfig(**{"causal": True, "mask_token": False, **overrides})


def diffusion_config(**overrides: Any) -> ModelConfig:
    return ModelConfig(**{"causal": False, "mask_token": True, **overrides})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).type_as(x) * self.weight


def rope_tables(head_dim: int, max_positions: int, base: float) -> tuple[Tensor, Tensor]:
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    inverse_frequency = 1.0 / (base**exponents)
    angles = torch.outer(torch.arange(max_positions, dtype=torch.float32), inverse_frequency)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2)


class SelfAttention(nn.Module):
    """Multi-head attention; `causal` is the only difference between the two models."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.causal = config.causal
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        cos, sin = rope_tables(self.head_dim, config.block_size, config.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.rope_cos: Tensor
        self.rope_sin: Tensor

    def forward(self, x: Tensor) -> Tensor:
        batch, steps, channels = x.shape
        q, k, v = (
            part.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
            for part in self.qkv(x).chunk(3, dim=-1)
        )
        cos, sin = self.rope_cos[:steps], self.rope_sin[:steps]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        projected: Tensor = self.proj(out.transpose(1, 2).reshape(batch, steps, channels))
        return projected


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.mlp_ratio * config.d_model
        self.fc = nn.Linear(config.d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.proj(F.gelu(self.fc(x)))
        return out


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = SelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        out: Tensor = x + self.mlp(self.norm2(x))
        return out


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.rows, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.rows, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(_init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.blocks:
            assert isinstance(block, Block)
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)
        self.passes = 0

    def num_parameters(self) -> int:
        """Unique parameters; the tied output matrix is counted once."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: Tensor, last_only: bool = False) -> Tensor:
        """Logits `[B, T, rows]` for ids `[B, T]`. Every call counts as one network pass.

        `last_only` returns `[B, 1, rows]` for the last position, which is all a
        left-to-right sampler needs; it skips the output layer everywhere else.
        """
        if idx.shape[1] > self.config.block_size:
            raise ValueError(f"sequence of {idx.shape[1]} exceeds {self.config.block_size}")
        self.passes += 1
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x)
        if last_only:
            x = x[:, -1:, :]
        logits: Tensor = self.lm_head(self.norm_f(x))
        if self.config.mask_token:
            logits[..., self.config.mask_id] = float("-inf")
        return logits


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
