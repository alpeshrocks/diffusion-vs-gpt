"""Samplers for both models, with a count of network passes.

The GPT writes one token per pass, left to right. The diffusion sampler starts
from masks and, at each of `steps` passes, predicts every masked position and
keeps a share of those predictions. Which predictions it keeps is the `order`:

- `random`: a uniformly random subset. With temperature 1 this is the exact
  reverse process of the masked diffusion model.
- `confidence`: the predictions the model is surest of, the "low-confidence
  remasking" of the LLaDA paper.
- `left_to_right`: the leftmost masked positions, which turns the diffusion
  model into a left-to-right writer.
"""

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

from dvg.model import Transformer

Order = Literal["random", "confidence", "left_to_right"]
ORDERS: tuple[Order, ...] = ("random", "confidence", "left_to_right")


@dataclass
class Trace:
    """What a sampler did: passes used and, optionally, the reveal order."""

    passes: int = 0
    # For each pass, one list per row of (position, token) revealed in that pass.
    reveals: list[list[list[tuple[int, int]]]] = field(default_factory=list)


def _pick(logits: Tensor, temperature: float, generator: torch.Generator) -> Tensor:
    """Sample (or take the argmax at temperature 0) along the last axis."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.float().cpu() / temperature, dim=-1)
    flat = probs.reshape(-1, probs.shape[-1])
    picks = torch.multinomial(flat, 1, generator=generator).view(probs.shape[:-1])
    return picks.to(logits.device)


@torch.no_grad()
def gpt_generate(
    model: Transformer,
    prompt: Tensor,
    new_tokens: int,
    temperature: float,
    generator: torch.Generator,
) -> tuple[Tensor, Trace]:
    """Append `new_tokens` to every row of `prompt` `[B, P]`, one pass per token."""
    trace = Trace()
    tokens = prompt
    block = model.config.block_size
    for _ in range(new_tokens):
        logits = model(tokens[:, -block:], last_only=True)[:, -1, :]
        trace.passes += 1
        tokens = torch.cat((tokens, _pick(logits, temperature, generator)[:, None]), dim=1)
    return tokens[:, prompt.shape[1] :], trace


def reveal_counts(masked: int, steps: int) -> list[int]:
    """How many positions to reveal at each pass: as even as possible, front-loaded."""
    steps = max(1, min(steps, masked)) if masked else 1
    base, extra = divmod(masked, steps)
    return [base + (1 if index < extra else 0) for index in range(steps)]


@torch.no_grad()
def diffusion_fill(
    model: Transformer,
    tokens: Tensor,
    steps: int,
    order: Order,
    temperature: float,
    generator: torch.Generator,
    record: bool = False,
) -> tuple[Tensor, Trace]:
    """Replace every mask in `tokens` `[B, L]`, in at most `steps` passes.

    Rows may hold different numbers of masks; each row follows its own even
    schedule over the same number of passes.
    """
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    mask_id = model.config.mask_id
    tokens = tokens.clone()
    batch, length = tokens.shape
    start = (tokens == mask_id).sum(dim=1).tolist()
    total_passes = max(1, min(steps, max(start))) if max(start) else 0
    schedules = [reveal_counts(n, total_passes) for n in start]
    trace = Trace()
    positions = torch.arange(length, device=tokens.device)
    for step in range(total_passes):
        masked = tokens == mask_id
        logits = model(tokens)
        trace.passes += 1
        predicted = _pick(logits, temperature, generator)
        if order == "random":
            score = torch.rand(batch, length, generator=generator).to(tokens.device)
        elif order == "confidence":
            probs = torch.softmax(logits.float(), dim=-1)
            score = probs.gather(-1, predicted[..., None]).squeeze(-1)
        else:
            score = (length - positions).float().expand(batch, length)
        score = torch.where(masked, score, torch.full_like(score, float("-inf")))
        rank = score.argsort(dim=1, descending=True).argsort(dim=1)
        quota = torch.tensor(
            [schedule[step] if step < len(schedule) else 0 for schedule in schedules],
            device=tokens.device,
        )
        reveal = masked & (rank < quota[:, None])
        tokens = torch.where(reveal, predicted, tokens)
        if record:
            rows = []
            for row in range(batch):
                where = reveal[row].nonzero().flatten().tolist()
                rows.append([(p, int(tokens[row, p])) for p in where])
            trace.reveals.append(rows)
    return tokens, trace
