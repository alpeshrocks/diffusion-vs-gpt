"""Token streams, training windows and the frozen evaluation set.

The tokens are the ones the sibling repository already encoded: a TinyStories
slice under its 4,096-token BPE tokenizer. They are read in place and never
copied into this repository. Tests use a small synthetic stream instead.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

SIBLING = Path(__file__).resolve().parents[3] / "gpt-from-scratch-toolcalling"

# The first 20,000 validation tokens are the development region: sampler
# settings were checked there. Every reported number uses windows after it.
DEV_TOKENS = 20_000


def sibling_dir() -> Path:
    return Path(os.environ.get("DVG_SIBLING", str(SIBLING)))


def tokens_path() -> Path:
    return sibling_dir() / "runs" / "tokens.pt"


def tokenizer_path() -> Path:
    return sibling_dir() / "runs" / "tokenizer.json"


@dataclass(frozen=True)
class Streams:
    train: Tensor
    val: Tensor


def load_streams(path: Path | None = None) -> Streams:
    payload = torch.load(path or tokens_path(), weights_only=True)
    return Streams(train=payload["train"].long(), val=payload["val"].long())


def sample_windows(stream: Tensor, batch: int, length: int, generator: torch.Generator) -> Tensor:
    """Random windows `[batch, length]` from one long stream."""
    high = stream.numel() - length
    starts = torch.randint(0, high + 1, (batch,), generator=generator)
    return stream[starts[:, None] + torch.arange(length)[None, :]]


def story_starts(stream: Tensor, end_id: int, lower: int, length: int) -> list[int]:
    """Positions just after an end-of-text token, at or after `lower`, with room for a window."""
    ends = (stream == end_id).nonzero().flatten() + 1
    return [int(p) for p in ends if lower <= int(p) <= stream.numel() - length]


def frozen_starts(stream: Tensor, end_id: int, count: int, length: int, seed: int) -> list[int]:
    """The test windows: story starts outside the development region, in a seeded order."""
    starts = story_starts(stream, end_id, DEV_TOKENS, length)
    order = torch.randperm(len(starts), generator=torch.Generator().manual_seed(seed)).tolist()
    return sorted(starts[i] for i in order[:count])


def dev_starts(stream: Tensor, end_id: int, count: int, length: int) -> list[int]:
    starts = [p for p in story_starts(stream, end_id, 0, length) if p + length <= DEV_TOKENS]
    return starts[:count]


def windows_at(stream: Tensor, starts: list[int], length: int) -> Tensor:
    index = torch.tensor(starts)[:, None] + torch.arange(length)[None, :]
    return stream[index]


def write_eval_set(path: Path, starts: list[int], length: int, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "window": length, "dev_tokens": DEV_TOKENS, "starts": starts}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def read_eval_set(path: Path) -> list[int]:
    starts: list[int] = json.loads(path.read_text(encoding="utf-8"))["starts"]
    return starts
