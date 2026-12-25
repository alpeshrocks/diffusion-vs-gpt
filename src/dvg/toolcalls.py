"""The structured task: complete a JSON tool call with a missing middle field.

Both pretrained models are fine-tuned for the same number of steps on the same
stream of synthetic calls, each with its own loss. A quarter of the training
calls are shown without their request, so a bare call is in-distribution.

Two test conditions, built from requests the fine-tuning data never contains:

- `value_gap`: the request is shown and the first argument's value is missing.
  The answer can be copied from the request, which sits before the gap.
- `name_gap`: the request is hidden and the tool name is missing. Only the
  argument names after the gap reveal which tool it is.
"""

import json
import random
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from dvg.synth import Example, generate_examples, generate_split
from dvg.tokenizer import BPETokenizer

Condition = Literal["value_gap", "name_gap"]
CONDITIONS: tuple[Condition, ...] = ("value_gap", "name_gap")
END = "<|endoftext|>"
REQUEST_SHOWN_RATE = 0.75
SPLIT_SEED = 0
TEST_POOL = 400
ITEMS_PER_CONDITION = 200


def serialize(example: Example) -> str:
    return json.dumps(
        {"name": example.call.name, "arguments": example.call.arguments},
        separators=(",", ":"),
        ensure_ascii=False,
    )


def example_text(example: Example, show_request: bool) -> str:
    return f"{example.request}\n{serialize(example)}" if show_request else serialize(example)


def encode_examples(
    tokenizer: BPETokenizer, examples: list[Example], rng: random.Random
) -> list[int]:
    end = tokenizer.special_id(END)
    ids: list[int] = []
    for example in examples:
        ids.extend(tokenizer.encode(example_text(example, rng.random() < REQUEST_SHOWN_RATE)))
        ids.append(end)
    return ids


def split() -> tuple[list[Example], list[Example]]:
    return generate_split(train_count=6000, test_count=TEST_POOL, seed=SPLIT_SEED)


def context_pool(test: list[Example]) -> list[Example]:
    """Calls used only as left context in test sequences; none shares a test request."""
    return generate_examples(400, seed=99, exclude_requests=frozenset(e.request for e in test))


def finetune_streams(tokenizer: BPETokenizer) -> tuple[Tensor, Tensor]:
    train, test = split()
    rng = random.Random(SPLIT_SEED)
    train_ids = encode_examples(tokenizer, train, rng)
    val_ids = encode_examples(tokenizer, context_pool(test), rng)
    return torch.tensor(train_ids), torch.tensor(val_ids)


@dataclass(frozen=True)
class GapItem:
    condition: Condition
    tool: str
    context: list[int]
    prefix: list[int]
    gap: list[int]
    suffix: list[int]
    gap_text: str
    next_char: str

    @property
    def sequence(self) -> list[int]:
        return self.context + self.prefix + self.gap + self.suffix


def _pieces(example: Example, condition: Condition) -> tuple[str, str, str]:
    call = serialize(example)
    if condition == "name_gap":
        head = '{"name":"'
        return head, example.call.name, call[len(head) + len(example.call.name) :]
    key, value = next(iter(example.call.arguments.items()))
    value_text = json.dumps(value) if not isinstance(value, str) else value
    marker = f'"arguments":{{"{key}":' + ('"' if isinstance(value, str) else "")
    cut = call.index(marker) + len(marker)
    head = f"{example.request}\n{call[:cut]}"
    return head, value_text, call[cut + len(value_text) :]


def build_items(
    tokenizer: BPETokenizer,
    condition: Condition,
    count: int = ITEMS_PER_CONDITION,
    length: int = 256,
) -> tuple[list[GapItem], int]:
    """Test items whose total length is exactly `length`; also return how many were skipped.

    An item is skipped when encoding its three pieces separately would not give
    the same tokens as encoding the whole text, since then the gap would not be
    a clean token span.
    """
    _, test = split()
    rng = random.Random(SPLIT_SEED + 1)
    stream = encode_examples(tokenizer, context_pool(test), rng)
    end = tokenizer.special_id(END)
    eligible = [e for e in test if condition == "name_gap" or len(e.call.arguments) >= 2]
    items: list[GapItem] = []
    skipped = 0
    for index, example in enumerate(eligible):
        if len(items) == count:
            break
        head, gap_text, tail = _pieces(example, condition)
        prefix, gap, suffix = (tokenizer.encode(t) for t in (head, gap_text, tail))
        if prefix + gap + suffix != tokenizer.encode(head + gap_text + tail):
            skipped += 1
            continue
        suffix = [*suffix, end]
        need = length - len(prefix) - len(gap) - len(suffix)
        # The left context ends exactly at a call boundary, as in training.
        boundaries = [i + 1 for i, token in enumerate(stream) if token == end and i + 1 >= need]
        stop = boundaries[(index * 37) % len(boundaries)]
        context = stream[stop - need : stop]
        items.append(
            GapItem(condition, example.call.name, context, prefix, gap, suffix, gap_text, tail[0])
        )
    return items, skipped
