"""A tiny stand-in for the sibling repository: a small tokenizer and synthetic stories.

Nothing here touches the real data, so the suite runs in CI without the sibling.
"""

import random
from pathlib import Path

import pytest
import torch

from dvg.synth import generate_examples
from dvg.tokenizer import BPETokenizer
from dvg.toolcalls import example_text

NAMES = ("Lily", "Tom", "Mia", "Ben", "Sue", "Max", "Anna", "Sam")
ANIMALS = ("dog", "cat", "bird", "fish", "frog", "bear")
PLACES = ("park", "garden", "house", "forest", "lake", "school")
THINGS = ("ball", "box", "hat", "kite", "cake", "shell")
FEELINGS = ("happy", "sad", "proud", "sleepy", "brave")


def story(rng: random.Random) -> str:
    name, animal, place = rng.choice(NAMES), rng.choice(ANIMALS), rng.choice(PLACES)
    thing, feeling = rng.choice(THINGS), rng.choice(FEELINGS)
    return (
        f"Once upon a time, there was a {animal} named {name}. {name} liked to play in the "
        f"{place}. One day, {name} found a {thing}. {name} was very {feeling}. The end."
    )


def encode(tokenizer: BPETokenizer, stories: list[str]) -> torch.Tensor:
    end = tokenizer.special_id("<|endoftext|>")
    ids: list[int] = []
    for text in stories:
        ids.extend(tokenizer.encode(text))
        ids.append(end)
    return torch.tensor(ids)


@pytest.fixture(scope="session")
def sibling(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sibling")
    runs = root / "runs"
    runs.mkdir()
    rng = random.Random(0)
    tools = [example_text(e, True) for e in generate_examples(300, seed=5)]
    tokenizer = BPETokenizer.train([story(rng) for _ in range(300)] + tools, 420)
    tokenizer.save(runs / "tokenizer.json")
    train = encode(tokenizer, [story(rng) for _ in range(1500)])
    val = encode(tokenizer, [story(rng) for _ in range(1600)])
    assert val.numel() > 20_000 + 320 * 60
    torch.save({"key": "synthetic", "train": train, "val": val}, runs / "tokens.pt")
    return root


@pytest.fixture
def use_sibling(sibling: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DVG_SIBLING", str(sibling))
    return sibling
