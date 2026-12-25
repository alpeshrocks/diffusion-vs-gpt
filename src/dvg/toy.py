"""A CPU check of why the diffusion model learns slowly at batch 16.

The stream is made of 30 random four-token "words" from a 60-token alphabet,
with no separators, so a perfect model needs log(30) / 4 = 0.85 nats per token
and a model that ignores context needs log(60) = 4.09. Three small models train
on identical windows: a GPT, the diffusion model with the 1/t weight of the
LLaDA loss, and the same diffusion model without the weight (plain masked
cross-entropy, as in MaskGIT). All are scored by the same measure as in the main
experiment: exact NLL for the GPT, the Monte Carlo bound for both diffusion models.
"""

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from dvg.data import sample_windows
from dvg.model import Transformer, diffusion_config, gpt_config
from dvg.objectives import ar_loss, ar_nll, diffusion_loss, diffusion_nll_bound

ALPHABET, WORDS, WORD_LENGTH, LENGTH = 60, 30, 4, 64
VARIANTS = ("gpt", "diffusion-weighted", "diffusion-unweighted")


def toy_stream(seed: int, held_out: bool = False) -> torch.Tensor:
    """The same vocabulary of words for a seed; the test stream draws a fresh word order."""
    words = torch.randint(
        0, ALPHABET, (WORDS, WORD_LENGTH), generator=torch.Generator().manual_seed(seed)
    )
    order = torch.Generator().manual_seed(seed * 1000 + 1 + int(held_out))
    return words[torch.randint(0, WORDS, (3000,), generator=order)].flatten()


def _unweighted(
    model: Transformer, window: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    tokens = window[:, :-1]
    levels = torch.rand(tokens.shape[0], 1, generator=generator)
    masked = torch.rand(tokens.shape, generator=generator) < levels
    logits = model(torch.where(masked, model.config.mask_id, tokens))
    return F.cross_entropy(logits[masked], tokens[masked])


def train_toy(variant: str, seed: int, steps: int) -> float:
    torch.manual_seed(seed)
    make = gpt_config if variant == "gpt" else diffusion_config
    model = Transformer(make(vocab_size=64, block_size=LENGTH, n_layer=2, d_model=64, n_head=2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.1)
    stream = toy_stream(seed)
    windows, masks = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        window = sample_windows(stream, 16, LENGTH + 1, windows)
        if variant == "gpt":
            loss = ar_loss(model, window)
        elif variant == "diffusion-weighted":
            loss = diffusion_loss(model, window, masks)
        else:
            loss = _unweighted(model, window, masks)
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    test = sample_windows(
        toy_stream(seed, held_out=True), 64, LENGTH + 1, torch.Generator().manual_seed(seed + 99)
    )
    if variant == "gpt":
        return float(ar_nll(model, test).mean())
    return float(diffusion_nll_bound(model, test, 16, torch.Generator().manual_seed(seed)).mean())


def run_toy(results: Path, seed: int, steps: tuple[int, ...] = (300, 1200)) -> Path:
    """Train every variant at one seed and write its rows; one file per seed."""
    torch.set_num_threads(4)
    rows = [
        {
            "variant": variant,
            "seed": seed,
            "steps": count,
            "nats_per_token": train_toy(variant, seed, count),
        }
        for count in steps
        for variant in VARIANTS
    ]
    payload = {
        "perfect_model": math.log(WORDS) / WORD_LENGTH,
        "context_free_model": math.log(ALPHABET),
        "rows": rows,
    }
    path = results / "toy" / f"seed-{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
