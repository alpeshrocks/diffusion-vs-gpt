"""The two training losses and the likelihood measures that go with them.

The GPT loss is next-token cross-entropy, an exact negative log-likelihood.

The diffusion loss follows the masked diffusion papers (Sahoo et al. 2024, MDLM;
Shi et al. 2024, MD4; Ou et al. 2024, RADD) as used by Nie et al. 2025 (LLaDA):
draw a masking level t, mask every token independently with probability t, and
score the model only on the masked tokens, weighted by 1/t. Its expectation is
an upper bound on the negative log-likelihood, not the likelihood itself, so the
two numbers are never directly equal.
"""

import torch
from torch import Tensor
from torch.nn import functional as F

from dvg.model import Transformer

MASK_FLOOR = 1e-3


def ar_loss(model: Transformer, window: Tensor) -> Tensor:
    """Mean next-token cross-entropy over a window `[B, T + 1]`."""
    logits = model(window[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), window[:, 1:].reshape(-1))


def mask_levels(batch: int, generator: torch.Generator) -> Tensor:
    """Masking levels spread evenly over (0, 1] with one random offset.

    This is the low-discrepancy sampler of MDLM: it lowers the variance of the
    loss without changing its expectation.
    """
    offset = torch.rand(1, generator=generator)
    t = (offset + torch.arange(batch) / batch) % 1.0
    return (1.0 - MASK_FLOOR) * t + MASK_FLOOR


def diffusion_loss(model: Transformer, window: Tensor, generator: torch.Generator) -> Tensor:
    """Masked diffusion loss over the first `T` tokens of a window `[B, T + 1]`.

    The GPT and the diffusion model draw identical windows; the diffusion model
    simply does not use the last token, so both see the same `B * T` inputs.
    Random draws come from a CPU generator so that runs replay exactly.
    """
    tokens = window[:, :-1]
    batch, steps = tokens.shape
    levels = mask_levels(batch, generator)
    masked = torch.rand(batch, steps, generator=generator) < levels[:, None]
    masked = masked.to(tokens.device)
    noisy = torch.where(masked, model.config.mask_id, tokens)
    logits = model(noisy)
    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), tokens.reshape(-1), reduction="none"
    ).view(batch, steps)
    weight = masked.float() / levels.to(tokens.device)[:, None]
    return (nll * weight).sum() / (batch * steps)


@torch.no_grad()
def ar_nll(model: Transformer, windows: Tensor) -> Tensor:
    """Exact NLL in nats per token for each window `[N, T + 1]` (targets 1..T)."""
    logits = model(windows[:, :-1])
    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), windows[:, 1:].reshape(-1), reduction="none"
    )
    return nll.view(windows.shape[0], -1).mean(dim=1)


@torch.no_grad()
def diffusion_nll_bound(
    model: Transformer, windows: Tensor, samples: int, generator: torch.Generator
) -> Tensor:
    """Monte Carlo estimate of the diffusion bound, in nats per token, per window.

    Uses the lower-variance form from the LLaDA paper (its equation 6): mask a
    uniformly drawn number `l` of the `L` tokens and weight the masked
    cross-entropy by `L / l`. Draws of `l` are stratified across `samples`.
    The estimate is unbiased for the bound; the bound is at least the true NLL.
    """
    tokens = windows[:, :-1]
    count, length = tokens.shape
    total = torch.zeros(count)
    offset = torch.rand(1, generator=generator)
    for index in range(samples):
        fraction = ((offset + index / samples) % 1.0).item()
        masks = min(length, int(fraction * length) + 1)
        order = torch.rand(count, length, generator=generator).argsort(dim=1)
        masked = torch.zeros(count, length, dtype=torch.bool)
        masked.scatter_(1, order[:, :masks], True)
        masked = masked.to(tokens.device)
        noisy = torch.where(masked, model.config.mask_id, tokens)
        logits = model(noisy)
        nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), tokens.reshape(-1), reduction="none"
        ).view(count, length)
        total += ((nll * masked.float()).sum(dim=1) * (length / masks)).cpu()
    return total / samples / length
