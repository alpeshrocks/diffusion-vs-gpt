import math

import torch

from dvg.model import Transformer, diffusion_config, gpt_config
from dvg.objectives import ar_loss, ar_nll, diffusion_loss, diffusion_nll_bound, mask_levels


def uniform(causal: bool, vocab: int = 30) -> Transformer:
    """All-zero weights give uniform predictions, whose losses are known exactly."""
    make = gpt_config if causal else diffusion_config
    model = Transformer(make(vocab_size=vocab, block_size=16, n_layer=1, d_model=16, n_head=2))
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    return model.eval()


def test_mask_levels_cover_the_unit_interval_evenly() -> None:
    levels = mask_levels(8, torch.Generator().manual_seed(0))
    assert levels.min() > 0 and levels.max() <= 1
    gaps = levels.sort().values.diff()
    assert torch.allclose(gaps, torch.full_like(gaps, (1 - 1e-3) / 8), atol=1e-5)


def test_exact_losses_of_a_uniform_model() -> None:
    windows = torch.randint(0, 30, (4, 17))
    assert math.isclose(float(ar_loss(uniform(True), windows).detach()), math.log(30), rel_tol=1e-5)
    assert torch.allclose(ar_nll(uniform(True), windows), torch.full((4,), math.log(30)))
    bound = diffusion_nll_bound(uniform(False), windows, 5, torch.Generator().manual_seed(1))
    assert torch.allclose(bound, torch.full((4,), math.log(30)), atol=1e-5)


def test_diffusion_loss_is_unbiased_for_a_uniform_model() -> None:
    model, windows = uniform(False), torch.randint(0, 30, (64, 17))
    generator = torch.Generator().manual_seed(2)
    losses = [float(diffusion_loss(model, windows, generator).detach()) for _ in range(20)]
    assert abs(sum(losses) / len(losses) - math.log(30)) < 0.15


def test_diffusion_loss_ignores_the_last_token_and_trains() -> None:
    torch.manual_seed(0)
    model = Transformer(
        diffusion_config(vocab_size=30, block_size=16, n_layer=1, d_model=16, n_head=2)
    )
    windows = torch.randint(0, 30, (4, 17))
    changed = windows.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 30
    a = diffusion_loss(model, windows, torch.Generator().manual_seed(3))
    b = diffusion_loss(model, changed, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)
    a.backward()
    assert model.tok_emb.weight.grad is not None
