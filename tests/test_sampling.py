import pytest
import torch

from dvg.model import Transformer, diffusion_config, gpt_config
from dvg.sampling import diffusion_fill, gpt_generate, reveal_counts


def model(causal: bool) -> Transformer:
    torch.manual_seed(0)
    make = gpt_config if causal else diffusion_config
    return Transformer(make(vocab_size=40, block_size=32, n_layer=1, d_model=16, n_head=2)).eval()


@pytest.mark.parametrize(("masked", "steps"), [(32, 32), (32, 5), (7, 16), (0, 4), (1, 1)])
def test_reveal_counts_cover_every_mask(masked: int, steps: int) -> None:
    counts = reveal_counts(masked, steps)
    assert sum(counts) == masked
    assert len(counts) <= max(1, steps)
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("order", ["random", "confidence", "left_to_right"])
def test_diffusion_fills_every_mask_and_keeps_the_rest(order: str) -> None:
    net = model(False)
    tokens = torch.randint(0, 40, (3, 20))
    tokens[:, 5:15] = net.config.mask_id
    filled, trace = diffusion_fill(net, tokens, 4, order, 1.0, torch.Generator().manual_seed(0))  # type: ignore[arg-type]
    assert not (filled == net.config.mask_id).any()
    assert torch.equal(filled[:, :5], tokens[:, :5]) and torch.equal(filled[:, 15:], tokens[:, 15:])
    assert trace.passes == 4


def test_left_to_right_reveals_in_position_order() -> None:
    net = model(False)
    tokens = torch.zeros(1, 12, dtype=torch.long)
    tokens[:, 2:10] = net.config.mask_id
    _, trace = diffusion_fill(net, tokens, 8, "left_to_right", 0.0, torch.Generator(), record=True)
    assert [step[0][0][0] for step in trace.reveals] == list(range(2, 10))


def test_rows_with_different_gaps_finish_together() -> None:
    net = model(False)
    tokens = torch.zeros(2, 12, dtype=torch.long)
    tokens[0, 1:3] = net.config.mask_id
    tokens[1, 1:9] = net.config.mask_id
    filled, trace = diffusion_fill(
        net, tokens, 8, "confidence", 0.0, torch.Generator(), record=True
    )
    assert trace.passes == 8 and not (filled == net.config.mask_id).any()
    assert sum(len(step[0]) for step in trace.reveals) == 2


def test_temperature_zero_is_deterministic_and_unknown_order_fails() -> None:
    net = model(False)
    tokens = torch.full((2, 10), net.config.mask_id)
    a, _ = diffusion_fill(net, tokens, 5, "confidence", 0.0, torch.Generator().manual_seed(1))
    b, _ = diffusion_fill(net, tokens, 5, "confidence", 0.0, torch.Generator().manual_seed(2))
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="unknown order"):
        diffusion_fill(net, tokens, 5, "sideways", 0.0, torch.Generator())  # type: ignore[arg-type]


def test_gpt_writes_one_token_per_pass() -> None:
    net = model(True)
    out, trace = gpt_generate(net, torch.zeros(2, 3, dtype=torch.long), 6, 1.0, torch.Generator())
    assert out.shape == (2, 6) and trace.passes == 6
    greedy_a, _ = gpt_generate(net, torch.ones(1, 3, dtype=torch.long), 4, 0.0, torch.Generator())
    greedy_b, _ = gpt_generate(net, torch.ones(1, 3, dtype=torch.long), 4, 0.0, torch.Generator())
    assert torch.equal(greedy_a, greedy_b)
