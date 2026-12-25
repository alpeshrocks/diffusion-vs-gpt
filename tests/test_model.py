import pytest
import torch

from dvg.model import ModelConfig, Transformer, diffusion_config, gpt_config


def test_parameter_counts_match_within_one_percent() -> None:
    gpt, diffusion = Transformer(gpt_config()), Transformer(diffusion_config())
    assert gpt.num_parameters() == 3_443_136  # the sibling repository's GPT
    gap = abs(diffusion.num_parameters() - gpt.num_parameters()) / gpt.num_parameters()
    assert gap < 0.01
    assert diffusion.num_parameters() - gpt.num_parameters() == 192  # one mask embedding row


def small(causal: bool) -> Transformer:
    torch.manual_seed(0)
    make = gpt_config if causal else diffusion_config
    return Transformer(make(vocab_size=50, block_size=16, n_layer=2, d_model=32, n_head=2)).eval()


def test_gpt_cannot_see_the_future() -> None:
    model = small(causal=True)
    x = torch.randint(0, 50, (1, 12))
    y = x.clone()
    y[0, 8] = (y[0, 8] + 1) % 50
    a, b = model(x), model(y)
    assert torch.allclose(a[0, :8], b[0, :8], atol=1e-6)
    assert not torch.allclose(a[0, 8:], b[0, 8:], atol=1e-6)


def test_diffusion_sees_both_directions() -> None:
    model = small(causal=False)
    x = torch.randint(0, 50, (1, 12))
    y = x.clone()
    y[0, 8] = (y[0, 8] + 1) % 50
    assert not torch.allclose(model(x)[0, :8], model(y)[0, :8], atol=1e-6)


def test_mask_token_is_never_predicted() -> None:
    model = small(causal=False)
    logits = model(torch.full((2, 5), model.config.mask_id))
    assert logits.shape == (2, 5, 51)
    assert torch.isneginf(logits[..., model.config.mask_id]).all()
    assert torch.isfinite(logits[..., :50]).all()


def test_passes_are_counted_and_length_is_checked() -> None:
    model = small(causal=True)
    model(torch.zeros(1, 4, dtype=torch.long))
    model(torch.zeros(3, 4, dtype=torch.long))
    assert model.passes == 2
    with pytest.raises(ValueError, match="exceeds"):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_config_round_trip_and_validation() -> None:
    config = diffusion_config(vocab_size=10)
    assert ModelConfig.from_dict({**config.to_dict(), "unknown": 1}) == config
    assert config.mask_id == 10 and config.rows == 11
    with pytest.raises(ValueError, match="no mask token"):
        _ = gpt_config().mask_id
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=10, n_head=3)


def test_last_only_matches_the_full_output() -> None:
    model = small(causal=True)
    x = torch.randint(0, 50, (3, 10))
    assert torch.allclose(model(x, last_only=True)[:, 0], model(x)[:, -1], atol=1e-5)
