import numpy as np
import pytest

from dvg.ngram import Trigram


@pytest.fixture
def model() -> Trigram:
    rng = np.random.default_rng(0)
    tokens = np.concatenate([np.tile([1, 2, 3, 4], 50), rng.integers(0, 12, 400)])
    return Trigram.fit(tokens, 12)


@pytest.mark.parametrize(("a", "b"), [(1, 2), (2, 3), (11, 0), (5, 5)])
def test_every_context_gives_a_distribution(model: Trigram, a: int, b: int) -> None:
    p = model.distribution(a, b)
    assert p.min() > 0
    assert abs(p.sum() - 1) < 1e-9


def test_seen_patterns_are_likely_and_nll_matches_prob(model: Trigram) -> None:
    assert model.distribution(1, 2)[3] > 0.5
    sequence = np.array([1, 2, 3, 4, 1])
    expected = -np.log(model.prob(sequence[:-2], sequence[1:-1], sequence[2:]))
    assert np.allclose(model.token_nll(sequence), expected)


def test_generation_is_seeded_and_ids_are_checked(model: Trigram) -> None:
    a = model.generate([1, 2], 10, np.random.default_rng(3))
    b = model.generate([1, 2], 10, np.random.default_rng(3))
    assert a == b and len(a) == 10 and all(0 <= t < 12 for t in a)
    with pytest.raises(ValueError, match="outside"):
        Trigram.fit(np.array([0, 1, 99]), 12)
