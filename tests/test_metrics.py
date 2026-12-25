from collections import Counter

import pytest

from dvg.metrics import bootstrap_mean, distinct, js_divergence, repetition, token_accuracy, wilson


def test_repetition_and_distinct() -> None:
    assert repetition([1, 2, 3, 4, 5, 6]) == 0.0
    assert repetition([1, 2, 3, 4, 1, 2, 3, 4]) == pytest.approx(1 - 4 / 5)
    assert repetition([1, 2]) == 0.0
    assert distinct([[1, 2, 1, 2]], 2) == pytest.approx(2 / 3)
    assert distinct([], 2) == 0.0


def test_js_divergence_bounds() -> None:
    assert js_divergence(Counter({1: 3, 2: 1}), Counter({1: 6, 2: 2})) == pytest.approx(0.0)
    assert js_divergence(Counter({1: 1}), Counter({2: 1})) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least one"):
        js_divergence(Counter(), Counter({1: 1}))


def test_accuracy_and_intervals() -> None:
    assert token_accuracy([1, 2, 3, 4], [1, 0, 3, 0]) == 0.5
    with pytest.raises(ValueError, match="same non-zero length"):
        token_accuracy([1], [1, 2])
    low, high = wilson(50, 100)
    assert low < 0.5 < high and high - low == pytest.approx(0.192, abs=0.01)
    assert wilson(0, 0) == (0.0, 1.0)
    low, high = bootstrap_mean([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
    assert 1.0 <= low <= 2.5 <= high <= 4.0
