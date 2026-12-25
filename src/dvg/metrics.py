"""Text measures and interval estimates used by the report."""

import math
import random
from collections import Counter
from collections.abc import Sequence


def ngrams(tokens: Sequence[int], n: int) -> list[tuple[int, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def repetition(tokens: Sequence[int], n: int = 4) -> float:
    """Share of n-grams in one sample that repeat an earlier one (Welleck et al. 2019)."""
    grams = ngrams(tokens, n)
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def distinct(samples: Sequence[Sequence[int]], n: int) -> float:
    """Unique n-grams over all n-grams, pooled across samples (Li et al. 2016)."""
    grams = [g for sample in samples for g in ngrams(sample, n)]
    return len(set(grams)) / len(grams) if grams else 0.0


def js_divergence(left: Counter[int], right: Counter[int]) -> float:
    """Jensen-Shannon divergence in bits between two count distributions."""
    total_left, total_right = sum(left.values()), sum(right.values())
    if not total_left or not total_right:
        raise ValueError("both distributions need at least one count")
    result = 0.0
    for key in set(left) | set(right):
        p = left.get(key, 0) / total_left
        q = right.get(key, 0) / total_right
        m = (p + q) / 2
        if p:
            result += 0.5 * p * math.log2(p / m)
        if q:
            result += 0.5 * q * math.log2(q / m)
    return result


def token_accuracy(predicted: Sequence[int], truth: Sequence[int]) -> float:
    if len(predicted) != len(truth) or not truth:
        raise ValueError("predicted and truth must have the same non-zero length")
    return sum(p == t for p, t in zip(predicted, truth, strict=True)) / len(truth)


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if trials == 0:
        return (0.0, 1.0)
    phat = successes / trials
    denom = 1 + z * z / trials
    centre = (phat + z * z / (2 * trials)) / denom
    half = z * math.sqrt(phat * (1 - phat) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean(
    groups: Sequence[Sequence[float]], draws: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for a mean over seeds, resampling seeds and then items within each.

    `groups` holds one list of per-item values per seed. Resampling both levels
    keeps seed-to-seed variation in the interval, which matters with 3 seeds.
    """
    rng = random.Random(seed)
    groups = [list(g) for g in groups if g]
    if not groups:
        raise ValueError("no values")
    means = []
    for _ in range(draws):
        picked = [groups[rng.randrange(len(groups))] for _ in groups]
        values = [v for g in picked for v in rng.choices(g, k=len(g))]
        means.append(sum(values) / len(values))
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("no values")
    return sum(values) / len(values)
