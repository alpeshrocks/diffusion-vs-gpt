"""An interpolated Kneser-Ney trigram model: the neutral scorer and a weak baseline.

It is trained on the same training tokens as the two networks but shares no
weights or objective with either, so it can score both without favouring one.
It only sees two tokens of context, so it judges local fluency, not plot.
Counts are kept as sorted integer keys in NumPy arrays and looked up with
binary search, which keeps the memory small on a machine that is swapping.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]
DISCOUNT = 0.75


def _count(keys: Ints) -> tuple[Ints, Ints]:
    unique, counts = np.unique(keys, return_counts=True)
    return unique.astype(np.int64), counts.astype(np.int64)


def _lookup(keys: Ints, values: Ints, query: Ints) -> Ints:
    """Values for `query` keys, 0 where a key is absent."""
    if keys.size == 0:
        return np.zeros(query.shape, dtype=np.int64)
    index = np.clip(np.searchsorted(keys, query), 0, keys.size - 1)
    return np.where(keys[index] == query, values[index], 0)


@dataclass
class Trigram:
    vocab: int
    tri_keys: Ints
    tri_counts: Ints
    ctx2_keys: Ints  # (a, b) contexts
    ctx2_totals: Ints  # c(a, b, .)
    ctx2_types: Ints  # N1+(a, b, .)
    cont_keys: Ints  # (b, c) pairs
    cont_counts: Ints  # N1+(., b, c)
    mid_keys: Ints  # b
    mid_totals: Ints  # N1+(., b, .)
    mid_types: Ints  # N1+(b, .) among continuation pairs
    uni: Floats  # Kneser-Ney unigram distribution with add-one smoothing

    @classmethod
    def fit(cls, tokens: Ints, vocab: int) -> "Trigram":
        x = np.asarray(tokens, dtype=np.int64)
        if x.min() < 0 or x.max() >= vocab:
            raise ValueError("token id outside the vocabulary")
        v = np.int64(vocab)
        tri = (x[:-2] * v + x[1:-1]) * v + x[2:]
        tri_keys, tri_counts = _count(tri)
        ctx = tri_keys // v
        ctx2_keys, first = np.unique(ctx, return_index=True)
        ctx2_totals = np.add.reduceat(tri_counts, first)
        ctx2_types = np.diff(np.append(first, tri_keys.size))
        cont_keys, cont_counts = _count(tri_keys % (v * v))
        mid = cont_keys // v
        mid_keys, mid_first = np.unique(mid, return_index=True)
        mid_totals = np.add.reduceat(cont_counts, mid_first)
        mid_types = np.diff(np.append(mid_first, cont_keys.size))
        preceding = np.bincount((cont_keys % v).astype(np.int64), minlength=vocab)
        uni = (preceding + 1.0) / (preceding.sum() + vocab)
        return cls(
            vocab, tri_keys, tri_counts, ctx2_keys.astype(np.int64), ctx2_totals,
            ctx2_types.astype(np.int64), cont_keys, cont_counts, mid_keys.astype(np.int64),
            mid_totals, mid_types.astype(np.int64), uni,
        )  # fmt: skip

    def prob(self, a: Ints, b: Ints, c: Ints) -> Floats:
        """P(c | a, b) for aligned arrays of ids."""
        v = np.int64(self.vocab)
        a, b, c = (np.asarray(t, dtype=np.int64) for t in (a, b, c))
        p1 = self.uni[c]
        mid_total = _lookup(self.mid_keys, self.mid_totals, b)
        mid_types = _lookup(self.mid_keys, self.mid_types, b)
        cont = _lookup(self.cont_keys, self.cont_counts, b * v + c)
        safe = np.maximum(mid_total, 1)
        p2 = np.where(
            mid_total > 0,
            np.maximum(cont - DISCOUNT, 0) / safe + DISCOUNT * mid_types / safe * p1,
            p1,
        )
        total = _lookup(self.ctx2_keys, self.ctx2_totals, a * v + b)
        types = _lookup(self.ctx2_keys, self.ctx2_types, a * v + b)
        count = _lookup(self.tri_keys, self.tri_counts, (a * v + b) * v + c)
        safe = np.maximum(total, 1)
        p3 = np.where(
            total > 0, np.maximum(count - DISCOUNT, 0) / safe + DISCOUNT * types / safe * p2, p2
        )
        return np.asarray(p3, dtype=np.float64)

    def token_nll(self, tokens: Ints) -> Floats:
        """NLL in nats of tokens 2.. of a sequence, each given the two before it."""
        x = np.asarray(tokens, dtype=np.int64)
        return np.asarray(-np.log(self.prob(x[:-2], x[1:-1], x[2:])), dtype=np.float64)

    def distribution(self, a: int, b: int) -> Floats:
        """The full next-token distribution after `(a, b)`."""
        everything = np.arange(self.vocab, dtype=np.int64)
        return self.prob(np.full(self.vocab, a), np.full(self.vocab, b), everything)

    def generate(self, prompt: list[int], count: int, rng: np.random.Generator) -> list[int]:
        out = list(prompt)
        for _ in range(count):
            p = self.distribution(out[-2], out[-1])
            out.append(int(rng.choice(self.vocab, p=p / p.sum())))
        return out[len(prompt) :]
