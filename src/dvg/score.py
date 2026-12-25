"""Neutral scoring: a trigram model fitted on the training tokens scores every output.

This runs after all model evaluations. It also produces the trigram model's own
continuations, a weak baseline that the networks should beat, and scores the
real held-out text as a reference point.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from dvg.data import load_streams, read_eval_set, tokenizer_path, windows_at
from dvg.evaluate import GAP, PROMPT, WINDOW, read_rows, sizes
from dvg.evaluate import write_rows as _write_rows
from dvg.ngram import Trigram
from dvg.tokenizer import BPETokenizer

SEAM_AFTER = 8
SEEDS = (0, 1, 2)


def scores_done(results: Path) -> bool:
    return (results / "raw" / "scores" / "done.json").exists()


def _seam(model: Trigram, window: list[int], fill: list[int]) -> float:
    """Mean trigram NLL over the gap plus the first tokens after it, with the fill in place."""
    lo, hi = GAP
    sequence = np.array(window[:lo] + fill + window[hi:], dtype=np.int64)
    nll = model.token_nll(sequence[lo - 2 : hi + SEAM_AFTER])
    return float(nll.mean())


def _tail(model: Trigram, prompt: list[int], tokens: list[int]) -> float:
    sequence = np.array(prompt[-2:] + tokens, dtype=np.int64)
    return float(model.token_nll(sequence).mean())


def run_scoring(results: Path) -> bool:
    streams = load_streams()
    vocab = len(BPETokenizer.load(tokenizer_path()))
    model = Trigram.fit(streams.train.numpy(), vocab)
    windows = windows_at(streams.val, read_eval_set(results / "eval_set.json"), WINDOW + 1)
    raw = results / "raw"
    out = raw / "scores"
    size = sizes()
    likelihood_n, infill_n, continue_n = (
        size.likelihood_windows,
        size.infill_windows,
        size.continue_prompts,
    )

    rows: list[dict[str, Any]] = []
    for i in range(likelihood_n):
        nll = model.token_nll(windows[i, 1:].numpy())
        rows.append({"window": i, "nll": float(nll.mean())})
    _write_rows(out / "likelihood-trigram.jsonl", rows)

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        generated = [
            {
                "window": i,
                "tokens": model.generate(windows[i, :PROMPT].tolist(), WINDOW - PROMPT, rng),
            }
            for i in range(continue_n)
        ]
        base = {"task": "continue", "kind": "trigram", "seed": seed, "config": "t1"}
        _write_rows(
            raw / "continue" / f"trigram-s{seed}-t1.jsonl", [{**base, **g} for g in generated]
        )

    reference = [windows[i, :WINDOW].tolist() for i in range(max(infill_n, continue_n))]
    lo, hi = GAP
    truth_infill = [
        {"window": i, "seam_nll": _seam(model, reference[i], reference[i][lo:hi])}
        for i in range(infill_n)
    ]
    other_infill = [
        {"window": i, "seam_nll": _seam(model, reference[i], reference[(i + 1) % infill_n][lo:hi])}
        for i in range(infill_n)
    ]
    _write_rows(out / "infill-reference-truth.jsonl", truth_infill)
    _write_rows(out / "infill-reference-other-story.jsonl", other_infill)
    truth_continue = [
        {"window": i, "ngram_nll": _tail(model, reference[i][:PROMPT], reference[i][PROMPT:])}
        for i in range(continue_n)
    ]
    _write_rows(out / "continue-reference-truth.jsonl", truth_continue)

    for path in sorted((raw / "infill").glob("*.jsonl")):
        scored = [
            {"window": r["window"], "seam_nll": _seam(model, reference[r["window"]], r["fill"])}
            for r in read_rows(path)
        ]
        _write_rows(out / f"infill-{path.stem}.jsonl", scored)
    for path in sorted((raw / "continue").glob("*.jsonl")):
        scored = [
            {
                "window": r["window"],
                "ngram_nll": _tail(model, reference[r["window"]][:PROMPT], r["tokens"]),
            }
            for r in read_rows(path)
        ]
        _write_rows(out / f"continue-{path.stem}.jsonl", scored)
    (out / "done.json").write_text(json.dumps({"trigram_discount": 0.75, "seam_after": SEAM_AFTER}))
    return True
