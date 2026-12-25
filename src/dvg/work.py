"""Run the whole experiment as a list of resumable items inside a time budget.

The machine's job queue serves one heavy job at a time, and every job waits
behind the others. So one queued job does as many items as fit in its budget,
in a fixed order, and the next job picks up where it stopped. Training items
resume from checkpoints; evaluation items resume per configuration.
Evaluation items join the list only once the frozen evaluation set exists;
the last item scores every output with the neutral trigram model.
"""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dvg.train import KINDS, Kind, RunSettings, run_paths, train

logger = logging.getLogger(__name__)

SEEDS = (0, 1, 2)
PRETRAIN_STEPS = 800
FINETUNE_STEPS = 250
# A single-seed check of whether the picture changes with the sibling's full
# training length. It runs only after every main item is finished.
LONG_STEPS = 2500
LONG_SEED = 0


@dataclass(frozen=True)
class Item:
    stage: str
    kind: Kind
    seed: int


def plan(results: Path) -> list[Item]:
    stages = ["pretrain", "finetune"]
    frozen = (results / "eval_set.json").exists()
    if frozen:
        stages.append("eval")
    items = [Item(stage, kind, seed) for stage in stages for seed in SEEDS for kind in KINDS]
    if frozen:
        items += [
            Item(stage, kind, LONG_SEED)
            for stage in ("pretrain-long", "eval-long")
            for kind in KINDS
        ]
    return items


def settings_for(stage: str, kind: Kind, seed: int, device: str, vocab: int) -> RunSettings:
    """Training settings; identical for both models except the loss they imply.

    `DVG_PROFILE=tiny` shrinks the model and the step counts so that the whole
    pipeline runs in seconds on a CPU in the tests.
    """
    tiny = os.environ.get("DVG_PROFILE") == "tiny"
    overrides: tuple[tuple[str, Any], ...] = (("vocab_size", vocab),)
    if tiny:
        overrides += (("n_layer", 1), ("d_model", 32), ("n_head", 2))
    batch = 4 if tiny else 16
    if stage in ("pretrain", "pretrain-long"):
        steps = (
            (4 if tiny else PRETRAIN_STEPS) if stage == "pretrain" else (6 if tiny else LONG_STEPS)
        )
        return RunSettings(kind, seed, steps=steps, batch_size=batch, device=device,
                           model_overrides=overrides)  # fmt: skip
    steps = 2 if tiny else FINETUNE_STEPS
    return RunSettings(
        kind,
        seed,
        steps=steps,
        batch_size=batch,
        learning_rate=1e-3,
        warmup_steps=20,
        eval_interval=125,
        checkpoint_interval=50,
        device=device,
        model_overrides=overrides,
    )


def is_done(item: Item, runs: Path, results: Path) -> bool:
    if item.stage in ("eval", "eval-long"):
        from dvg.evaluate import eval_done

        return eval_done(item.kind, item.seed, runs, results, long=item.stage == "eval-long")
    return run_paths(runs, results, item.stage, item.kind, item.seed).final.exists()


def run_item(item: Item, runs: Path, results: Path, device: str, seconds: float) -> bool:
    if item.stage in ("eval", "eval-long"):
        from dvg.evaluate import run_eval

        long = item.stage == "eval-long"
        return run_eval(item.kind, item.seed, runs, results, device, seconds, long=long)
    from dvg.data import DEV_TOKENS, load_streams, tokenizer_path
    from dvg.tokenizer import BPETokenizer
    from dvg.toolcalls import finetune_streams

    tokenizer = BPETokenizer.load(tokenizer_path())
    paths = run_paths(runs, results, item.stage, item.kind, item.seed)
    settings = settings_for(item.stage, item.kind, item.seed, device, len(tokenizer))
    if item.stage in ("pretrain", "pretrain-long"):
        streams = load_streams()
        val = streams.val[:DEV_TOKENS]
        return train(settings, streams.train, val, paths, max_seconds=seconds)
    train_stream, val_stream = finetune_streams(tokenizer)
    init = run_paths(runs, results, "pretrain", item.kind, item.seed).final
    return train(settings, train_stream, val_stream, paths, init_from=init, max_seconds=seconds)


def work(runs: Path, results: Path, device: str, budget: float) -> bool:
    """Do pending items until the budget is spent; return True when nothing is left."""
    started = time.time()
    for item in plan(results):
        if is_done(item, runs, results):
            continue
        left = budget - (time.time() - started)
        if left < 30:
            return False
        logger.info(
            "working on %s %s seed %d with %.0f s left", item.stage, item.kind, item.seed, left
        )
        if not run_item(item, runs, results, device, left):
            return False
    if not (results / "eval_set.json").exists():
        return False
    from dvg.score import run_scoring, scores_done

    if not scores_done(results):
        if budget - (time.time() - started) < 90:
            return False
        logger.info("scoring every output with the trigram model")
        run_scoring(results)
    return True
