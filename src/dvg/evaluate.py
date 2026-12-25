"""Evaluation jobs. Each configuration writes one raw file; a finished file is never redone.

Every number in the report is computed from these raw files by `dvg report`,
which needs no model. All windows come from the frozen evaluation set: story
starts in the validation split after its first 20,000 tokens.
"""

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from dvg.data import frozen_starts, load_streams, read_eval_set, tokenizer_path, windows_at
from dvg.data import write_eval_set as _write_eval_set
from dvg.model import Transformer
from dvg.objectives import ar_nll, diffusion_nll_bound
from dvg.sampling import ORDERS, Order, diffusion_fill, gpt_generate
from dvg.tokenizer import BPETokenizer
from dvg.toolcalls import CONDITIONS, GapItem, build_items
from dvg.train import THREADS, Kind, load_model, run_paths

logger = logging.getLogger(__name__)

EVAL_SEED = 2026
WINDOW = 256
FROZEN = 300
GAP = (128, 160)
RERANK_SUFFIX = 32
CANDIDATES = 4
PROMPT = 128
TRAJECTORY_ROWS = 3


@dataclass(frozen=True)
class Sizes:
    likelihood_windows: int = 128
    likelihood_samples: int = 32
    infill_windows: int = 200
    continue_prompts: int = 64
    tool_items: int = 200


def sizes() -> Sizes:
    """Evaluation sizes. `DVG_PROFILE=tiny` shrinks them so the tests run in seconds."""
    if os.environ.get("DVG_PROFILE") == "tiny":
        return Sizes(12, 4, 16, 8, 24)
    return Sizes()


DIFFUSION_STEPS = (16, 32, 64, 128)
INFILL_STEPS = (4, 8, 16)
TOOL_NAMES_COUNT = 12
CONFIG_RESERVE = 150.0


def freeze_eval_set(results: Path) -> Path:
    streams = load_streams()
    end = BPETokenizer.load(tokenizer_path()).special_id("<|endoftext|>")
    starts = frozen_starts(streams.val, end, FROZEN, WINDOW + 1, EVAL_SEED)
    path = results / "eval_set.json"
    _write_eval_set(path, starts, WINDOW + 1, EVAL_SEED)
    return path


def raw_path(results: Path, task: str, kind: str, seed: int, config: str) -> Path:
    return results / "raw" / task / f"{kind}-s{seed}-{config.replace('/', '-')}.jsonl"


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    partial.replace(path)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _configs(kind: Kind, seed: int, long: bool = False) -> list[tuple[str, str]]:
    """(task, config) pairs for one trained model, in the order they run.

    `long` is the single-seed check with 2,500 training steps: it repeats the
    story measures with the main settings of each sampler, without the tool task.
    """
    if long:
        if kind == "gpt":
            return [("likelihood", "exact"), ("infill", "prefix-greedy"),
                    ("infill", "suffix-rerank"), ("continue", "t1")]  # fmt: skip
        return [("likelihood", "bound"), ("infill", "confidence-32"),
                ("continue", "random-t1-128"), ("continue", "confidence-t1-128")]  # fmt: skip
    if kind == "gpt":
        items = [("likelihood", "exact"), ("infill", "prefix-greedy"), ("infill", "suffix-rerank")]
        items.append(("continue", "t1"))
        for condition in CONDITIONS:
            items += [("toolcall", f"{condition}/prefix-greedy")]
            items += [("toolcall", f"{condition}/suffix-rerank")]
        items.append(("toolcall", "name_gap/all-names"))
    else:
        items = [("likelihood", "bound")]
        items += [("infill", f"{order}-32") for order in ORDERS]
        items += [("infill", f"confidence-{steps}") for steps in INFILL_STEPS]
        items += [("continue", f"random-t1-{steps}") for steps in DIFFUSION_STEPS]
        items += [("continue", "confidence-t1-128"), ("continue", "left_to_right-t1-128")]
        for condition in CONDITIONS:
            items += [
                ("toolcall", f"{condition}/{name}") for name in ("confidence", "random", "one-pass")
            ]
    if seed == 0:
        items.append(("samples", "trajectories"))
    return items


def label(kind: Kind, long: bool) -> str:
    """The name rows and files carry: `gpt`, or `gpt-long` for the 2,500-step check."""
    return f"{kind}-long" if long else kind


def eval_done(kind: Kind, seed: int, runs: Path, results: Path, long: bool = False) -> bool:
    name = label(kind, long)
    return all(raw_path(results, t, name, seed, c).exists() for t, c in _configs(kind, seed, long))


class Context:
    """Everything a configuration needs, loaded once per job."""

    def __init__(
        self, kind: Kind, seed: int, runs: Path, results: Path, device: str, long: bool = False
    ) -> None:
        self.kind, self.seed, self.device = kind, seed, device
        self.pretrain = "pretrain-long" if long else "pretrain"
        self.tokenizer = BPETokenizer.load(tokenizer_path())
        self.end = self.tokenizer.special_id("<|endoftext|>")
        streams = load_streams()
        self.windows = windows_at(streams.val, read_eval_set(results / "eval_set.json"), WINDOW + 1)
        self.runs, self.results = runs, results
        self._models: dict[str, Transformer] = {}

    def model(self, stage: str) -> Transformer:
        if stage not in self._models:
            path = run_paths(self.runs, self.results, stage, self.kind, self.seed).final
            self._models[stage] = load_model(path, self.device)
        return self._models[stage]

    def generator(self, salt: int) -> torch.Generator:
        return torch.Generator().manual_seed(EVAL_SEED * 1000 + self.seed * 100 + salt)


def run_eval(
    kind: Kind,
    seed: int,
    runs: Path,
    results: Path,
    device: str,
    seconds: float,
    long: bool = False,
) -> bool:
    torch.set_num_threads(THREADS)
    started = time.time()
    ctx: Context | None = None
    name = label(kind, long)
    for task, config in _configs(kind, seed, long):
        path = raw_path(results, task, name, seed, config)
        if path.exists():
            continue
        # The slowest configuration (GPT reranking) takes about two minutes on this
        # machine; never start one that could run past the queue's hard limit.
        if time.time() - started > seconds - CONFIG_RESERVE:
            return False
        ctx = ctx or Context(kind, seed, runs, results, device, long)
        logger.info("eval %s %s seed %d: %s", task, name, seed, config)
        handler = HANDLERS[task]
        rows = handler(ctx, config)
        base = {"task": task, "kind": name, "seed": seed, "config": config}
        write_rows(path, [{**base, **row} for row in rows])
    return True


def _likelihood(ctx: Context, config: str) -> list[dict[str, Any]]:
    model = ctx.model(ctx.pretrain)
    windows = ctx.windows[: sizes().likelihood_windows].to(ctx.device)
    if ctx.kind == "gpt":
        nll = ar_nll(model, windows).cpu()
    else:
        nll = diffusion_nll_bound(model, windows, sizes().likelihood_samples, ctx.generator(1))
    return [{"window": i, "nll": float(v)} for i, v in enumerate(nll)]


@torch.no_grad()
def continuation_logprob(
    model: Transformer, rows: list[list[int]], starts: list[int]
) -> list[float]:
    """Sum of GPT log-probabilities of `row[start:]` given `row[:start]`, for each row."""
    out: list[float] = []
    device = model.tok_emb.weight.device
    limit = model.config.block_size + 1
    # A long guess can push a row past the context; drop its oldest tokens, as the
    # GPT sampler does, so that the scored part is unchanged.
    starts = [start - max(0, len(row) - limit) for row, start in zip(rows, starts, strict=True)]
    rows = [row[-limit:] for row in rows]
    for first in range(0, len(rows), 128):
        chunk, begin = rows[first : first + 128], starts[first : first + 128]
        width = max(len(r) for r in chunk)
        padded = torch.zeros(len(chunk), width, dtype=torch.long)
        keep = torch.zeros(len(chunk), width - 1)
        for i, (row, start) in enumerate(zip(chunk, begin, strict=True)):
            padded[i, : len(row)] = torch.tensor(row)
            keep[i, start - 1 : len(row) - 1] = 1.0
        padded = padded.to(device)
        logp = F.log_softmax(model(padded[:, :-1]).float(), dim=-1)
        picked = logp.gather(-1, padded[:, 1:, None]).squeeze(-1).cpu()
        out.extend((picked * keep).sum(dim=1).tolist())
    return out


def _infill(ctx: Context, config: str) -> list[dict[str, Any]]:
    model = ctx.model(ctx.pretrain)
    windows = ctx.windows[: sizes().infill_windows, :WINDOW]
    lo, hi = GAP
    if ctx.kind == "gpt":
        prefix = windows[:, :lo].to(ctx.device)
        greedy, trace = gpt_generate(model, prefix, hi - lo, 0.0, ctx.generator(2))
        fills = greedy.cpu()
        passes = trace.passes
        if config == "suffix-rerank":
            candidates = [fills]
            for index in range(CANDIDATES):
                sampled, t = gpt_generate(model, prefix, hi - lo, 1.0, ctx.generator(10 + index))
                candidates.append(sampled.cpu())
                passes += t.passes
            rows, starts = [], []
            for cand in candidates:
                for i in range(windows.shape[0]):
                    seq = [*windows[i, :lo].tolist(), *cand[i].tolist()]
                    rows.append(seq + windows[i, hi : hi + RERANK_SUFFIX].tolist())
                    starts.append(lo)
            scores = torch.tensor(continuation_logprob(model, rows, starts))
            best = scores.view(len(candidates), -1).argmax(dim=0)
            fills = torch.stack([candidates[int(best[i])][i] for i in range(windows.shape[0])])
            # Per example: every candidate costs one pass per token, plus one scoring pass.
            passes += len(candidates)
        return [
            {"window": i, "fill": fills[i].tolist(), "passes": passes, "filled_tokens": hi - lo}
            for i in range(windows.shape[0])
        ]
    order_name, steps = config.rsplit("-", 1)
    order: Order = _order(order_name)
    noisy = windows.clone()
    noisy[:, lo:hi] = model.config.mask_id
    filled, trace = diffusion_fill(
        model, noisy.to(ctx.device), int(steps), order, 0.0, ctx.generator(3)
    )
    return [
        {
            "window": i,
            "fill": filled[i, lo:hi].tolist(),
            "passes": trace.passes,
            "filled_tokens": hi - lo,
        }
        for i in range(windows.shape[0])
    ]


def _order(name: str) -> Order:
    for order in ORDERS:
        if order == name:
            return order
    raise ValueError(f"unknown order {name!r}")


def _continue(ctx: Context, config: str) -> list[dict[str, Any]]:
    model = ctx.model(ctx.pretrain)
    windows = ctx.windows[: sizes().continue_prompts, :WINDOW]
    new = WINDOW - PROMPT
    if ctx.kind == "gpt":
        out, trace = gpt_generate(
            model, windows[:, :PROMPT].to(ctx.device), new, 1.0, ctx.generator(4)
        )
        out = out.cpu()
    else:
        order_name, _, steps = config.split("-")
        noisy = windows.clone()
        noisy[:, PROMPT:] = model.config.mask_id
        filled, trace = diffusion_fill(
            model, noisy.to(ctx.device), int(steps), _order(order_name), 1.0, ctx.generator(5)
        )
        out = filled[:, PROMPT:].cpu()
    return [
        {"window": i, "tokens": out[i].tolist(), "passes": trace.passes, "new_tokens": new}
        for i in range(windows.shape[0])
    ]


def _tool_items(ctx: Context, condition: str) -> list[GapItem]:
    for name in CONDITIONS:
        if name == condition:
            items, _ = build_items(ctx.tokenizer, name, sizes().tool_items)
            return items
    raise ValueError(f"unknown condition {condition!r}")


def _gpt_candidates(
    ctx: Context, model: Transformer, items: list[GapItem], draws: int
) -> list[list[str]]:
    """Greedy plus sampled guesses for each gap, cut at the character that follows the gap."""
    groups: dict[int, list[int]] = {}
    for index, item in enumerate(items):
        groups.setdefault(len(item.context) + len(item.prefix), []).append(index)
    guesses: list[list[str]] = [[] for _ in items]
    longest = max(len(item.gap) for item in items) + 3
    for draw in range(draws):
        temperature = 0.0 if draw == 0 else 1.0
        for members in groups.values():
            prompt = torch.tensor([items[i].context + items[i].prefix for i in members])
            out, _ = gpt_generate(
                model, prompt.to(ctx.device), longest, temperature, ctx.generator(20 + draw)
            )
            for row, index in enumerate(members):
                text = ctx.tokenizer.decode(out[row].tolist())
                stop = items[index].next_char
                guesses[index].append(text.split(stop)[0] if stop in text else "\x00" + text)
    return guesses


def _toolcall(ctx: Context, config: str) -> list[dict[str, Any]]:
    condition, method = config.split("/")
    items = _tool_items(ctx, condition)
    model = ctx.model("finetune")
    if ctx.kind == "diffusion":
        sequences = torch.tensor(
            [
                item.context + item.prefix + [model.config.mask_id] * len(item.gap) + item.suffix
                for item in items
            ]
        )
        steps = 1 if method == "one-pass" else max(len(item.gap) for item in items)
        order: Order = "random" if method == "random" else "confidence"
        filled, trace = diffusion_fill(
            model, sequences.to(ctx.device), steps, order, 0.0, ctx.generator(6)
        )
        rows = []
        for i, item in enumerate(items):
            start = len(item.context) + len(item.prefix)
            text = ctx.tokenizer.decode(filled[i, start : start + len(item.gap)].tolist())
            rows.append({"item": i, "tool": item.tool, "gold": item.gap_text, "prediction": text})
        return [
            {**r, "correct": r["prediction"] == r["gold"], "passes": trace.passes} for r in rows
        ]
    if method == "all-names":
        from dvg.synth import TOOL_UNIVERSE

        guesses = [[spec.name for spec in TOOL_UNIVERSE] for _ in items]
    else:
        draws = 1 if method == "prefix-greedy" else 1 + CANDIDATES
        guesses = _gpt_candidates(ctx, model, items, draws)
    if method == "prefix-greedy":
        chosen = [g[0] for g in guesses]
    else:
        chosen = _rerank(ctx, model, items, guesses)
    return [
        {
            "item": i,
            "tool": item.tool,
            "gold": item.gap_text,
            "prediction": pick,
            "correct": pick == item.gap_text,
            "candidates": len(set(guesses[i])),
        }
        for i, (item, pick) in enumerate(zip(items, chosen, strict=True))
    ]


def _rerank(
    ctx: Context, model: Transformer, items: list[GapItem], guesses: list[list[str]]
) -> list[str]:
    """Pick the guess under which the GPT finds the known text after the gap most likely."""
    rows, starts, owners, texts = [], [], [], []
    for index, item in enumerate(items):
        for guess in dict.fromkeys(guesses[index]):
            if guess.startswith("\x00"):
                continue
            head = item.context + item.prefix
            rows.append(head + ctx.tokenizer.encode(guess) + item.suffix)
            starts.append(len(head))
            owners.append(index)
            texts.append(guess)
    scores = continuation_logprob(model, rows, starts) if rows else []
    best: dict[int, tuple[float, str]] = {}
    for owner, text, score in zip(owners, texts, scores, strict=True):
        if owner not in best or score > best[owner][0]:
            best[owner] = (score, text)
    return [best[i][1] if i in best else "" for i in range(len(items))]


def _samples(ctx: Context, config: str) -> list[dict[str, Any]]:
    """Real sample trajectories for the animation: one pass at a time, as text pieces."""
    model = ctx.model(ctx.pretrain)
    windows = ctx.windows[:TRAJECTORY_ROWS, :WINDOW]

    def piece(token: int) -> str:
        return ctx.tokenizer.decode([token])

    def visible(row: int, lo: int, hi: int) -> list[str]:
        """The window as text pieces, with the held-out tokens of the gap left out."""
        tokens = windows[row].tolist()
        return ["" if lo <= j < hi else piece(t) for j, t in enumerate(tokens)]

    rows: list[dict[str, Any]] = []
    if ctx.kind == "gpt":
        out, _ = gpt_generate(
            model, windows[:, :PROMPT].to(ctx.device), WINDOW - PROMPT, 1.0, ctx.generator(4)
        )
        for i in range(windows.shape[0]):
            tokens = out[i].tolist()
            rows.append(
                {
                    "window": i,
                    "mode": "continue",
                    "prompt": visible(i, PROMPT, WINDOW),
                    "gap": [PROMPT, WINDOW],
                    "reveals": [[[PROMPT + j, piece(t)]] for j, t in enumerate(tokens)],
                }
            )
        lo, hi = GAP
        fills, _ = gpt_generate(
            model, windows[:, :lo].to(ctx.device), hi - lo, 0.0, ctx.generator(2)
        )
        for i in range(windows.shape[0]):
            rows.append(
                {
                    "window": i,
                    "mode": "infill",
                    "prompt": visible(i, lo, hi),
                    "gap": [lo, hi],
                    "reveals": [[[lo + j, piece(t)]] for j, t in enumerate(fills[i].tolist())],
                }
            )
        return rows
    for mode, lo, hi, steps, temperature in (
        ("continue", PROMPT, WINDOW, 64, 1.0),
        ("infill", *GAP, 32, 0.0),
    ):
        noisy = windows.clone()
        noisy[:, lo:hi] = model.config.mask_id
        _, trace = diffusion_fill(
            model,
            noisy.to(ctx.device),
            steps,
            "confidence",
            temperature,
            ctx.generator(7),
            record=True,
        )
        for i in range(windows.shape[0]):
            reveals = [[[p, piece(t)] for p, t in step[i]] for step in trace.reveals]
            rows.append(
                {
                    "window": i,
                    "mode": mode,
                    "prompt": visible(i, lo, hi),
                    "gap": [lo, hi],
                    "steps": steps,
                    "reveals": reveals,
                }
            )
    return rows


HANDLERS: dict[str, Callable[[Context, str], list[dict[str, Any]]]] = {
    "likelihood": _likelihood,
    "infill": _infill,
    "continue": _continue,
    "toolcall": _toolcall,
    "samples": _samples,
}
