"""One training loop for both models, resumable from any checkpoint.

Both models draw their windows from a generator seeded only by the run seed, so
at a given seed the GPT and the diffusion model see exactly the same tokens in
the same order. The diffusion model has a second generator for its masks.
A run stops cleanly when it reaches a wall-clock limit and continues from its
last checkpoint when started again, which keeps every queued job short.
"""

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from dvg.data import sample_windows
from dvg.model import ModelConfig, Transformer, diffusion_config, gpt_config
from dvg.objectives import ar_loss, diffusion_loss

logger = logging.getLogger(__name__)

Kind = Literal["gpt", "diffusion"]
KINDS: tuple[Kind, ...] = ("gpt", "diffusion")
THREADS = 4


@dataclass(frozen=True)
class RunSettings:
    kind: Kind
    seed: int
    steps: int = 800
    batch_size: int = 16
    block_size: int = 256
    learning_rate: float = 2e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_interval: int = 20
    eval_interval: int = 200
    eval_batches: int = 8
    checkpoint_interval: int = 100
    device: str = "cpu"
    model_overrides: tuple[tuple[str, Any], ...] = ()

    def model_config(self) -> ModelConfig:
        overrides = dict(self.model_overrides)
        overrides["block_size"] = self.block_size
        return gpt_config(**overrides) if self.kind == "gpt" else diffusion_config(**overrides)


def lr_at(step: int, settings: RunSettings) -> float:
    """Linear warm-up, then cosine decay to `min_lr_ratio` of the peak."""
    peak = settings.learning_rate
    if step < settings.warmup_steps:
        return peak * (step + 1) / settings.warmup_steps
    span = max(1, settings.steps - settings.warmup_steps)
    progress = min(1.0, (step - settings.warmup_steps) / span)
    floor = peak * settings.min_lr_ratio
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model: Transformer, settings: RunSettings) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": settings.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=settings.learning_rate, betas=(0.9, 0.95))


def batch_loss(
    model: Transformer, kind: Kind, window: Tensor, mask_generator: torch.Generator
) -> Tensor:
    if kind == "gpt":
        return ar_loss(model, window)
    return diffusion_loss(model, window, mask_generator)


@torch.no_grad()
def eval_loss(model: Transformer, settings: RunSettings, val: Tensor) -> float:
    """Loss on fixed validation windows. For diffusion this is a one-sample bound estimate."""
    model.eval()
    windows = torch.Generator().manual_seed(1_000_003)
    masks = torch.Generator().manual_seed(2_000_003)
    losses = []
    for _ in range(settings.eval_batches):
        window = sample_windows(val, settings.batch_size, settings.block_size + 1, windows)
        losses.append(float(batch_loss(model, settings.kind, window.to(settings.device), masks)))
    model.train()
    return sum(losses) / len(losses)


def save_model(path: Path, model: Transformer, extra: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    partial = path.with_suffix(".partial")
    torch.save({"config": model.config.to_dict(), "state": state, **extra}, partial)
    partial.replace(path)


def load_model(path: Path, device: str = "cpu") -> Transformer:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = Transformer(ModelConfig.from_dict(payload["config"]))
    model.load_state_dict(payload["state"])
    return model.to(device).eval()


@dataclass(frozen=True)
class RunPaths:
    checkpoint: Path
    final: Path
    metrics: Path
    summary: Path


def run_paths(runs: Path, results: Path, stage: str, kind: Kind, seed: int) -> RunPaths:
    name = f"{kind}-s{seed}"
    return RunPaths(
        checkpoint=runs / stage / name / "checkpoint.pt",
        final=runs / stage / name / "model.pt",
        metrics=results / "train" / stage / name / "metrics.jsonl",
        summary=results / "train" / stage / name / "summary.json",
    )


def _trim_metrics(path: Path, step: int) -> None:
    """Drop rows logged after the checkpoint we resume from, so rows never repeat."""
    if not path.exists():
        return
    kept = [line for line in path.read_text().splitlines() if json.loads(line)["step"] <= step]
    path.write_text("".join(line + "\n" for line in kept))


def train(
    settings: RunSettings,
    train_stream: Tensor,
    val_stream: Tensor,
    paths: RunPaths,
    init_from: Path | None = None,
    max_seconds: float | None = None,
) -> bool:
    """Train or resume; return True when the run reached its last step."""
    torch.set_num_threads(THREADS)
    if paths.final.exists():
        logger.info("%s already finished", paths.final)
        return True
    torch.manual_seed(settings.seed)
    model = Transformer(settings.model_config())
    if init_from is not None:
        model.load_state_dict(
            torch.load(init_from, map_location="cpu", weights_only=False)["state"]
        )
    model.to(settings.device).train()
    optimizer = make_optimizer(model, settings)
    windows = torch.Generator().manual_seed(settings.seed)
    masks = torch.Generator().manual_seed(settings.seed + 7_919)
    step, elapsed = 0, 0.0
    if paths.checkpoint.exists():
        state = torch.load(paths.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        windows.set_state(state["windows"])
        masks.set_state(state["masks"])
        step, elapsed = state["step"], state["elapsed"]
        logger.info("resumed %s at step %d", settings.kind, step)
    _trim_metrics(paths.metrics, step)
    paths.metrics.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tokens_per_step = settings.batch_size * settings.block_size

    def checkpoint() -> None:
        paths.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        partial = paths.checkpoint.with_suffix(".partial")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "windows": windows.get_state(),
                "masks": masks.get_state(),
                "step": step,
                "elapsed": elapsed + time.time() - started,
            },
            partial,
        )
        # A job stopped by the queue mid-write must never leave a broken checkpoint.
        partial.replace(paths.checkpoint)

    with paths.metrics.open("a") as log:
        while step < settings.steps:
            lr = lr_at(step, settings)
            for group in optimizer.param_groups:
                group["lr"] = lr
            window = sample_windows(
                train_stream, settings.batch_size, settings.block_size + 1, windows
            )
            loss = batch_loss(model, settings.kind, window.to(settings.device), masks)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            optimizer.step()
            step += 1
            row: dict[str, Any] = {}
            if step % settings.log_interval == 0:
                row = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "lr": lr,
                    "grad_norm": float(norm),
                }
            if step % settings.eval_interval == 0 or step == settings.steps:
                row = {**row, "step": step, "val_loss": eval_loss(model, settings, val_stream)}
            if row:
                row["tokens"] = step * tokens_per_step
                log.write(json.dumps(row) + "\n")
                log.flush()
            if step % settings.checkpoint_interval == 0 or step == settings.steps:
                checkpoint()
                if max_seconds is not None and time.time() - started > max_seconds:
                    logger.info("time limit reached at step %d; run again to resume", step)
                    return step >= settings.steps and _finish(model, settings, paths, step)
    return _finish(model, settings, paths, step)


def _finish(model: Transformer, settings: RunSettings, paths: RunPaths, step: int) -> bool:
    state = torch.load(paths.checkpoint, map_location="cpu", weights_only=False)
    rows = [json.loads(line) for line in paths.metrics.read_text().splitlines()]
    val_rows = [r for r in rows if "val_loss" in r]
    summary = {
        "settings": asdict(settings),
        "parameters": model.num_parameters(),
        "steps": step,
        "tokens_seen": step * settings.batch_size * settings.block_size,
        "final_val_loss": val_rows[-1]["val_loss"] if val_rows else None,
        "val_loss_kind": "exact NLL" if settings.kind == "gpt" else "one-sample diffusion bound",
        "train_seconds_on_shared_machine": round(state["elapsed"], 1),
        "load_average_1m_at_end": round(os.getloadavg()[0], 1),
    }
    paths.summary.parent.mkdir(parents=True, exist_ok=True)
    paths.summary.write_text(json.dumps(summary, indent=2) + "\n")
    # The final model is written last: its existence marks the run as finished.
    save_model(paths.final, model, {"settings": asdict(settings)})
    paths.checkpoint.unlink(missing_ok=True)
    return True
