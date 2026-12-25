from pathlib import Path

import torch

from dvg.train import RunSettings, load_model, lr_at, run_paths, train

TINY = (("vocab_size", 40), ("n_layer", 1), ("d_model", 16), ("n_head", 2))


def settings(kind: str) -> RunSettings:
    return RunSettings(
        kind=kind,
        seed=3,
        steps=6,
        batch_size=2,
        block_size=16,
        log_interval=1,  # type: ignore[arg-type]
        eval_interval=3,
        eval_batches=1,
        checkpoint_interval=2,
        model_overrides=TINY,
    )


def test_schedule_warms_up_then_decays() -> None:
    s = RunSettings(kind="gpt", seed=0, steps=100, warmup_steps=10)
    assert lr_at(0, s) < lr_at(9, s) == s.learning_rate
    assert lr_at(100, s) == s.learning_rate * s.min_lr_ratio


def test_resumed_run_equals_uninterrupted_run(tmp_path: Path) -> None:
    stream = torch.randint(0, 40, (3000,))
    for kind in ("gpt", "diffusion"):
        straight = run_paths(tmp_path / "a", tmp_path / "ra", "pretrain", kind, 3)  # type: ignore[arg-type]
        assert train(settings(kind), stream, stream, straight)
        paused = run_paths(tmp_path / "b", tmp_path / "rb", "pretrain", kind, 3)  # type: ignore[arg-type]
        assert not train(settings(kind), stream, stream, paused, max_seconds=0.0)
        assert paused.checkpoint.exists() and not paused.final.exists()
        assert train(settings(kind), stream, stream, paused)
        a, b = load_model(straight.final), load_model(paused.final)
        for (name, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
            assert torch.equal(x, y), name
        assert straight.metrics.read_text() == paused.metrics.read_text()
        assert straight.summary.exists() and not paused.checkpoint.exists()


def test_same_seed_gives_both_models_the_same_windows(tmp_path: Path) -> None:
    from dvg.data import sample_windows

    a = sample_windows(torch.arange(500), 4, 17, torch.Generator().manual_seed(3))
    b = sample_windows(torch.arange(500), 4, 17, torch.Generator().manual_seed(3))
    assert torch.equal(a, b) and (a[:, 1:] - a[:, :-1] == 1).all()
