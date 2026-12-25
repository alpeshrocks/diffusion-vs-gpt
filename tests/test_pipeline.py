"""The whole experiment end to end on a tiny model and synthetic data, on the CPU."""

import json
from pathlib import Path

import pytest

from dvg.cli import main
from dvg.evaluate import eval_done, freeze_eval_set
from dvg.work import work


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory, sibling: Path) -> Path:
    root = tmp_path_factory.mktemp("experiment")
    patch = pytest.MonkeyPatch()
    patch.setenv("DVG_SIBLING", str(sibling))
    patch.setenv("DVG_PROFILE", "tiny")
    results, runs = root / "results", root / "runs"
    assert not work(runs, results, "cpu", budget=1e9)  # no frozen set yet: evaluation waits
    freeze_eval_set(results)
    assert work(runs, results, "cpu", budget=1e9)
    readme = root / "README.md"
    readme.write_text("intro\n<!-- results:begin -->\nold\n<!-- results:end -->\nrest\n")
    assert main(["--results", str(results), "report", "--readme", str(readme)]) == 0
    patch.undo()
    return root


def test_every_item_finished(finished: Path) -> None:
    results, runs = finished / "results", finished / "runs"
    for kind in ("gpt", "diffusion"):
        for seed in (0, 1, 2):
            assert eval_done(kind, seed, runs, results)  # type: ignore[arg-type]
        assert eval_done(kind, 0, runs, results, long=True)  # type: ignore[arg-type]
    assert (results / "raw" / "scores" / "done.json").exists()


def test_report_has_every_section(finished: Path) -> None:
    summary = json.loads((finished / "results" / "summary.json").read_text())
    assert set(summary) == {"training", "likelihood", "infill", "continuation", "toolcall", "toy"}
    assert len(summary["training"]) == 14
    assert summary["training"]["pretrain-long/gpt-s0"]["steps"] == 6
    assert "diffusion-long/bound" in summary["likelihood"]
    assert summary["likelihood"]["diffusion/bound"]["n_per_seed"] == [12, 12, 12]
    assert summary["infill"]["diffusion/confidence-4"]["passes_per_token"] == 4 / 32
    assert summary["continuation"]["diffusion/random-t1-16"]["passes_per_token"] == 16 / 128
    assert summary["continuation"]["gpt/t1"]["passes_per_token"] == 1
    assert summary["toolcall"]["gpt/name_gap/all-names"]["trials"] == 72
    readme = (finished / "README.md").read_text()
    assert "\nold\n" not in readme and "| Measure (3 seeds, 95% interval) | GPT |" in readme
    assert "2,500 steps, seed 0 only" in readme
    assert readme.endswith("rest\n")
    assert "## Completing a JSON tool call" in (finished / "results" / "RESULTS.md").read_text()


def test_demo_replays_saved_samples(finished: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs = finished / "docs"
    assert main(["--results", str(finished / "results"), "demo", "--docs", str(docs)]) == 0
    text = (docs / "demo.txt").read_text()
    assert "Diffusion" in text and "GPT" in text and "[  0 passes]" in text
    html = (docs / "animation.html").read_text()
    assert html.startswith("<!DOCTYPE html>") and "__DATA__" not in html
    assert "</script>" not in html.split('id="data">')[1].split("</script>")[0][:-1]
    assert capsys.readouterr().out.startswith("diffusion-vs-gpt demo")


def test_finished_work_is_not_redone(
    finished: Path, sibling: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DVG_SIBLING", str(sibling))
    monkeypatch.setenv("DVG_PROFILE", "tiny")
    before = sorted(p.stat().st_mtime_ns for p in (finished / "results" / "raw").rglob("*.jsonl"))
    assert work(finished / "runs", finished / "results", "cpu", budget=1e9)
    after = sorted(p.stat().st_mtime_ns for p in (finished / "results" / "raw").rglob("*.jsonl"))
    assert before == after
