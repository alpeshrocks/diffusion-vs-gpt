.PHONY: setup lint typecheck test check results demo

setup:  ## install the locked dependencies
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

results:  ## train, evaluate and score in resumable jobs (through a shared job queue if one exists), then rebuild the tables
	scripts/run_all.sh
	uv run dvg report

demo:  ## replay the saved samples offline: docs/demo.txt and docs/animation.html
	uv run dvg demo
