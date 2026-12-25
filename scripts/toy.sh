#!/usr/bin/env bash
# The CPU check of the diffusion loss weight, one seed per job. Uses the shared
# job queue at DVG_QUEUE when it exists, and runs directly otherwise.
set -eu
cd "$(dirname "$0")/.."
QUEUE="${DVG_QUEUE:-../build-queue/heavy.py}"
for seed in 0 1 2; do
  [ -f "results/toy/seed-$seed.json" ] && continue
  if [ -f "$QUEUE" ]; then
    python3 "$QUEUE" --lane medium --name diffusion-vs-gpt --max-minutes 8 -- uv run dvg toy --seed "$seed"
  else
    uv run dvg toy --seed "$seed"
  fi
done
