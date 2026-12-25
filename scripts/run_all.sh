#!/usr/bin/env bash
# The whole experiment in jobs of about seven minutes; each job resumes where the
# last one stopped. Ends when nothing is left. If a shared job queue exists at
# DVG_QUEUE (default ../build-queue/heavy.py), every job waits its turn there;
# otherwise jobs run directly.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/logs
QUEUE="${DVG_QUEUE:-../build-queue/heavy.py}"
for job in $(seq 1 20); do
  set -- uv run dvg work --budget "${DVG_BUDGET:-390}"
  if [ -f "$QUEUE" ]; then
    python3 "$QUEUE" --name diffusion-vs-gpt --max-minutes 8 -- "$@" >> runs/logs/work.log 2>&1
  else
    "$@" >> runs/logs/work.log 2>&1
  fi
  code=$?
  echo "job $job exit $code" >> runs/logs/work.log
  # 3 means paused; 124 means the queue stopped a job at its limit. Both resume.
  [ "$code" -eq 3 ] || [ "$code" -eq 124 ] || exit "$code"
done
