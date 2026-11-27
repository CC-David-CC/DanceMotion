#!/usr/bin/env bash
set -euo pipefail
pilot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TEXT_ENCODER_MODE=local
export TOKENIZERS_PARALLELISM=false
if [[ ! -x "$pilot_dir/.venv/bin/python" ]]; then
  echo 'Run bash setup.sh once before launching the dataset batch.' >&2
  exit 1
fi
if [[ $# -eq 0 ]]; then
  pilot_output="$pilot_dir/runs/pilot-$(date -u +%Y%m%dT%H%M%SZ)"
  exec "$pilot_dir/.venv/bin/python" "$pilot_dir/run.py" --output "$pilot_output"
else
  pilot_output="$1"
  shift
  exec "$pilot_dir/.venv/bin/python" "$pilot_dir/run.py" --output "$pilot_output" "$@"
fi
