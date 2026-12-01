#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: experiment/repeat.sh IDS_DIRECTORY RESULT_DIRECTORY mps|cuda|cpu" >&2
    exit 2
fi
for run in 1 2 3 4 5; do
    target/release/classify "$1" "$2/run-$run" "$3" "$1/checkpoints/$run"
done
