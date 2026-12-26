#!/usr/bin/env bash
# A3, first part: does a larger buffer zone between the forearms and the post and hanger
# remove the violations at regrasp#5 on its own? Runs the 200 normal development seeds with
# the setup of series 18 at the demo's 2 mm, 5 mm and 10 mm, each with three sets of
# identifiers to show the spread.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An interrupted
# run continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/a3_regrasp_5/forearm_buffer}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
declare -A BUFFER=(
    [2mm]=""
    [5mm]="--forearm-hanger-buffer 0.005"
    [10mm]="--forearm-hanger-buffer 0.01"
)
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
RUNS=()
for seed in 0 1 2; do
    for buffer in 2mm 5mm 10mm; do
        run="$S/${buffer}_identifiers_$seed"
        # shellcheck disable=SC2086
        $E replan --output "$run" --trials 200 --workers "${WORKERS:-6}" \
            --recovery pan-turn --identifier-seed "$seed" ${BUFFER[$buffer]}
        RUNS+=("$run")
        $E summarize --runs "${RUNS[@]}" > "$S/outcomes.md"
    done
done
cat "$S/outcomes.md"
