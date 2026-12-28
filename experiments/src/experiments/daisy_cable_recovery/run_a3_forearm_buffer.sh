#!/usr/bin/env bash
# A3, step 1: which buffer zone keeps the forearms from their own gripper? Runs 200 normal and
# 200 wide development seeds with 5, 8 and 10 mm, and 5 mm between the forearms and the post and
# hanger. No recovery; every monitor observes without stopping a goal, so the runs with the
# chosen buffer also count for Pre-2.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An interrupted
# run continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/a3_forearm_gripper_buffer}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
for variation in wide post-placement; do
    RUNS=()
    for millimetres in 5 8 10; do
        run="$S/${variation}_gripper_${millimetres}mm"
        $E replan --output "$run" --trials 200 --workers "${WORKERS:-6}" \
            --task-variation "$variation" --log-triggers-only \
            --forearm-hanger-buffer 0.005 \
            --forearm-gripper-buffer "$(printf '0.%03d' "$millimetres")"
        RUNS+=("$run")
        $E summarize --runs "${RUNS[@]}" > "$S/outcomes_$variation.md"
    done
    cat "$S/outcomes_$variation.md"
done
