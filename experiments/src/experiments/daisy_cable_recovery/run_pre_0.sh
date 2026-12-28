#!/usr/bin/env bash
# Pre-0: which control rate and braking time do the experiments run with? Runs 50 normal and
# 50 wide development seeds without a recovery under every setting, with the 2 mm buffer zone
# of the demo. 80 Hz and 0.36 s are those of the real robot and the reference.
# Every setting uses the same number of workers, so the times on the clock compare.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An interrupted
# run continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/pre_0_control_rate}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
for setting in "80 0.36" "50 0.36" "80 0.1" "20 0.1" "80 0.01"; do
    read -r rate braking <<< "$setting"
    for variation in post-placement wide; do
        $E replan --output "$S/${variation}_${rate}hz_${braking}s" --trials 50 \
            --workers "${WORKERS:-6}" --task-variation "$variation" \
            --control-rate "$rate" --braking-time "$braking"
    done
done
for variation in post-placement wide; do
    $E summarize --runs "$S/${variation}"_*hz_*s > "$S/outcomes_$variation.md"
    cat "$S/outcomes_$variation.md"
done
