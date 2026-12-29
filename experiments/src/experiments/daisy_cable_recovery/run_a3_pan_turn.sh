#!/usr/bin/env bash
# A3, intermediate test: does a buffer zone of 10 mm between the forearms and their own gripper
# hinder the pan turn? Runs the pan turn with 8 and 10 mm on the 70 development seeds that stall
# at regrasp#2 with 8 mm and no recovery, see run_a3_forearm_buffer.sh.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An interrupted
# run continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/a3_pan_turn_by_buffer}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
declare -A SEEDS=(
    [wide]="1 4 15 19 23 37 41 47 51 55 59 63 64 66 77 82 87 89 95 96 98 100 104 105 108 109 118 128 131 141 153 159 180 181 191 194 198 199"
    [post-placement]="5 13 15 28 41 47 50 55 64 66 74 76 82 84 93 98 100 104 105 108 118 133 134 141 147 153 158 170 183 191 194 198"
)
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
for variation in wide post-placement; do
    RUNS=()
    for buffer in 0.008 0.010; do
        run="$S/${variation}_gripper_$buffer"
        # shellcheck disable=SC2086
        $E replan --output "$run" --seeds ${SEEDS[$variation]} \
            --workers "${WORKERS:-6}" --task-variation "$variation" --recovery pan-turn \
            --forearm-hanger-buffer 0.005 --forearm-gripper-buffer "$buffer"
        RUNS+=("$run")
    done
    $E summarize --runs "${RUNS[@]}" > "$S/outcomes_$variation.md"
    cat "$S/outcomes_$variation.md"
done
