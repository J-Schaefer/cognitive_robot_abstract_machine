#!/usr/bin/env bash
# Pre-2: do the monitors detect the right thing? Observes every monitor on the development seeds
# without stopping a goal, and on 30 trials per injected fault, then repeats every stalled trial
# once per suspected cause, without that cause.
# The 200 normal and the first 200 wide seeds are those of A3 with the same buffer zones, see
# run_a3_forearm_buffer.sh, which has to run before. Its control with 5 mm to the own gripper shows
# how early near contact warns before a violation.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An interrupted run
# continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/pre_2_repeat}
A3=${2:-experiments/results/daisy_cable_recovery/a3_forearm_gripper_buffer}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
WORKERS=${WORKERS:-6}
# The options of A3, so its trials count here.
OBSERVE="--log-triggers-only --forearm-hanger-buffer 0.005 --forearm-gripper-buffer 0.010"
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"

label() { # <run> <name of the labels>
    $E label-causes --run "$1" --output "$S/$2" --workers "$WORKERS"
}

# The cable guide of the real robot gets tangled around the wrist late in the demo, when wrist_2
# or wrist_3 turns. In these goals they turn at least 0.7 and 1.0 rad, further than any fault lets
# them. The seeds complete in A3 with 10 mm, without a fault and a recovery.
declare -A SEEDS=(
    [wrist_2]="2 4 11 20 22 24 26 29 30 32 35 36 38 43 53"
    [wrist_3]="54 57 60 65 67 71 73 80 81 85 86 88 92 102 103"
)
declare -A GOAL=([wrist_2]="rehang#1" [wrist_3]="rehang#0")
for kind in hold spring limit; do
    for joint in wrist_2 wrist_3; do
        part="${kind}_$joint"
        # shellcheck disable=SC2086
        $E replan --output "$S/$part" --workers "$WORKERS" --seeds ${SEEDS[$joint]} \
            --task-variation post-placement $OBSERVE \
            --inject-fault "$kind" "right_${joint}_joint" "${GOAL[$joint]}"
        label "$S/$part" "${part}_labels"
        $E evaluate-monitors --run "$S/$part" --labels "$S/${part}_labels" > "$S/$part.md"
    done
done

# shellcheck disable=SC2086
$E replan --output "$S/wide_200_499" --workers "$WORKERS" --first-seed 200 --trials 300 \
    --task-variation wide $OBSERVE

label "$A3/post-placement_gripper_10mm" normal_labels
$E evaluate-monitors --run "$A3/post-placement_gripper_10mm" --labels "$S/normal_labels" \
    > "$S/normal.md"
label "$A3/wide_gripper_10mm" wide_0_199_labels
label "$S/wide_200_499" wide_200_499_labels
$E evaluate-monitors --run "$A3/wide_gripper_10mm" "$S/wide_200_499" \
    --labels "$S/wide_0_199_labels" "$S/wide_200_499_labels" > "$S/wide.md"
$E evaluate-monitors --run "$A3/post-placement_gripper_5mm" > "$S/normal_5mm.md"
$E evaluate-monitors --run "$A3/wide_gripper_5mm" > "$S/wide_5mm.md"
cat "$S"/*.md
