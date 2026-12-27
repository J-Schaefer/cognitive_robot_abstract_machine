#!/usr/bin/env bash
# Pre-2: do the monitors detect the right thing? Observes every monitor on the
# development seeds without stopping a goal, and on 30 trials per injected fault, then
# repeats every stalled trial once per suspected cause, without that cause.
# Everything runs with the 5 mm forearm buffer chosen in A3; the normal seeds also run with
# the 2 mm of the demo, whose violations at regrasp#5 show how early near contact warns.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An
# interrupted run continues where it stopped. Run some parts only with
# `run_pre_2.sh <directory> <part>...`.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/pre_2_monitors}
shift || true
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
# The cable guide of the real robot gets tangled around the wrist late in the demo, when
# wrist_2 or wrist_3 turns. In these goals they turn at least 0.8 and 1.1 rad, further than
# any fault lets them. The seeds complete the demo without a fault and a recovery.
WRIST_2="--seeds 2 4 11 20 22 24 26 29 30 32 35 36 38 43 53"
WRIST_3="--seeds 54 56 60 65 67 71 73 80 81 85 86 88 92 102 103"
BUFFER="--forearm-hanger-buffer 0.005"
declare -A OPTIONS=(
    [normal]="--trials 200 $BUFFER"
    [wide]="--trials 500 --task-variation wide $BUFFER"
    [normal_2mm]="--trials 200"
)
FAULTS=()
for kind in hold spring limit; do
    OPTIONS[${kind}_wrist_2]="$WRIST_2 $BUFFER --inject-fault $kind right_wrist_2_joint rehang#1"
    OPTIONS[${kind}_wrist_3]="$WRIST_3 $BUFFER --inject-fault $kind right_wrist_3_joint rehang#0"
    FAULTS+=("${kind}_wrist_2" "${kind}_wrist_3")
done
PARTS=("$@")
[[ ${#PARTS[@]} -gt 0 ]] || PARTS=("${FAULTS[@]}" normal_2mm normal wide)
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
for part in "${PARTS[@]}"; do
    # shellcheck disable=SC2086
    $E replan --output "$S/$part" --workers "${WORKERS:-6}" \
        ${OPTIONS[$part]} --log-triggers-only
    $E label-causes --run "$S/$part" --output "$S/${part}_labels" \
        --workers "${WORKERS:-6}"
    $E evaluate-monitors --run "$S/$part" --labels "$S/${part}_labels" \
        > "$S/$part.md"
    cat "$S/$part.md"
done
