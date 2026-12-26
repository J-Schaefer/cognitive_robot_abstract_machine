#!/usr/bin/env bash
# Pre-2: do the monitors detect the right thing? Observes every monitor on the
# development seeds without stopping a goal, and on 30 trials per injected fault, then
# repeats every stalled trial once per suspected cause, without that cause.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An
# interrupted run continues where it stopped. Run some parts only with
# `run_pre_2.sh <directory> <part>...`.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/pre_2_monitors}
shift || true
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
# The elbow moves about 0.6 rad in grasp#7, further than any of the faults lets it.
FAULTY=(right_elbow_joint "grasp#7")
declare -A OPTIONS=(
    [normal]="--trials 200"
    [wide]="--trials 500 --task-variation wide"
    [fault_hold]="--trials 30 --inject-fault hold ${FAULTY[*]}"
    [fault_spring]="--trials 30 --inject-fault spring ${FAULTY[*]}"
    [fault_limit]="--trials 30 --inject-fault limit ${FAULTY[*]}"
)
PARTS=("$@")
[[ ${#PARTS[@]} -gt 0 ]] || PARTS=(normal wide fault_hold fault_spring fault_limit)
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
