#!/usr/bin/env bash
# Pre-1: is branching reproducible? Runs the same 50 development seeds REPETITIONS times with
# the pan turn of series 18, and once for each seed in IDENTIFIERS with other identifiers of
# the bodies, which shows how sensitive the outcomes are to rounding errors.
# Needs ROS and the workspace sourced; WORKERS, REPETITIONS and IDENTIFIERS as environment
# variables. An interrupted run continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/pre_1_repeat}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
RUN=(--trials 50 --workers "${WORKERS:-6}" --recovery pan-turn)
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
RUNS=()
for repetition in $(seq "${REPETITIONS:-2}"); do
    $E replan --output "$S/repetition_$repetition" "${RUN[@]}"
    RUNS+=("$S/repetition_$repetition")
done
$E compare --reference "${RUNS[0]}" --runs "${RUNS[@]:1}" > "$S/reproducibility.md"
$E summarize --runs "${RUNS[@]}" > "$S/outcomes.md"
cat "$S/reproducibility.md" "$S/outcomes.md"
[[ -n "${IDENTIFIERS:-}" ]] || exit 0
RUNS=()
for seed in $IDENTIFIERS; do
    $E replan --output "$S/identifiers_$seed" "${RUN[@]}" --identifier-seed "$seed"
    RUNS+=("$S/identifiers_$seed")
done
# Joint positions differ by rounding errors here, so only larger differences count.
$E compare --reference "$S/repetition_1" --runs "${RUNS[@]}" --tolerance 0.001 \
    > "$S/sensitivity.md"
cat "$S/sensitivity.md"
