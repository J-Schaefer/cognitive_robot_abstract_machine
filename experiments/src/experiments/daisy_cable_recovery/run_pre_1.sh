#!/usr/bin/env bash
# Pre-1: is branching reproducible? Runs the same 50 development seeds three times with
# the setup of series 18 (checked pan turn), then twice more with other identifiers of
# the bodies, which shows how sensitive the outcomes are to rounding errors.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An
# interrupted run continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/pre_1_reproducibility}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
RUN=(--trials 50 --workers "${WORKERS:-6}" --recovery pan-turn)
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
for repetition in 1 2 3; do
    $E replan --output "$S/repetition_$repetition" "${RUN[@]}"
done
for seed in 1 2; do
    $E replan --output "$S/identifiers_$seed" "${RUN[@]}" --identifier-seed "$seed"
done
$E compare --reference "$S/repetition_1" --runs "$S/repetition_2" "$S/repetition_3" \
    > "$S/reproducibility.md"
# Joint positions differ by rounding errors here, so only larger differences count.
$E compare --reference "$S/repetition_1" --runs "$S/identifiers_1" "$S/identifiers_2" \
    --tolerance 0.001 > "$S/sensitivity.md"
cat "$S/reproducibility.md" "$S/sensitivity.md"
