#!/usr/bin/env bash
# A3, addition: does a buffer zone of 5 mm between the first wrist link and the gripper base of both
# arms and the post and hanger help? Repeats the 200 wide seeds of A3 with it; everything else is as
# in wide_gripper_10mm there. Not used in A1.
# Needs ROS and the workspace sourced; WORKERS as an environment variable.
set -euo pipefail
R=experiments/results/daisy_cable_recovery
S=${1:-$R/a3_wrist_hanger_buffer}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
$E replan --output "$S/wide_wrist_5mm" --first-seed 0 --trials 200 --workers "${WORKERS:-6}" \
    --task-variation wide --log-triggers-only --forearm-hanger-buffer 0.005 \
    --forearm-gripper-buffer 0.010 --wrist-hanger-buffer 0.005
$E summarize --runs "$R/a3_forearm_gripper_buffer/wide_gripper_10mm" "$S/wide_wrist_5mm" \
    > "$S/outcomes.md"
cat "$S/outcomes.md"
