#!/usr/bin/env bash
# A3, step 2: does releasing one hand (S6) solve the stalls with both hands on the cable, and what
# fails afterwards? Runs S6 on the 94 wide and 6 normal development seeds that stall at regrasp#5,
# #6 or #8 in the repeated Pre-2. No other recovery, so a trial ends at its next failure, which every
# monitor observes.
# Needs ROS and the workspace sourced; WORKERS as an environment variable. An interrupted run
# continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/a3_release_on_trigger}
export CRAM_ORM_BUILD=never
E="python -m experiments.daisy_cable_recovery"
declare -A SEEDS=(
    [wide]="3 9 14 17 25 33 35 44 45 57 60 65 69 75 79 81 83 85 86 111 113 117 121 127 129 135 136 142 145 148 149 152 156 162 163 164 166 176 182 186 190 193 195 205 206 219 221 225 236 239 252 263 265 267 282 284 285 288 297 306 313 316 317 336 337 344 345 353 380 394 407 413 416 421 423 425 429 443 444 445 448 450 451 452 464 465 466 467 471 472 476 482 483 487"
    [post-placement]="10 31 56 79 101 176"
)
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"
for variation in post-placement wide; do
    # shellcheck disable=SC2086
    $E replan --output "$S/$variation" --seeds ${SEEDS[$variation]} \
        --workers "${WORKERS:-6}" --task-variation "$variation" --log-triggers-only \
        --release-on-trigger --forearm-hanger-buffer 0.005 --forearm-gripper-buffer 0.010
done
$E summarize --runs "$S/post-placement" "$S/wide" > "$S/outcomes.md"
cat "$S/outcomes.md"
