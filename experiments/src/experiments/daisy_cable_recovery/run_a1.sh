#!/usr/bin/env bash
# A1: which strategy fixes which failure? Forces S1 to S5, one per trial, on 100 states in which a
# trigger stops a goal: 30 stalls at regrasp#2, 10 at rehang#0 after S6, 30 at a wrist singularity
# and 30 with a wrist fault, 5 per kind and joint. Nothing recovers a goal afterwards.
# S0 is the trial that found the state: Pre-2, A3 step 2, or the 400 new wide seeds run here to find
# more wrist singularities. 20 of the states run again, S0 included, with two more sets of
# identifiers.
# Needs ROS and the workspace sourced. JOBS runs go on at once, each with WORKERS trials. An
# interrupted run continues where it stopped.
set -euo pipefail
R=experiments/results/daisy_cable_recovery
S=${1:-$R/a1_first_strategy}
export CRAM_ORM_BUILD=never
export WORKERS=${WORKERS:-3}
JOBS=${JOBS:-4}
E="python -m experiments.daisy_cable_recovery"
OBSERVE="--log-triggers-only --forearm-hanger-buffer 0.005 --forearm-gripper-buffer 0.010"
STRATEGIES="pan-turn elbow-flip wrist-flip planned-path retry"
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"

job() { # <run> <seeds> <options>: one line per run, read by run_jobs
    echo "--output $S/$1 --seeds $2 $3"
}

states() { # <name> <goal> <options> <seeds> <seeds that also run with other identifiers>
    local name=$1 goal=$2 options="$3 $OBSERVE" seeds=$4 repeated=$5 strategy identifiers
    for strategy in $STRATEGIES; do
        job "$name/$strategy" "$seeds" "$options --force-recovery $strategy --at-trigger $goal"
    done
    [ -z "$repeated" ] && return
    for identifiers in 1 2; do
        job "$name/none_identifiers_$identifiers" "$repeated" \
            "$options --identifier-seed $identifiers"
        for strategy in $STRATEGIES; do
            job "$name/${strategy}_identifiers_$identifiers" "$repeated" \
                "$options --identifier-seed $identifiers --force-recovery $strategy --at-trigger $goal"
        done
    done
}

run_jobs() {
    xargs -P "$JOBS" -d '\n' -I LINE bash -c "$E replan LINE --workers $WORKERS"
}

singular() { # <goal>: the new seeds that stall there at a wrist singularity, 13 at most
    $E list-stalls --runs "$S/wide_2000_2399" --goal "$1" --cause "wrist singularity" \
        | tail -1 | tr ' ' '\n' | head -13 | tr '\n' ' '
}
# On its own first, which also stores the world the runs share.
# shellcheck disable=SC2086
$E replan --output "$S/wide_2000_2399" --first-seed 2000 --trials 400 \
    --workers $((JOBS * WORKERS)) --task-variation wide $OBSERVE

# The seeds are spread evenly over those Pre-2 and A3 found, in proportion of wide and normal ones.
{
    states regrasp_2_wide regrasp#2 "--task-variation wide" \
        "1 23 47 59 66 87 96 104 109 141 180 198 204 213 231 251 293 310 338 379 432 461" "1 87 180 293"
    states regrasp_2_normal regrasp#2 "--task-variation post-placement" \
        "5 28 50 74 93 105 134 158" "5 93"
    states rehang_0_wide rehang#0 "--task-variation wide --release-on-trigger" \
        "9 57 117 163 206 252 316 423 465" "9"
    states rehang_0_normal rehang#0 "--task-variation post-placement --release-on-trigger" "31" "31"
    for kind in hold spring limit; do
        states "${kind}_wrist_2" rehang#1 \
            "--task-variation post-placement --inject-fault $kind right_wrist_2_joint rehang#1" \
            "2 11 20 22 24" "2"
        states "${kind}_wrist_3" rehang#0 \
            "--task-variation post-placement --inject-fault $kind right_wrist_3_joint rehang#0" \
            "54 57 60 65 67" "54"
    done
    states grasp_3 grasp#3 "--task-variation wide" \
        "10 28 31 56 74 158 170 215 220 223 255 405 417 420 449 474 $(singular grasp#3)" \
        "10 74 220 405 449 474"
    states grasp_7 grasp#7 "--task-variation wide" "34" ""
} | run_jobs
if [ -f "$S/analyze.py" ]; then
    python "$S/analyze.py" > "$S/analysis.txt"
    cat "$S/analysis.txt"
fi
