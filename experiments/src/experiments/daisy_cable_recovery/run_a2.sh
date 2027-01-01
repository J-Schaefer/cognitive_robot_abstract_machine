#!/usr/bin/env bash
# A2: what should the second attempt be? Repeats the 51 first attempts of A1 that failed at a wrist
# singularity (23 pan turns, 26 wrist flips, 2 planned paths) and tries each of four strategies
# next, the same one again included as the control.
# Also fills gaps of A1 with first attempts: the wrist turn on its 30 wrist singularities, and all
# four on the 2 stalls at rehang#1 after S6.
# Needs ROS and the workspace sourced. JOBS runs go on at once, each with WORKERS trials. An
# interrupted run continues where it stopped.
set -euo pipefail
S=${1:-experiments/results/daisy_cable_recovery/a2_second_strategy}
export CRAM_ORM_BUILD=never
export WORKERS=${WORKERS:-3}
JOBS=${JOBS:-4}
E="python -m experiments.daisy_cable_recovery"
OPTIONS="--task-variation wide --log-triggers-only --forearm-hanger-buffer 0.005 --forearm-gripper-buffer 0.010"
STRATEGIES="pan-turn wrist-flip planned-path wrist-turn"
mkdir -p "$S"
git describe --always --dirty > "$S/commit.txt"

second() { # <goal> <first strategy> <seeds it failed on>
    local strategy
    for strategy in $STRATEGIES; do
        echo "--output $S/second_${1/\#/_}/$2_$strategy --seeds $3 $OPTIONS" \
            "--force-recovery $2 $strategy --at-trigger $1"
    done
}

first() { # <goal> <strategy> <seeds> <options>
    echo "--output $S/first_${1/\#/_}/$2 --seeds $3 $OPTIONS $4 --force-recovery $2 --at-trigger $1"
}

# Runs that start together can trip over the database of the worlds they share, before any trial.
run_jobs() {
    xargs -P "$JOBS" -d '\n' -I LINE bash -c \
        "for try in 1 2 3; do $E replan LINE --workers $WORKERS && exit 0; sleep \$((RANDOM % 20)); done; exit 1"
}

{
    first grasp#3 wrist-turn "10 28 31 56 74 158 170 215 220 223 255 405 417 420 449 474 2002 2005 2025 2036 2073 2083 2127 2128 2169 2206 2237 2240 2242" ""
    first grasp#7 wrist-turn "34" ""
    for strategy in $STRATEGIES; do
        first rehang#1 "$strategy" "265 380" "--release-on-trigger"
    done
    second grasp#3 pan-turn "31 56 74 158 170 223 255 405 420 474 2002 2005 2036 2073 2083 2127 2128 2169 2206 2237 2240 2242"
    second grasp#7 pan-turn "34"
    second grasp#3 wrist-flip "10 28 31 74 158 170 220 223 255 405 417 420 474 2002 2005 2025 2036 2073 2083 2127 2128 2169 2206 2237 2240"
    second grasp#7 wrist-flip "34"
    second grasp#3 planned-path "220 2240"
} | run_jobs
if [ -f "$S/analyze.py" ]; then
    python "$S/analyze.py" > "$S/analysis.txt"
    cat "$S/analysis.txt"
fi
