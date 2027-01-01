# DAiSy cable demo: which recovery fixes which failure

A new series of experiments, in this order:
1. determine the exact recovery strategies,
2. build and test the replanning pipeline that chooses among them,
3. test the whole demo in simulation and on the real robot.

It starts from the results of `experiments.daisy_cable_replanning` (series 1 to 20) and
imports the parts it reuses from there: triggers, retreats, the pan turn, the workcell
noise. Results go to `experiments/results/daisy_cable_recovery/`, where every experiment has
a `notes.md` with its settings, results and open questions.

| level | starts from | question | experiments | state |
|---|---|---|---|---|
| Preparation | demo start | Which control rate and braking time? | Pre-0 control rate | implemented |
| | | Are runs and measurements reproducible? | Pre-1 branching | implemented |
| | | Do the monitors detect the right thing? | Pre-2 monitors | implemented |
| A. Strategies | trigger states, development seeds | Which strategy fixes which failure? | A1 | implemented |
| | | What should the second attempt be? | A2 | implemented |
| | | Which rules follow? | A4 | open |
| | | What fixes `regrasp#5`? | A3 | options implemented |
| B. Pipeline | held-out seeds | Does it choose and execute correctly? | B1 | open |
| C. Full demo | new seeds | Does it raise the completion rate? | C1, C2 | open |

| seed set | seeds | `--task-variation` | used by |
|---|---|---|---|
| development, normal | 0–199 | `post-placement` | Pre-0, Pre-1, Pre-2, level A |
| development, wide | 0–499 | `wide` | Pre-0, Pre-2, level A |
| development, added for A1 | 2000–2399 | `wide` | A1, to find more wrist singularities |
| held-out | 500–999 | `wide` | B1 |
| final | 1000–1999 | `wide` | C1 |

Only development seeds may decide anything: settings, thresholds, strategies and rules. Held-out
and final seeds run once, with everything fixed.

## Files

| file | what it holds |
|---|---|
| `goals.py` | `DemoGoal`, `DemoGoalTracker`: naming goals and counting their attempts |
| `monitors.py` | the new monitors and triggers, and `TriggerObservation`, which observes without stopping |
| `records.py` | `TriggerRecord`, `RecoveryTrialRecord`, `TrialOutcome`, and the recorder |
| `interventions.py` | early turn, early release, release on trigger (S6), wrist angle recovery |
| `recovery_guard.py` | what stops a retrace or a recovery that stalls or comes too close |
| `reachability.py` | whether any configuration reaches a goal without a collision |
| `forced_recovery.py` | trying chosen strategies on one goal, and recording what became of them |
| `faults.py` | `FaultInjection`, `CauseRemoval` |
| `trials.py` | `TrialSettings`, `RecoveryTrial` (one run), `RecoveryRun` (many, one database) |
| `comparison.py` | comparing runs at their triggers |
| `diagnosis.py` | `StallDiagnosis`: the one cause of a stall, from the recorded values |
| `monitor_evaluation.py` | false alarms, missed failures, cause labels |
| `run_pre_0.sh`, `run_pre_1.sh`, `run_pre_2.sh` | the preparation experiments |
| `run_a3_forearm_buffer.sh` | A3, step 1: the buffer zone between each forearm and its own gripper |
| `run_a3_pan_turn.sh` | A3, intermediate test: the pan turn with 8 and 10 mm |
| `run_a3_release.sh` | A3, step 2: S6 on the stalls with both hands on the cable |
| `run_a3_wrist_buffer.sh` | A3, addition: a buffer zone between the wrists and the hanger |
| `run_a1.sh` | A1: S0 to S5 on 100 states |
| `run_a2.sh` | A2: four strategies after each first attempt of A1 that failed at a wrist singularity |

## Running

```bash
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
cd <repository root>
# once, and after every change of a recorded dataclass
python scripts/regenerate_all_orm.py

E="python -m experiments.daisy_cable_recovery"
S=experiments/results/daisy_cable_recovery/my_run
$E trial --number 0 --seed 0 --directory /tmp/trial --recovery pan-turn    # one trial
$E replan --output $S/a --trials 50 --workers 6 --recovery pan-turn        # many
$E replan --output $S/b --seeds 3 25 44 --recovery pan-turn --early-release
$E compare --reference $S/a --runs $S/b
$E summarize --runs $S/a $S/b
python -m experiments.trial_review $S/a/trials.sqlite                      # look at them
```

- `replan` hands every option it does not know to the trials; `trial --help` lists them.
- An interrupted `replan` continues where it stopped. It refuses to add trials with other
  options to a run.
- Collision avoidance is always on except in homing, and a trial always ends on a
  collision violation or after 5 s without progress.

> [!WARNING]
> Do not edit the package while a run goes on. Every trial imports it anew.

### Options of a trial

| option | effect |
|---|---|
| `--recovery none\|pan-turn\|wrist-angle` | `pan-turn` is the setup of series 18: stop on a stall or near contact, retrace the motion, checked pan turn, once per goal |
| `--stagnation-timeout 1.5` | seconds without progress until a goal stalls |
| `--contact-distance 0.001` | distance in metres that counts as near contact |
| `--goal-time-limit 90` | seconds after which a goal is stopped to recover it, however it moves |
| `--turn-before regrasp#2` | pan turn of the goal's arm before the goal, without a trigger |
| `--early-release` | the first gripper opens right after the second one closed; the goals that follow allow replanning |
| `--release-on-trigger` | S6: `regrasp#5` to `#10` are recovered as well, see *Releasing a hand* |
| `--forearm-hanger-buffer 0.01` | buffer zone of both forearms to post and hanger; the grippers keep 2 mm |
| `--forearm-gripper-buffer 0.008` | buffer zone of each forearm to the gripper of the same arm, 5 mm by default |
| `--wrist-hanger-buffer 0.005` | buffer zone of the first wrist link and the gripper base of both arms to post and hanger |
| `--force-recovery STRATEGY [STRATEGY]` | S1 to S5 on the goal of `--at-trigger`, one per trigger that stops it, see *Forcing a strategy* |
| `--on-unreachable-goal recover\|stop\|retrace-and-stop` | what `--force-recovery` does if no configuration reaches the goal |
| `--log-triggers-only` | S0: every monitor records when it fires and stops nothing; with `--release-on-trigger` it still stops the goals with both hands on the cable |
| `--inject-fault KIND JOINT GOAL` | `hold`, `spring` or `limit` on a joint while the goal runs |
| `--remove-cause NAME [NAME]` | at the stall, removes the limit and fault of a joint, or the buffer zone of two bodies |
| `--at-trigger GOAL` | the goal `--force-recovery`, `--remove-cause` and `--recovery wrist-angle` act on |
| `--identifier-seed 0` | see *Reproducibility* |
| `--task-variation wide` | the wide workcell noise of series 19 |
| `--control-rate 80` | how often per simulated second the controller commands the arms |
| `--braking-time 0.36` | seconds a joint takes to brake from its velocity limit |
| `--ticks-per-sample` | how many ticks apart the world is recorded; by default a sample every 0.25 s, which is 20 ticks at 80 Hz |

## How it works

### Control settings

A trial runs with the rate and the braking time of the real DAiSy (`daisy_velocity.py`): 80 Hz
and 0.36 s. `replan` writes both into the options of every trial, so the records tell them and a
run cannot be continued with others.

Up to commit `ac1f8e4b50` the simulation ran at 20 Hz with 0.1 s. Arms then close several
millimetres within one tick, which a small buffer zone cannot stop. Results from before and after
cannot be compared.

> [!NOTE]
> `--control-rate 20 --braking-time 0.1` brings back the old controller, not the old hand-over
> pose. Check out the commit in a run's `commit.txt` to repeat it. The first A3
> and Pre-2 ran with it.

### Hand-over pose

`CableRegraspAction` hands the cable over at a point fixed to the root of the robot: 0.3 m in
front and 0.6 m to the left for DAiSy. Up to `ac1f8e4b50` the point followed the yaw of the post
around the robot, out of the reach of the left arm below about -0.10 rad.

### Goal names

A goal is named by its place in the plan, such as `regrasp#5`, and counts its attempts.
This differs from series 1 to 20, which gave a goal that ran again after a recovery the
next number:

| series 18 to 20 | here |
|---|---|
| stuck again at `rehang#2` after a recovery at `rehang#1` | `rehang#1`, attempt 2 |
| stuck again at `grasp#4` after a recovery at `grasp#3` | `grasp#3`, attempt 2 |

The names of runs without a recovery are the same in both. The pan turn is therefore weak
at **`rehang#1`**; `rehang#2` is where its second attempt was counted.

### Reproducibility

Two runs of series 18 and 20 with the same seeds ended differently in 4 of 200 trials, and
the source was not found. It is the random identifiers of the world's bodies:
- They order the two bodies of every checked pair and the pairs themselves, which changes
  the controller's input by rounding errors (1e-12 rad and less).
- A later goal can amplify that to a different path. Seeds 31 and 91 did.

Trials now draw the identifiers from a seeded generator (`reproducible_identifiers`), so
the same options give the same trial, bit for bit, whatever else the machine does.

> [!NOTE]
> This makes a run repeatable, not robust. A seed on the edge still ends one way or the
> other depending on `--identifier-seed`. Repeating a branch with the same identifiers
> says nothing about that; repeat it with other ones to measure the spread.

### Branching

A branch runs the demo again from the start with one option changed. Runs without
recovery, with `--log-triggers-only` and with `--recovery pan-turn` are bit-identical up
to the first trigger that stops a goal (checked at every tick for seeds 0, 3 and 176).
`compare` checks it for every seed: the column *same state at first stop* counts the valid
branches.

### Records

`trials.sqlite` of a run holds, besides the recordings for `trial_review`, one
`RecoveryTrialRecord` per trial: options, outcome from a fixed list, failing goal and
attempt, close pairs at the end, and one `TriggerRecord` per trigger with goal, attempt,
monitor and setting, time, exact positions of both arms, close pairs, closed grippers,
what the cable is attached to, and the joints at fault. A `TrialMeasurements` per trial holds
its computing time and the smallest distance of every pair that came near its buffer zone.

### Monitors

| monitor | fires when |
|---|---|
| stalling | no progress for the timeout, optionally only while elbow and wrist stand still |
| stalling clear of collisions | the same with no pair inside its buffer zone |
| near contact | a pair is closer than the distance |
| wrist singularity | over 1 s, wrist_1 and wrist_3 turn at least 0.10 rad each so that they cancel out, with wrist_2 within 0.1 rad of 0 or ±π |
| goal time limit | the goal runs for 90 s; the longest of 29479 reached goals took 62 s |
| oscillation | no progress for the timeout while a joint covers more than 0.05 rad in 1 s and its net movement is less than half of that |
| joints not following | over 1 s, a joint moves 0.05 rad more or less than commanded |

The joint limits blocking a stalled goal come from Giskard's
`find_blocked_position_limits`. The 0.1 rad of wrist_2 come from series 12.

- **Oscillation** needs a long path with little net movement of the same joint; a long path
  alone is normal motion. Both are recorded per joint. The half is a first guess.
- **Wrist singularity** is only observed. It is left out of the false alarms and of the diagnosis,
  which looks at the wrist angle at the stall instead.
- **Joints not following** keeps 0.05 rad in simulation and is set again for C2.
- **Near contact** is compared at 1, 2, 3, 5 and 10 mm. The recovery triggers at
  `--contact-distance`, 1 mm by default. That is the choice for simulation, level A included; it has
  to be reconsidered before C2 on the real robot.

Joints not following reads the command from the velocity in the world state. That is the
command in simulation; on the real robot it has to be checked first (C2).

### Releasing a hand (S6)

Once a trigger fires while both hands hold the cable, the hand the cable is not attached to
opens, the moving arm retraces its motion, and the regrasp ends early:

| the cable is in | the demo goes on with |
|---|---|
| the second hand (right) | the rehang; the rest of the regrasp is skipped |
| the first hand (left) | the regrasp again, at most three in all |

The simulation attaches the cable to the second hand as soon as it closed, so only the
first case happens there. The second one needs the grip confirmation of C2.

### Forcing a strategy

| | `--force-recovery` | after the retrace |
|---|---|---|
| S0 | leave it out, with `--log-triggers-only` | nothing stops the goal |
| S1 | `pan-turn` | half a turn of the shoulder pan towards the limit further away, or the other way if that collides |
| S2 | `elbow-flip` | the elbow bent the other way |
| S3 | `wrist-flip` | the second wrist joint bent the other way, with the tool where it was |
| S4 | `planned-path` | a path OMPL plans to a configuration that reaches the goal |
| S5 | `retry` | nothing, the goal runs again |
| wrist turn | `wrist-turn` | without a retrace: wrist_2 turned to 0.5 rad from its singular angle where the goal was stopped |

A stall, near contact or the time limit stops the goal of `--at-trigger`. The arm retraces the whole motion, the
strategy runs along a checked path, and the goal runs again. With several strategies, each further
trigger at the same goal runs the next one. A strategy whose path is refused hands over to the next one
at once. Other recoveries, such as `--release-on-trigger`, only
act on the goals before, and nothing recovers a goal afterwards. Each stage gets 100 s more per
strategy before its time limit.

- **After a wrist turn** the next strategy retraces the whole motion, back to where the goal first
  started, not only to where it was stopped.
- **A refused path** is recorded, and the next strategy starts where the arm is, without running the goal
  in between. If the arm has retraced already, it does not retrace again. After the last strategy the goal
  runs again, as in S5; reaching it then is not the merit of the refused strategy. Up to
  `9cba379bca` the goal also ran again between two strategies.
- **Both flips** come from closed formulas (`arm_kinematics.py`), with the lengths of the arm read
  from the model.
- **Unreachable goal:** at the trigger, all configurations of the arm that reach the goal are computed
  and checked for collisions. The record tells how many are free. `--on-unreachable-goal` ends the trial
  if there is none. The tolerance of the goal is not used, so the check is a little too strict at the
  very edge of the reach.

### Watching a recovery

Collision avoidance leaves the arm alone while it retraces and recovers, so Giskard reports no
violation there. These monitors take its place:

| monitor | what happens |
|---|---|
| no progress for `--stagnation-timeout` while every joint stands still | the recovery is stopped; if another strategy is left, the arm backs out along the same path and the goal runs again, otherwise the trial ends |
| a pair comes closer than `--contact-distance` that was not at the start | the same |
| a contact | the trial ends as a collision violation |

A joint that is held back stops the path at the next waypoint, so the arm leaves the checked path by
about the spacing of the waypoints, 0.1 rad, before it stalls.

The retrace passes states 0.01 rad apart. Replaying every control cycle, as in series 18, would
make the arm stand still for as long as the stall had lasted, which counts as a stall.

> [!NOTE]
> The retrace of S6 is not watched, so its trials stay those of A3. It has to be before B1.

### Attempts

`trials.sqlite` holds one `RecoveryAttempt` per strategy tried: the goal and time, the result of
the path check, which goal configuration was chosen (1 is the opposite direction of a pan turn), how
it ended, what stopped the recovery, the smallest distance of the arm, how far each joint turned, and
how many further goals were reached before the next trigger.

### Diagnosis

`StallDiagnosis.from_stall` names one cause per stall, the first that applies:

| cause | applies if |
|---|---|
| joint restriction | the position limit of a joint blocks the goal, or a joint did not follow its commands earlier in the same attempt |
| collision avoidance | a pair is more than 0.1 mm inside its buffer zone |
| wrist singularity | wrist_2 is within 0.1 rad of 0 or ±π |
| unknown | none of the others |

The order matters: a joint that is held back also drives the arm into buffer zones, and an arm that
a buffer zone holds may end with a singular wrist. The text of a diagnosis lists the values behind
it. It needs only the recorded triggers, so it works on every database of this experiment.

> [!NOTE]
> Joint restrictions are known only with `--log-triggers-only`: a trigger that stops its goal does not
> record the blocking limits, and the monitor of lagging joints does not run then. "Out of reach" is
> planned as a further cause and not built yet.

### Faults

A fault is measured from where the joint is when its goal first starts, and lasts until the goal
ends, also while it is recovered. `hold` stops the joint, `spring` stops it gradually within 0.3 rad (free on
the way back), and `limit` puts its position limits 0.1 rad to either side.

During a recovery the two groups of faults differ:

| | while retracing | afterwards | known to the planner and the path checks |
|---|---|---|---|
| snag (`hold`, `spring`) | the joint is free, as if backing out loosened the cable guide | acts again | no |
| joint limit (`limit`) | stays, the path lies within it | stays | yes |

Before A1, faults were off during a recovery. No earlier experiment had both, except the wrist test
of `label-causes`.

The cable guide of the real robot gets tangled around the wrist late in the demo, when wrist_2
or wrist_3 turns. Pre-2 therefore holds back `right_wrist_2_joint` in `rehang#1` and
`right_wrist_3_joint` in `rehang#0`, each in half of the 30 trials per kind.

### Cause labels

`label-causes` repeats every stalled trial of a log-only run once per suspect: the buffer
zone of each pair inside it, each joint at a limit or with a fault, and the wrist
singularity if wrist_2 stands at a singular angle. The cause is removed on the tick the stall is seen, so
the repetition is the same trial up to there. The true cause is the one whose removal
reaches the goal. If none does, it is the buffer zone of a pair that touches without it:
avoidance did hold the arm, and rightly.

For the wrist singularity, the goal is restarted with wrist_2 0.5 rad off instead.

> [!NOTE]
> Restarting the goal is a change of its own, so a confirmed wrist singularity next to
> another confirmed cause is weak evidence.

## Preparation experiments

- `run_pre_0.sh` runs 50 normal and 50 wide seeds without a recovery at 80, 50 and 20 Hz with
  braking times from 0.01 to 0.36 s.
- `run_pre_1.sh` runs 50 seeds twice with the setup of series 18; `REPETITIONS` and
  `IDENTIFIERS` ask for more repetitions, or for some with other identifiers.
- `run_pre_2.sh` observes all monitors on the wide seeds 200 to 499 and on the trials with a fault,
  takes the normal seeds and the wide seeds 0 to 199 from A3, then labels the causes. Every setting
  to compare runs in the same trial:
  stalling at 1.5, 3 and 4.5 s with and without waiting for the joints, near contact at 1,
  2, 3, 5 and 10 mm, wrist turns of 0.05, 0.10 and 0.15 rad.

## A1: which strategy fixes which failure

`run_a1.sh` runs S1 to S5 on 100 states; S0 is the trial that found the state.

| states | goal | from |
|---|---|---|
| 30 | `regrasp#2`, collision avoidance | Pre-2, 22 wide and 8 normal |
| 10 | `rehang#0`, collision avoidance with a flipped wrist | A3 step 2, after S6 |
| 30 | `grasp#3` and `grasp#7`, wrist singularity | Pre-2 has 17, the rest from wide seeds 2000–2399 |
| 30 | `rehang#0` and `rehang#1`, wrist fault | Pre-2, 5 per kind and joint |

- **Success** is reaching the goal without a violation. A strategy whose path was refused did not
  succeed, even if the goal is then reached.
- **The faults are judged on their own,** since they last and hardly any strategy can reach the goal:
  good is a safe stop without a violation, a turn or a flip. Snags and joint limits are counted
  separately.
- 20 states run again with `--identifier-seed` 1 and 2, to see how often the outcome flips.
- **Decision:** if choosing the best strategy per state gains less than 5 points over the best single
  one, a fixed ladder is used instead of a diagnosis.

## A2: what should the second attempt be

`run_a2.sh` repeats the 51 first attempts of A1 that failed at a wrist singularity (23 pan turns, 26
wrist flips, 2 planned paths) and tries S1, S3, S4 and the wrist turn next. The same strategy again is the
control. It also runs the first attempts A1 was missing: the wrist turn on the 30 singularities, and all
four on the 2 stalls at `rehang#1` after S6.

The failed pan turns and wrist flips come from the same 30 seeds, so they are reported separately and the
intervals resample whole seeds.
