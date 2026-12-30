"""
The command line of the DAiSy cable replanning experiment.
"""

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

from experiments.daisy_cable_replanning.curation import KeptDatabase
from experiments.daisy_cable_replanning.elbow_flip import ElbowFlipSettings
from experiments.daisy_cable_replanning.joint_state_browser import JointStateBrowser
from experiments.daisy_cable_replanning.joint_state_metrics import (
    SeriesJointStateMetrics,
)
from experiments.daisy_cable_replanning.replanning import (
    ReplanningParameters,
    StallWatchedJoints,
)
from experiments.daisy_cable_replanning.replanning_strategies import RetractTarget
from experiments.daisy_cable_replanning.shoulder_pan_turn import (
    ShoulderPanTurnSettings,
)
from experiments.daisy_cable_replanning.summary import (
    ExperimentOutcome,
    ReplanningComparison,
)
from experiments.daisy_cable_replanning.trials import (
    CableDemoExperiment,
    CableDemoTrial,
    Command,
    TaskVariation,
    TrialFiles,
    TrialOption,
    TrialRecording,
)
from experiments.daisy_cable_replanning.video import ReplanningVideo
from experiments.trial_review.database import DatabaseFileName
from experiments.trial_review.world_view import restart_with_egl_rendering

# %% command line


def run_from_command_line() -> None:
    """
    Run the command the command line names.
    """
    arguments = _parser().parse_args()
    match arguments.command:
        case Command.RECORD | Command.REPLAN:
            CableDemoExperiment(
                output_directory=arguments.output,
                trials=arguments.trials,
                first_seed=arguments.first_seed,
                workers=arguments.workers,
                task_variation=arguments.task_variation,
                illegal_joint_states=arguments.illegal_joint_states,
                collision_avoidance=arguments.collision_avoidance,
                replans_on_stagnation=arguments.replans_on_stagnation,
                replans_on_contact=arguments.replans_on_contact,
                retract_target=arguments.retract_target,
                elbow_flip=_elbow_flip(arguments),
                shoulder_pan_turn=_shoulder_pan_turn(arguments),
                replanning_parameters=_replanning_parameters(arguments),
                removes_duplicate_poses=arguments.removes_duplicate_poses,
                duplicate_tolerance=arguments.duplicate_tolerance,
                ticks_per_sample=arguments.ticks_per_sample,
            ).run()
        case Command.SUMMARIZE:
            _summarize(arguments)
        case Command.JOINT_STATES:
            print(
                SeriesJointStateMetrics.of(
                    series_directory=arguments.series,
                    rounds=arguments.rounds,
                    extra_databases=arguments.extra_databases,
                    tolerance=arguments.duplicate_tolerance,
                    trigger_distance=ReplanningParameters.trigger_distance,
                ).describe()
            )
        case Command.VIDEO:
            print(_video(arguments).record())
        case Command.BROWSE:
            restart_with_egl_rendering()
            sys.exit(JointStateBrowser.run(arguments.recorded, arguments.permanent))
        case Command.TRIAL:
            _trial(arguments).run()


def _summarize(arguments: Namespace) -> None:
    """
    Print the summary of the experiment, and its comparison with the baseline if one is
    given.
    """
    outcome = ExperimentOutcome.load(arguments.output)
    print(outcome.describe())
    if arguments.baseline is not None:
        print("\ncompared with the baseline:")
        print(
            ReplanningComparison(
                baseline=ExperimentOutcome.load(arguments.baseline),
                replanning=outcome,
            ).describe()
        )


def _video(arguments: Namespace) -> ReplanningVideo:
    """
    :return: The comparison video the arguments of the :attr:`Command.VIDEO` command
        describe.
    """
    return ReplanningVideo(
        output_directory=arguments.output,
        seed=(
            arguments.seed
            if arguments.seed is not None
            else ReplanningVideo.first_improved_seed(
                baseline=ExperimentOutcome.load(arguments.baseline),
                replanning=ExperimentOutcome.load(arguments.replanning),
            )
        ),
        illegal_joint_states=arguments.illegal_joint_states,
        collision_avoidance=arguments.collision_avoidance,
        replans_on_stagnation=arguments.replans_on_stagnation,
        replans_on_contact=arguments.replans_on_contact,
        retract_target=arguments.retract_target,
        elbow_flip=_elbow_flip(arguments),
        shoulder_pan_turn=_shoulder_pan_turn(arguments),
        replanning_parameters=_replanning_parameters(arguments),
    )


def _trial(arguments: Namespace) -> CableDemoTrial:
    """
    :return: The trial the arguments of the :attr:`Command.TRIAL` command describe.
    """
    return CableDemoTrial(
        number=arguments.number,
        seed=arguments.seed,
        files=TrialFiles(directory=arguments.directory, number=arguments.number),
        task_variation=arguments.task_variation,
        illegal_joint_states=arguments.illegal_joint_states,
        video=arguments.video,
        collision_avoidance=arguments.collision_avoidance,
        replans_on_stagnation=arguments.replans_on_stagnation,
        replans_on_contact=arguments.replans_on_contact,
        replans_on_stall_clear_of_collisions=(
            arguments.replans_on_stall_clear_of_collisions
        ),
        retract_target=arguments.retract_target,
        elbow_flip=_elbow_flip(arguments),
        shoulder_pan_turn=_shoulder_pan_turn(arguments),
        replanning_parameters=_replanning_parameters(arguments),
        recording=(
            TrialRecording(ticks_per_sample=arguments.ticks_per_sample)
            if arguments.records
            else None
        ),
    )


def _replanning_parameters(arguments: Namespace) -> ReplanningParameters:
    """
    :return: The replanning parameters the arguments set, the defaults otherwise.
    """
    return ReplanningParameters(
        stall_watched_joints=arguments.stall_watched_joints,
        joint_standstill_velocity=arguments.joint_standstill_velocity,
        contact_trigger_distance=arguments.contact_trigger_distance,
    )


def _elbow_flip(arguments: Namespace) -> ElbowFlipSettings | None:
    """
    :return: How the arguments recover a stuck motion by an elbow flip, or ``None`` if
        they do not.
    """
    if not arguments.flips_elbow:
        return None
    return ElbowFlipSettings(
        retraces=arguments.retraces,
        joint_limit_margin=arguments.joint_limit_margin,
        avoids_collisions=arguments.flips_with_collision_avoidance,
    )


def _shoulder_pan_turn(arguments: Namespace) -> ShoulderPanTurnSettings | None:
    """
    :return: How the arguments recover a stuck motion by turning the shoulder pan joint,
        or ``None`` if they do not.
    """
    if not arguments.turns_shoulder_pan:
        return None
    return ShoulderPanTurnSettings(
        avoids_collisions=arguments.turns_with_collision_avoidance,
        tries_opposite_direction=arguments.tries_opposite_direction,
    )


def _parser() -> ArgumentParser:
    """
    :return: The parser of the command line.
    """
    parser = ArgumentParser(
        description="Repeated runs of the DAiSy cable demo, recording illegal joint "
        "states and replanning around them."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    record = commands.add_parser(Command.RECORD, help="record illegal joint states")
    replan = commands.add_parser(
        Command.REPLAN, help="replan around recorded illegal joint states"
    )
    for experiment in (record, replan):
        experiment.add_argument("--output", type=Path, required=True)
        experiment.add_argument("--trials", type=int, default=100)
        experiment.add_argument("--first-seed", type=int, default=0)
        experiment.add_argument("--workers", type=int, default=2)
        experiment.add_argument(
            TrialOption.COLLISION_AVOIDANCE,
            action="store_true",
            help="let Giskard avoid collisions in every stage but homing",
        )
        experiment.add_argument(
            "--keep-duplicate-poses",
            dest="removes_duplicate_poses",
            action="store_false",
            help="write every logged state into the database, also those repeating "
            "an earlier pose",
        )
        experiment.add_argument(
            "--duplicate-tolerance",
            type=float,
            default=CableDemoExperiment.duplicate_tolerance,
            help="largest joint difference in radians at which two states count as "
            f"the same pose (default: {CableDemoExperiment.duplicate_tolerance})",
        )
        experiment.add_argument(
            TrialOption.TICKS_PER_SAMPLE,
            type=int,
            default=CableDemoExperiment.ticks_per_sample,
            help="how many ticks apart the trials record the world for review in "
            f"<output>/{DatabaseFileName.TRIALS} (default: "
            f"{CableDemoExperiment.ticks_per_sample})",
        )
    record.set_defaults(
        illegal_joint_states=[],
        replans_on_stagnation=False,
        retract_target=None,
        flips_elbow=False,
        stall_watched_joints=None,
        joint_standstill_velocity=ReplanningParameters.joint_standstill_velocity,
        replans_on_contact=False,
        contact_trigger_distance=ReplanningParameters.contact_trigger_distance,
        turns_shoulder_pan=False,
        turns_with_collision_avoidance=False,
        tries_opposite_direction=False,
        flips_with_collision_avoidance=False,
    )
    trigger = replan.add_mutually_exclusive_group(required=True)
    trigger.add_argument(
        TrialOption.ILLEGAL_JOINT_STATES,
        type=Path,
        nargs="+",
        default=[],
        help="replan motions that come close to these illegal joint states",
    )
    trigger.add_argument(
        TrialOption.ON_STAGNATION,
        dest="replans_on_stagnation",
        action="store_true",
        help="replan motions that stop approaching their target; use with "
        f"{TrialOption.COLLISION_AVOIDANCE}",
    )

    summarize = commands.add_parser(
        Command.SUMMARIZE, help="summarize a finished experiment"
    )
    summarize.add_argument("--output", type=Path, required=True)
    summarize.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="output of the experiment of the same seeds without replanning",
    )

    joint_states = commands.add_parser(
        Command.JOINT_STATES, help="count the illegal joint states of a series"
    )
    joint_states.add_argument(
        "--series", type=Path, required=True, help="output directory of run_series.sh"
    )
    joint_states.add_argument("--rounds", type=int, required=True)
    joint_states.add_argument(
        "--extra-databases",
        type=Path,
        nargs="*",
        default=[],
        help="databases of earlier series the replanning used",
    )
    joint_states.add_argument(
        "--duplicate-tolerance",
        type=float,
        default=CableDemoExperiment.duplicate_tolerance,
    )

    video = commands.add_parser(
        Command.VIDEO, help="record one seed with and without replanning"
    )
    video.add_argument("--output", type=Path, required=True)
    video_trigger = video.add_mutually_exclusive_group(required=True)
    video_trigger.add_argument(
        TrialOption.ILLEGAL_JOINT_STATES, type=Path, nargs="+", default=[]
    )
    video_trigger.add_argument(
        TrialOption.ON_STAGNATION, dest="replans_on_stagnation", action="store_true"
    )
    video.add_argument(TrialOption.COLLISION_AVOIDANCE, action="store_true")
    video.add_argument(
        TrialOption.SEED,
        type=int,
        default=None,
        help="seed to record; by default the first seed that completed without any "
        "collision in --replanning and not in --baseline",
    )
    video.add_argument("--baseline", type=Path, default=None)
    video.add_argument("--replanning", type=Path, default=None)

    browse = commands.add_parser(
        Command.BROWSE, help="choose recorded illegal joint states to keep"
    )
    browse.add_argument(
        "--recorded", type=Path, default=None, help="recorded file to load at once"
    )
    browse.add_argument(
        "--permanent",
        type=Path,
        default=KeptDatabase.DAISY_CABLE_WORKCELL.value,
        help="permanent file to compare with and save to",
    )

    trial = commands.add_parser(Command.TRIAL, help="run the demo once")
    trial.add_argument(TrialOption.NUMBER, type=int, required=True)
    trial.add_argument(TrialOption.SEED, type=int, required=True)
    trial.add_argument(TrialOption.DIRECTORY, type=Path, required=True)
    trial.add_argument(
        TrialOption.ILLEGAL_JOINT_STATES, type=Path, nargs="+", default=[]
    )
    trial.add_argument(TrialOption.VIDEO, type=Path, default=None)
    for command in (record, replan, trial):
        command.add_argument(
            TrialOption.TASK_VARIATION,
            type=TaskVariation,
            choices=list(TaskVariation),
            default=TaskVariation.POST_PLACEMENT,
            help="how far the trials vary the task around the nominal demo "
            f"(default: {TaskVariation.POST_PLACEMENT})",
        )
    trial.add_argument(
        TrialOption.RECORD,
        dest="records",
        action="store_true",
        help="record the trial for review into trial_NNN.recording.json in the "
        "directory",
    )
    trial.add_argument(
        TrialOption.TICKS_PER_SAMPLE, type=int, default=TrialRecording.ticks_per_sample
    )
    trial.add_argument(TrialOption.COLLISION_AVOIDANCE, action="store_true")
    trial.add_argument(
        TrialOption.ON_STAGNATION, dest="replans_on_stagnation", action="store_true"
    )
    trial.add_argument(
        TrialOption.ON_STALL_CLEAR_OF_COLLISIONS,
        dest="replans_on_stall_clear_of_collisions",
        action="store_true",
        help="also stop a motion that stalls while no pair of its arm's bodies is "
        "inside its buffer zone, a stall collision avoidance does not explain; use "
        f"with {TrialOption.ON_STAGNATION}",
    )
    for command in (replan, video, trial):
        command.add_argument(
            TrialOption.RETRACT_TO,
            dest="retract_target",
            type=RetractTarget,
            choices=list(RetractTarget),
            default=None,
            help="retract a stuck arm along its path to this joint state before "
            f"replanning; use with {TrialOption.ON_STAGNATION}",
        )
        command.add_argument(
            TrialOption.STALL_WAITS_FOR_JOINTS,
            dest="stall_watched_joints",
            type=StallWatchedJoints,
            choices=list(StallWatchedJoints),
            nargs="?",
            const=StallWatchedJoints.ARM,
            default=None,
            help="count a motion as stuck only while these joints of its arm stand "
            f"still (default when given: {StallWatchedJoints.ARM}); use with "
            f"{TrialOption.ON_STAGNATION}",
        )
        command.add_argument(
            TrialOption.JOINT_STANDSTILL_VELOCITY,
            type=float,
            default=ReplanningParameters.joint_standstill_velocity,
            help="speed in rad/s at or below which a joint stands still (default: "
            f"{ReplanningParameters.joint_standstill_velocity}); use with "
            f"{TrialOption.STALL_WAITS_FOR_JOINTS}",
        )
        command.add_argument(
            TrialOption.ELBOW_FLIP,
            dest="flips_elbow",
            action="store_true",
            help="recover a stuck arm by flipping its elbow instead of planning a path "
            f"with OMPL; use with {TrialOption.ON_STAGNATION}",
        )
        command.add_argument(
            TrialOption.NO_RETRACE,
            dest="retraces",
            action="store_false",
            help="flip the elbow where the arm got stuck, without retracing its recent "
            f"joint states first; use with {TrialOption.ELBOW_FLIP}",
        )
        command.add_argument(
            TrialOption.JOINT_LIMIT_MARGIN,
            type=float,
            default=ElbowFlipSettings.joint_limit_margin,
            help="distance in radians the joints an elbow flip moves keep from their "
            f"limits (default: {ElbowFlipSettings.joint_limit_margin:.4f}); use with "
            f"{TrialOption.ELBOW_FLIP}",
        )
        command.add_argument(
            TrialOption.ON_CONTACT,
            dest="replans_on_contact",
            action="store_true",
            help="also replan motions whose arm comes closer than "
            f"{TrialOption.CONTACT_DISTANCE} to a body it may not touch; use with "
            f"{TrialOption.ON_STAGNATION}",
        )
        command.add_argument(
            TrialOption.CONTACT_DISTANCE,
            dest="contact_trigger_distance",
            type=float,
            default=ReplanningParameters.contact_trigger_distance,
            help="distance in metres below which an arm counts as running into a "
            f"collision (default: {ReplanningParameters.contact_trigger_distance}); "
            f"use with {TrialOption.ON_CONTACT}",
        )
        command.add_argument(
            TrialOption.SHOULDER_PAN_TURN,
            dest="turns_shoulder_pan",
            action="store_true",
            help="recover a stuck arm by turning its shoulder pan joint half a turn "
            "towards the limit further away, after retracting to "
            f"{TrialOption.RETRACT_TO}; use with {TrialOption.ON_STAGNATION}",
        )
        command.add_argument(
            TrialOption.TURN_WITH_COLLISION_AVOIDANCE,
            dest="turns_with_collision_avoidance",
            action="store_true",
            help="turn with Giskard's collision avoidance on instead of along a turn "
            f"checked to be free of collisions; use with {TrialOption.SHOULDER_PAN_TURN}",
        )
        command.add_argument(
            TrialOption.TURN_OPPOSITE_IF_REFUSED,
            dest="tries_opposite_direction",
            action="store_true",
            help="turn towards the nearer limit if the turn towards the one further "
            f"away collides; use with {TrialOption.SHOULDER_PAN_TURN}",
        )
        command.add_argument(
            TrialOption.FLIP_WITH_COLLISION_AVOIDANCE,
            dest="flips_with_collision_avoidance",
            action="store_true",
            help="flip with Giskard's collision avoidance on instead of along a flip "
            f"checked to be free of collisions; use with {TrialOption.ELBOW_FLIP}",
        )
    return parser
