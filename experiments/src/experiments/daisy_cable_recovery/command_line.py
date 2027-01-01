"""
The command line of the DAiSy cable recovery experiments.
"""

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

from experiments.daisy_cable_recovery.comparison import OutcomeSummary, RunComparison
from experiments.daisy_cable_recovery.diagnosis import StallCause
from experiments.daisy_cable_recovery.exceptions import IncompatibleTrialOptions
from experiments.daisy_cable_recovery.goals import DemoGoal
from experiments.daisy_cable_recovery.monitor_evaluation import (
    CauseLabels,
    MonitorEvaluation,
    StalledTrial,
)
from experiments.daisy_cable_recovery.reachability import UnreachableGoalResponse
from experiments.daisy_cable_recovery.records import FaultKind, InjectedFault, Strategy
from experiments.daisy_cable_recovery.trials import (
    Command,
    PlannedTrial,
    RecoveryKind,
    RecoveryRun,
    RecoveryTrial,
    RecoveryTrialFiles,
    TrialOption,
    TrialSettings,
)
from experiments.daisy_cable_replanning.trials import TaskVariation
from semantic_digital_twin.robots.daisy import DAiSy

# %% command line


def run_from_command_line() -> None:
    """
    Run the command the command line names.
    """
    arguments, trial_options = _parser().parse_known_args()
    if arguments.command != Command.REPLAN and trial_options:
        _parser().error(f"unrecognized arguments: {' '.join(trial_options)}")
    match arguments.command:
        case Command.TRIAL:
            _trial(arguments).run()
        case Command.REPLAN:
            _replan(arguments=arguments, trial_options=trial_options)
        case Command.COMPARE:
            _compare(arguments)
        case Command.SUMMARIZE:
            print(
                OutcomeSummary(
                    runs={run.name: _records(run) for run in arguments.runs}
                ).describe()
            )
        case Command.LABEL_CAUSES:
            labels = CauseLabels.from_records(records=_records(arguments.run))
            RecoveryRun(
                output_directory=arguments.output, workers=arguments.workers
            ).run(trials=labels.planned_trials())
        case Command.LIST_STALLS:
            print(
                *(
                    stalled.record.seed
                    for run in arguments.runs
                    for stalled in StalledTrial.from_records(records=_records(run))
                    if stalled.record.failing_goal == str(arguments.goal)
                    and stalled.diagnosis.cause is arguments.cause
                )
            )
        case Command.EVALUATE_MONITORS:
            _evaluate_monitors(arguments)


def _trial(arguments: Namespace) -> RecoveryTrial:
    """
    :return: The trial the arguments of the :attr:`Command.TRIAL` command describe.
    """
    # Everything behind the number, the seed and the directory describes the trial.
    options = _trial_option_parser_of_run().parse_known_args(sys.argv[2:])[1]
    return RecoveryTrial(
        number=arguments.number,
        seed=arguments.seed,
        files=RecoveryTrialFiles(
            directory=arguments.directory, number=arguments.number
        ),
        settings=trial_settings(options),
        options=options,
    )


def _replan(*, arguments: Namespace, trial_options: list[str]) -> None:
    """
    Run the trials of the :attr:`Command.REPLAN` command.

    :param trial_options: The options every trial runs with.
    """
    # Also refuses wrong options before the first trial starts.
    trial_options = _spell_out_control_settings(trial_options)
    seeds = arguments.seeds or range(
        arguments.first_seed, arguments.first_seed + arguments.trials
    )
    RecoveryRun(
        output_directory=arguments.output,
        workers=arguments.workers,
        memory_limit=arguments.memory_limit,
    ).run(
        trials=[
            PlannedTrial(number=seed, seed=seed, options=trial_options)
            for seed in seeds
        ]
    )


def _spell_out_control_settings(options: list[str]) -> list[str]:
    """
    :param options: The options of a trial.
    :return: The options with the control rate and the braking time spelled out, so the
        records tell them and a run is not continued with other ones.
    """
    settings = trial_settings(options)
    spelled_out = list(options)
    for option, value in (
        (TrialOption.CONTROL_RATE, settings.control_rate),
        (TrialOption.BRAKING_TIME, settings.braking_time),
    ):
        if option not in options:
            spelled_out += [str(option), f"{value:g}"]
    return spelled_out


def _compare(arguments: Namespace) -> None:
    """
    Print how the runs of the :attr:`Command.COMPARE` command agree with the reference.
    """
    reference = _records(arguments.reference)
    comparisons = [
        RunComparison.from_records(
            name=run.name,
            reference=reference,
            branch=_records(run),
            tolerance=arguments.tolerance,
        )
        for run in arguments.runs
    ]
    print(RunComparison.table_header())
    for comparison in comparisons:
        print(comparison.table_row())
    print()
    for comparison in comparisons:
        for difference in comparison.differences():
            print(difference)


def _evaluate_monitors(arguments: Namespace) -> None:
    """
    Print the scores of the monitors over one or several runs, and how often the
    diagnosis names the true cause if they were labelled.
    """
    records = [record for run in arguments.run for record in _records(run)]
    print(MonitorEvaluation(records=records).describe())
    if arguments.labels is not None:
        print()
        print(
            CauseLabels.from_records(records=records).describe(
                repetitions=[
                    record for run in arguments.labels for record in _records(run)
                ],
                tolerance=arguments.tolerance,
            )
        )


def _records(run: Path) -> list:
    """
    :return: The records of the run in the directory.
    """
    return RecoveryRun(output_directory=run).database.records()


# %% options of a trial


def trial_settings(options: list[str]) -> TrialSettings:
    """
    :param options: The options of a trial, see :attr:`RecoveryTrialRecord.options`.
    :return: The settings the options describe.
    :raises IncompatibleTrialOptions: If the options contradict each other.
    """
    arguments = _trial_option_parser().parse_args(options)
    settings = TrialSettings(
        task_variation=arguments.task_variation,
        identifier_seed=arguments.identifier_seed,
        recovery=arguments.recovery,
        stagnation_timeout=arguments.stagnation_timeout,
        contact_distance=arguments.contact_distance,
        goal_time_limit=arguments.goal_time_limit,
        turn_before=arguments.turn_before,
        releases_after_handover=arguments.releases_after_handover,
        releases_on_trigger=arguments.releases_on_trigger,
        forearm_hanger_buffer=arguments.forearm_hanger_buffer,
        forearm_gripper_buffer=arguments.forearm_gripper_buffer,
        wrist_hanger_buffer=arguments.wrist_hanger_buffer,
        forced_recoveries=arguments.forced_recoveries,
        unreachable_goal_response=arguments.unreachable_goal_response,
        logs_triggers_only=arguments.logs_triggers_only,
        fault=_fault(arguments),
        removed_cause=arguments.removed_cause,
        trigger_goal=arguments.trigger_goal,
        control_rate=arguments.control_rate,
        braking_time=arguments.braking_time,
        ticks_per_sample=arguments.ticks_per_sample,
    )
    if settings.logs_triggers_only and settings.recovery is not RecoveryKind.NONE:
        raise IncompatibleTrialOptions(
            reason=f"{TrialOption.LOG_TRIGGERS_ONLY} does not stop the goals "
            f"{TrialOption.RECOVERY} recovers."
        )
    if settings.removed_cause and not settings.logs_triggers_only:
        raise IncompatibleTrialOptions(
            reason=f"{TrialOption.REMOVE_CAUSE} acts on a stall that "
            f"{TrialOption.LOG_TRIGGERS_ONLY} observes."
        )
    if settings.recovery is RecoveryKind.WRIST_ANGLE and settings.trigger_goal is None:
        raise IncompatibleTrialOptions(
            reason=f"{RecoveryKind.WRIST_ANGLE} recovers the goal "
            f"{TrialOption.AT_TRIGGER} names."
        )
    if settings.forced_recoveries and (
        settings.trigger_goal is None
        or settings.recovery is RecoveryKind.WRIST_ANGLE
        or settings.removed_cause
    ):
        raise IncompatibleTrialOptions(
            reason=f"{TrialOption.FORCE_RECOVERY} needs the goal of "
            f"{TrialOption.AT_TRIGGER} for itself."
        )
    if settings.releases_after_handover and settings.releases_on_trigger:
        raise IncompatibleTrialOptions(
            reason="after an early release no goal has both hands on the cable."
        )
    if len(settings.removed_cause) > 2:
        raise IncompatibleTrialOptions(
            reason=f"{TrialOption.REMOVE_CAUSE} takes a joint or two bodies."
        )
    return settings


def _fault(arguments: Namespace) -> InjectedFault | None:
    """
    :return: The fault the arguments inject, ``None`` if they do not.
    """
    if arguments.fault is None:
        return None
    kind, joint, goal = arguments.fault
    return InjectedFault(
        kind=FaultKind(kind), joint=joint, goal=str(DemoGoal.from_text(text=goal))
    )


def _trial_option_parser() -> ArgumentParser:
    """
    :return: The parser of the options that describe what a trial does.
    """
    defaults = TrialSettings()
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--task-variation",
        type=TaskVariation,
        choices=list(TaskVariation),
        default=defaults.task_variation,
        help="how far the trials vary the task around the nominal demo",
    )
    parser.add_argument(
        TrialOption.IDENTIFIER_SEED,
        type=int,
        default=defaults.identifier_seed,
        help="seed of the identifiers of the bodies; another one changes a trial by "
        "rounding errors only",
    )
    parser.add_argument(
        TrialOption.CONTROL_RATE,
        type=float,
        default=defaults.control_rate,
        help="how often per simulated second the controller commands the arms (default: "
        f"{defaults.control_rate:g}, the rate of the real robot)",
    )
    parser.add_argument(
        TrialOption.BRAKING_TIME,
        type=float,
        default=defaults.braking_time,
        help="seconds a joint takes to brake from its velocity limit (default: "
        f"{defaults.braking_time:g}, that of the real robot)",
    )
    parser.add_argument(
        "--ticks-per-sample",
        type=int,
        help="how many ticks apart the world is recorded for review (default: a sample "
        "every 0.25 simulated seconds)",
    )
    parser.add_argument(
        TrialOption.RECOVERY,
        type=RecoveryKind,
        choices=list(RecoveryKind),
        default=defaults.recovery,
        help="how a goal that stalls or nearly collides is recovered",
    )
    parser.add_argument(
        "--stagnation-timeout",
        type=float,
        default=defaults.stagnation_timeout,
        help="simulated seconds without progress after which a goal stalls",
    )
    parser.add_argument(
        "--contact-distance",
        type=float,
        default=defaults.contact_distance,
        help="distance in metres below which two bodies nearly collide",
    )
    parser.add_argument(
        "--goal-time-limit",
        type=float,
        default=defaults.goal_time_limit,
        help="simulated seconds after which a goal is stopped to recover it, however it "
        "moves",
    )
    parser.add_argument(
        "--turn-before",
        type=lambda text: DemoGoal.from_text(text=text),
        metavar="GOAL",
        help="turn the shoulder pan before this goal, such as regrasp#1, without "
        "waiting for a trigger",
    )
    parser.add_argument(
        "--early-release",
        dest="releases_after_handover",
        action="store_true",
        help="open the first gripper right after the second one closed in the regrasp, "
        "and allow replanning from there",
    )
    parser.add_argument(
        "--release-on-trigger",
        dest="releases_on_trigger",
        action="store_true",
        help="also recover the goals of the regrasp with both hands on the cable, by "
        "opening the hand without the cable, retracing, and going on with the rehang, or "
        "with another regrasp if the first hand still holds the cable",
    )
    parser.add_argument(
        "--forearm-hanger-buffer",
        type=float,
        help="buffer zone in metres of the forearms to the post and the hanger",
    )
    parser.add_argument(
        "--forearm-gripper-buffer",
        type=float,
        help="buffer zone in metres of each forearm to the gripper of the same arm "
        f"(default: {DAiSy.forearm_to_own_gripper_buffer_zone_distance:g})",
    )
    parser.add_argument(
        "--wrist-hanger-buffer",
        type=float,
        help="buffer zone in metres of the first wrist link and the gripper base of both "
        "arms to the post and the hanger",
    )
    parser.add_argument(
        TrialOption.FORCE_RECOVERY,
        dest="forced_recoveries",
        type=Strategy,
        choices=list(Strategy),
        nargs="+",
        default=[],
        help=f"recover the goal of {TrialOption.AT_TRIGGER} with this strategy, and with "
        "the next one each time it is stopped again; other recoveries only act on the "
        "goals before it, and nothing recovers a goal after it",
    )
    parser.add_argument(
        TrialOption.ON_UNREACHABLE_GOAL,
        dest="unreachable_goal_response",
        type=UnreachableGoalResponse,
        choices=list(UnreachableGoalResponse),
        default=defaults.unreachable_goal_response,
        help=f"what {TrialOption.FORCE_RECOVERY} does if no configuration reaches the "
        "goal without a collision",
    )
    parser.add_argument(
        TrialOption.LOG_TRIGGERS_ONLY,
        dest="logs_triggers_only",
        action="store_true",
        help="record when every monitor fires, without stopping a goal; with "
        "--release-on-trigger, the goals with both hands on the cable are still stopped",
    )
    parser.add_argument(
        TrialOption.INJECT_FAULT,
        dest="fault",
        nargs=3,
        metavar=("KIND", "JOINT", "GOAL"),
        help=f"hold a joint back while a goal runs; KIND is one of {list(FaultKind)}",
    )
    parser.add_argument(
        TrialOption.REMOVE_CAUSE,
        dest="removed_cause",
        nargs="+",
        default=[],
        metavar="NAME",
        help="once a goal stalls, remove the restriction of this joint, or the buffer "
        "zone between these two bodies",
    )
    parser.add_argument(
        TrialOption.AT_TRIGGER,
        dest="trigger_goal",
        type=lambda text: DemoGoal.from_text(text=text),
        metavar="GOAL",
        help=f"the goal whose stall {TrialOption.REMOVE_CAUSE}, "
        f"{TrialOption.FORCE_RECOVERY} and "
        f"{TrialOption.RECOVERY} {RecoveryKind.WRIST_ANGLE} act on",
    )
    return parser


def _trial_option_parser_of_run() -> ArgumentParser:
    """
    :return: The parser of the options that tell the trials of a run apart.
    """
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(TrialOption.NUMBER, type=int, required=True)
    parser.add_argument(TrialOption.SEED, type=int, required=True)
    parser.add_argument(TrialOption.DIRECTORY, type=Path, required=True)
    return parser


def _parser() -> ArgumentParser:
    """
    :return: The parser of the command line.
    """
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        Command.TRIAL,
        help="run the demo once",
        parents=[_trial_option_parser_of_run(), _trial_option_parser()],
        allow_abbrev=False,
    )

    replan = commands.add_parser(
        Command.REPLAN,
        help="run the demo for many seeds",
        epilog="Every further option is handed to the trials; see trial --help.",
        allow_abbrev=False,
    )
    replan.add_argument("--trials", type=int, default=200)
    replan.add_argument("--first-seed", type=int, default=0)
    replan.add_argument(
        "--seeds", type=int, nargs="+", help="run these seeds instead of a range"
    )
    replan.add_argument("--memory-limit", default=RecoveryRun.memory_limit)

    compare = commands.add_parser(
        Command.COMPARE, help="compare runs of the same seeds at their triggers"
    )
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--runs", type=Path, nargs="+", required=True)

    summarize = commands.add_parser(
        Command.SUMMARIZE, help="count how the trials of runs ended"
    )
    summarize.add_argument("--runs", type=Path, nargs="+", required=True)

    label = commands.add_parser(
        Command.LABEL_CAUSES,
        help="repeat every stalled trial once per suspected cause, without that cause",
    )
    label.add_argument("--run", type=Path, required=True)

    stalls = commands.add_parser(
        Command.LIST_STALLS, help="print the seeds that stalled in a goal for a cause"
    )
    stalls.add_argument("--runs", type=Path, nargs="+", required=True)
    stalls.add_argument(
        "--goal", type=lambda text: DemoGoal.from_text(text=text), required=True
    )
    stalls.add_argument(
        "--cause", type=StallCause, choices=list(StallCause), required=True
    )

    evaluate = commands.add_parser(
        Command.EVALUATE_MONITORS,
        help="count the false alarms and missed failures of the monitors",
    )
    evaluate.add_argument(
        "--run",
        type=Path,
        nargs="+",
        required=True,
        help="one run, or several of different seeds with the same options",
    )
    evaluate.add_argument(
        "--labels",
        type=Path,
        nargs="+",
        help=f"outputs of {Command.LABEL_CAUSES} for the runs",
    )

    for command in (replan, label):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--workers", type=int, default=RecoveryRun.workers)
    for command in (compare, evaluate):
        command.add_argument(
            "--tolerance",
            type=float,
            default=0.0,
            help="largest joint difference in radians that counts as none",
        )
    return parser
