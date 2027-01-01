"""
Running the cable demo once with the monitors, faults and recoveries of an experiment,
and as a run of many trials stored in one database.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting, PlanTransformation
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from experiments.daisy_cable_recovery.exceptions import (
    HandoverFailedRepeatedly,
    RunWithOtherOptions,
)
from experiments.daisy_cable_recovery.faults import (
    BufferZoneCause,
    CauseRemoval,
    FaultInjection,
    JointCause,
    SuspectedCause,
)
from experiments.daisy_cable_recovery.forced_recovery import (
    AttemptRecorder,
    ForcedReplanning,
)
from experiments.daisy_cable_recovery.goals import DemoGoal, DemoGoalTracker
from experiments.daisy_cable_recovery.interventions import (
    AfterRelease,
    EarlierGoalsOnly,
    EarlyShoulderPanTurn,
    ReleaseDecision,
    ReleaseAfterHandover,
    ReleasingReplanning,
    ReplanningOfOneGoal,
    WristAngleRecovery,
)
from experiments.daisy_cable_recovery.monitors import (
    GoalTakingTooLong,
    ObservedTrigger,
    TriggerObservation,
)
from experiments.daisy_cable_recovery.reachability import UnreachableGoalResponse
from experiments.daisy_cable_recovery.records import (
    InjectedFault,
    MonitorKind,
    MonitorSetting,
    RecoveryTrialRecord,
    Strategy,
    TrialMeasurements,
    TrialOutcome,
    TrialRecoveryAttempts,
    TriggerRecorder,
)
from experiments.daisy_cable_replanning.cable_demo import DemoScript
from experiments.daisy_cable_replanning.collisions import (
    ArmCollisionRecorder,
    IllegalJointStateDatabase,
)
from experiments.daisy_cable_replanning.replanning import (
    ReplanningLog,
    ReplanningParameters,
    ReplanningTransformation,
    StallWatchedJoints,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ComposedReplanning,
    NearContact,
    ReplanningTrigger,
    RetractTarget,
    ShoulderPanTurnRecovery,
    Stalling,
)
from experiments.daisy_cable_replanning.trials import (
    CableDemoExperiment,
    CableDemoTrial,
    TaskVariation,
    TrialFiles,
)
from experiments.trial_review.database import DatabaseFileName, RunDatabase
from experiments.trial_review.recording import (
    RecordedTrial,
    TrialAttribute,
    TrialRecorder,
)
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.adapters.json_serializer import from_json, to_json
from ompl import util as ompl_util
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.robots.daisy import DAiSy, DAiSyLink
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from sqlalchemy import select
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

    from daisy_cable_demo import CableDemoStage, CableWorkcell, CableWorkcellLayout

# %% command line of a trial


class Command(StrEnum):
    """
    The commands of the command line of the experiments.
    """

    TRIAL = "trial"
    """
    Run the demo once; used by the other commands to run each trial in a process of its
    own.
    """

    REPLAN = "replan"
    """
    Run the demo for many seeds with the same options.
    """

    COMPARE = "compare"
    """
    Compare the triggers, joint positions and outcomes of runs of the same seeds.
    """

    SUMMARIZE = "summarize"
    """
    Count how the trials of runs ended.
    """

    LABEL_CAUSES = "label-causes"
    """
    Repeat every stalled trial of a run once per suspected cause, without that cause.
    """

    LIST_STALLS = "list-stalls"
    """
    Print the seeds of the trials that stalled in a goal for a cause.
    """

    EVALUATE_MONITORS = "evaluate-monitors"
    """
    Count the false alarms and missed failures of every monitor of a run.
    """


class TrialOption(StrEnum):
    """
    The options of the :attr:`Command.TRIAL` command that other code puts together or
    looks for.
    """

    NUMBER = "--number"
    SEED = "--seed"
    DIRECTORY = "--directory"
    RECOVERY = "--recovery"
    LOG_TRIGGERS_ONLY = "--log-triggers-only"
    INJECT_FAULT = "--inject-fault"
    REMOVE_CAUSE = "--remove-cause"
    AT_TRIGGER = "--at-trigger"
    CONTROL_RATE = "--control-rate"
    BRAKING_TIME = "--braking-time"
    FORCE_RECOVERY = "--force-recovery"
    IDENTIFIER_SEED = "--identifier-seed"
    ON_UNREACHABLE_GOAL = "--on-unreachable-goal"


# %% reproducible identifiers


@contextmanager
def reproducible_identifiers(*, seed: int) -> Iterator[None]:
    """
    Draw every identifier created inside the block from a seeded generator.

    The identifiers of the bodies order the pairs that are checked for collisions, so
    random ones change the commands by rounding errors that later decide how a trial
    ends.

    :param seed: The seed of the generator.
    """
    with patch("uuid.os.urandom", random.Random(seed).randbytes):
        yield


# %% settings


class WristLinkNearHanger(StrEnum):
    """
    Names of the links next to the forearms that touched the hanger at ``regrasp#5``.
    """

    LEFT_WRIST_1 = "left_wrist_1_link"
    RIGHT_WRIST_1 = "right_wrist_1_link"
    LEFT_GRIPPER_BASE = DAiSyLink.LEFT_GRIPPER_BASE.value
    RIGHT_GRIPPER_BASE = DAiSyLink.RIGHT_GRIPPER_BASE.value


class RecoveryKind(StrEnum):
    """
    How a goal that a trigger stopped is recovered.
    """

    NONE = "none"
    """
    No trigger stops a goal.
    """

    PAN_TURN = "pan-turn"
    """
    Retracing the whole motion and turning the shoulder pan joint half a turn along a
    path checked for collisions, the setup of series 18.
    """

    WRIST_ANGLE = "wrist-angle"
    """
    Turning the second wrist joint away from its singular angle, without retracing, for
    the goal of :attr:`TrialSettings.trigger_goal` only.
    """


@dataclass(kw_only=True)
class TrialSettings:
    """
    What a trial does besides performing the demo with collision avoidance on.
    """

    task_variation: TaskVariation = TaskVariation.POST_PLACEMENT
    """
    How far the trial deviates from the nominal demo.
    """

    identifier_seed: int = 0
    """
    Seed of the identifiers of the world's bodies; another one changes the trial by
    rounding errors only, which shows how sensitive its outcome is.
    """

    recovery: RecoveryKind = RecoveryKind.NONE
    """
    How a goal that stalls or nearly collides is recovered, once per goal.
    """

    stagnation_timeout: float = ReplanningParameters.stagnation_timeout
    """
    Simulated seconds without progress after which a goal stalls.
    """

    contact_distance: float = ReplanningParameters.contact_trigger_distance
    """
    Distance in metres below which two bodies nearly collide.
    """

    goal_time_limit: float = 90.0
    """
    Simulated seconds after which a goal is stopped to recover it, however it moves. The
    longest of 29479 goals that were reached up to A1 took 62 s.
    """

    turn_before: DemoGoal | None = None
    """
    The goal the shoulder pan joint turns before without waiting for a trigger.
    """

    releases_after_handover: bool = False
    """
    See :class:`ReleaseAfterHandover`.
    """

    releases_on_trigger: bool = False
    """
    Whether a goal of the regrasp with both hands on the cable is recovered as well,
    see :class:`ReleasingReplanning`.
    """

    forearm_hanger_buffer: float | None = None
    """
    Distance in metres collision avoidance keeps the forearms from the post and the
    hanger; ``None`` for the distance of the demo.
    """

    forearm_gripper_buffer: float | None = None
    """
    Distance in metres collision avoidance keeps each forearm from the gripper of the
    same arm; ``None`` for
    :attr:`DAiSy.forearm_to_own_gripper_buffer_zone_distance`.
    """

    logs_triggers_only: bool = False
    """
    Whether every monitor observes every goal without stopping it, see
    :class:`TriggerObservation`; with :attr:`releases_on_trigger`, the goals that
    recovers are left to it.
    """

    fault: InjectedFault | None = None
    """
    The fault injected into the trial.
    """

    removed_cause: list[str] = field(default_factory=list)
    """
    The joint, or the two bodies, whose restriction is removed at a stall; empty to
    remove nothing.
    """

    control_rate: float = 80.0
    """
    How often per simulated second the controller commands the arms; the default is the
    rate of the real robot.
    """

    braking_time: float = 0.36
    """
    Seconds a joint takes to brake from its velocity limit to rest; the default is that
    of the real robot.
    """

    ticks_per_sample: int | None = None
    """
    How many ticks apart the trial records the world for review; ``None`` for a sample
    every 0.25 simulated seconds.
    """

    wrist_hanger_buffer: float | None = None
    """
    Distance in metres collision avoidance keeps the first wrist link and the gripper
    base of both arms from the post and the hanger; ``None`` for the distance of the
    demo.
    """

    forced_recoveries: list[Strategy] = field(default_factory=list)
    """
    The strategies tried on :attr:`trigger_goal`, one per trigger that stops it. Any other
    recovery then only acts on the goals before.
    """

    unreachable_goal_response: UnreachableGoalResponse = UnreachableGoalResponse.RECOVER
    """
    What happens if no configuration reaches the goal of :attr:`forced_recoveries`.
    """

    trigger_goal: DemoGoal | None = None
    """
    The goal whose stall removes the cause or is recovered by
    :attr:`forced_recoveries` or :attr:`RecoveryKind.WRIST_ANGLE`; ``None`` for the first
    one that stalls.
    """

    @property
    def stopping_triggers(self) -> list[ReplanningTrigger]:
        """
        :return: The situations in which a goal gives way to its recovery.
        """
        return [
            Stalling(),
            NearContact(),
            GoalTakingTooLong(time_limit=self.goal_time_limit),
        ]

    @property
    def stopping_monitors(self) -> list[MonitorSetting]:
        """
        :return: The settings of the triggers that stop a goal to recover it.
        """
        return [
            self.stall,
            MonitorSetting(
                kind=MonitorKind.NEAR_CONTACT, threshold=self.contact_distance
            ),
            MonitorSetting(
                kind=MonitorKind.GOAL_TIME_LIMIT, threshold=self.goal_time_limit
            ),
        ]

    @property
    def recorded_ticks_per_sample(self) -> int:
        """
        :return: :attr:`ticks_per_sample`, or the ticks of a sample every 0.25 simulated
            seconds.
        """
        if self.ticks_per_sample is not None:
            return self.ticks_per_sample
        return max(1, round(0.25 * self.control_rate))

    @property
    def replanning_parameters(self) -> ReplanningParameters:
        """
        :return: When a goal gives way to its recovery.
        """
        return ReplanningParameters(
            stagnation_timeout=self.stagnation_timeout,
            contact_trigger_distance=self.contact_distance,
            stall_watched_joints=StallWatchedJoints.ELBOW_AND_WRIST,
        )

    @property
    def stall(self) -> MonitorSetting:
        """
        :return: The stall trigger of the trial.
        """
        return MonitorSetting(
            kind=MonitorKind.STALLING,
            threshold=self.stagnation_timeout,
            waits_for_joints=True,
        )


# %% one trial


@dataclass(kw_only=True)
class StageExecutor(KinematicallySimulatedPlanExecutor):
    """
    Performs a stage of the demo, which :attr:`decision` may end early.
    """

    decision: ReleaseDecision
    """
    Written once a release ends the regrasp.
    """

    control_rate: float
    """
    See :attr:`TrialSettings.control_rate`.
    """

    braking_time: float
    """
    See :attr:`TrialSettings.braking_time`.
    """

    recoveries: int
    """
    How many forced strategies the stage may have to run at most.
    """

    time_per_recovery: timedelta = timedelta(seconds=100)
    """
    Simulated time added to the limit of the stage for each of :attr:`recoveries`; a
    strategy and the goal after it took up to 60 s.
    """

    def _count_simulation_time_limit(self) -> None:
        """
        Differs from :meth:`SimulatedPlanExecutor._count_simulation_time_limit` in adding
        the time of the recoveries, which the actions of the plan do not account for.
        """
        super()._count_simulation_time_limit()
        self.simulation_time_limit += self.recoveries * self.time_per_recovery

    def create_qp_controller_config(self) -> QPControllerConfig:
        """
        Differs from :meth:`KinematicallySimulatedPlanExecutor.create_qp_controller_config`
        in using :attr:`control_rate` and :attr:`braking_time`.
        """
        return QPControllerConfig(
            target_frequency=self.control_rate,
            braking_time=timedelta(seconds=self.braking_time),
            verbose=False,
        )

    def _is_over(self) -> bool:
        """
        Differs from :meth:`SimulatedPlanExecutor._is_over` in also ending once a release
        decided how the demo goes on.
        """
        return self.decision.after_release is not None or super()._is_over()


@dataclass(kw_only=True)
class RecoveryTrialFiles(TrialFiles):
    """
    The files a trial of this experiment writes.
    """

    @property
    def record(self) -> Path:
        """
        :return: The JSON encoded :class:`RecoveryTrialRecord` of the trial.
        """
        return self.directory / f"trial_{self.number:03d}.record.json"

    @property
    def measurements(self) -> Path:
        """
        :return: The JSON encoded :class:`TrialMeasurements` of the trial.
        """
        return self.directory / f"trial_{self.number:03d}.measurements.json"

    @property
    def attempts(self) -> Path:
        """
        :return: The JSON encoded :class:`TrialRecoveryAttempts` of the trial.
        """
        return self.directory / f"trial_{self.number:03d}.attempts.json"


@dataclass(kw_only=True)
class RecoveryTrial:
    """
    One run of the cable demo in a newly built, kinematically simulated world, with
    collision avoidance on in every stage but homing.
    """

    number: int
    """
    Number of the trial in its run.
    """

    seed: int
    """
    The seed the workcell of the trial is drawn with.
    """

    files: RecoveryTrialFiles
    """
    The files the trial writes.
    """

    settings: TrialSettings
    """
    What the trial does besides performing the demo.
    """

    options: list[str]
    """
    See :attr:`RecoveryTrialRecord.options`.
    """

    largest_handovers: int = 3
    """
    How often the regrasp is performed at most while the first hand keeps the cable.
    """

    def run(self) -> None:
        """
        Build the world, perform every stage in it and write the record and the
        recording of the trial, also when a stage fails.
        """
        self.files.directory.mkdir(parents=True, exist_ok=True)
        for log in (
            self.files.collisions,
            self.files.replanning,
            self.files.recording,
            self.files.record,
            self.files.measurements,
            self.files.attempts,
        ):
            log.unlink(missing_ok=True)
        # OMPL draws from one generator per process, seeded once before any planner.
        ompl_util.RNG.setSeed(self.seed)
        with reproducible_identifiers(seed=self.settings.identifier_seed):
            self._perform_demo()

    def _perform_demo(self) -> None:
        """
        Build the world and perform every stage of the demo in it.
        """
        start_time = perf_counter()
        world = CableDemoTrial.world_with_parked_daisy()
        (robot,) = world.get_semantic_annotations_by_type(
            semantic_annotation_type=DAiSy
        )
        goal_tracker = DemoGoalTracker()
        ArmCollisionRecorder(
            _world=world,
            robot=robot,
            motion_tracker=goal_tracker,
            log=self.files.collisions,
            trial=self.number,
            joint_names=IllegalJointStateDatabase.for_daisy_arms().joint_names,
        )
        demo = DemoScript.daisy_cable_demo().load()
        layout = self.settings.task_variation.noise.perturbed_layout(
            layout=demo.CableWorkcellLayout(),
            random_generator=np.random.default_rng(self.seed),
        )
        workcell = demo.CableWorkcell.find_or_add_to(world, robot, layout)
        self._set_forearm_buffers(world=world, demo=demo, workcell=workcell)
        plans = demo.CableDemoPlans(robot=robot, workcell=workcell)
        trial_recorder = TrialRecorder(
            ticks_per_sample=self.settings.recorded_ticks_per_sample
        )
        trigger_recorder = TriggerRecorder(
            robot=robot, cable=workcell.cable, goal_tracker=goal_tracker
        )
        attempt_recorder = AttemptRecorder(
            trigger_recorder=trigger_recorder,
            next_triggers=self.settings.stopping_monitors,
        )
        controller_changes = self._controller_changes(
            world=world, trigger_recorder=trigger_recorder
        )
        decision = ReleaseDecision()
        handovers = 0
        transformations = self._plan_transformations(
            attempt_recorder=attempt_recorder, workcell=workcell, decision=decision
        )
        with ExitStack() as stack:
            # Pushed, so the record also learns of the error a stage failed with.
            stack.push(
                lambda exception_type, exception, traceback: self._write_results(
                    exception=exception,
                    attempt_recorder=attempt_recorder,
                    trial_recorder=trial_recorder,
                    elapsed_time=perf_counter() - start_time,
                    layout=layout,
                    nominal_layout=demo.CableWorkcellLayout(),
                )
            )
            stages = list(demo.CableDemoStage)
            while stages:
                stage = stages.pop(0)
                decision.after_release = None
                goal_tracker.begin_stage(stage=stage)
                trial_recorder.begin_plan(name=str(stage))
                executor = StageExecutor(
                    decision=decision,
                    control_rate=self.settings.control_rate,
                    braking_time=self.settings.braking_time,
                    recoveries=len(self.settings.forced_recoveries),
                    context=StatechartContext.with_extensions(
                        world=world,
                        extensions=[
                            RobotAccess(robot=robot),
                            PlanRewriting(transformations=list(transformations)),
                        ],
                    ),
                    # Homing starts from wherever the arms are, as in the demo.
                    collision_avoidance=stage is not demo.CableDemoStage.HOME,
                    moving_degrees_of_freedom=[
                        connection.dof
                        for arm in robot.all_arms
                        for connection in StallWatchedJoints.ELBOW_AND_WRIST.watched_connections(
                            arm=arm
                        )
                    ],
                    extensions=[
                        goal_tracker,
                        trigger_recorder,
                        attempt_recorder,
                        trial_recorder,
                    ],
                )
                # Behind the motion control the executor added itself.
                executor.extensions.extend(controller_changes)
                statechart = Statechart(context=executor.context)
                statechart.add_node(node=plans.for_stage(stage))
                executor.compile(statechart=statechart)
                self._check_goals_exist(stage=stage, goal_tracker=goal_tracker)
                executor.execute()
                if decision.after_release is AfterRelease.REPEAT_REGRASP:
                    handovers += 1
                    if handovers == self.largest_handovers:
                        raise HandoverFailedRepeatedly(handovers=handovers)
                    stages.insert(0, stage)

    def _set_forearm_buffers(
        self, *, world: World, demo: ModuleType, workcell: CableWorkcell
    ) -> None:
        """
        Set the buffer zones the settings name: of the forearms and of the wrists to the
        post and the hanger, leaving the one of the fingers as the demo sets it, and of
        the forearms to the gripper of the same arm.
        """
        (post,) = world.get_bodies_by_name(
            name=demo.CableWorkcellMesh.CABLE_POST.body_name
        )
        rules = [
            self._buffer_rule(
                world=world,
                distance=distance,
                links=links,
                others=[post, workcell.hanger],
            )
            for distance, links in (
                (
                    self.settings.forearm_hanger_buffer,
                    [DAiSyLink.LEFT_FOREARM, DAiSyLink.RIGHT_FOREARM],
                ),
                (self.settings.wrist_hanger_buffer, list(WristLinkNearHanger)),
            )
            if distance is not None
        ]
        if self.settings.forearm_gripper_buffer is not None:
            rules += [
                self._buffer_rule(
                    world=world,
                    distance=self.settings.forearm_gripper_buffer,
                    links=[forearm],
                    others=[world.get_body_by_name(name=link) for link in gripper],
                )
                for forearm, gripper in (
                    (DAiSyLink.LEFT_FOREARM, DAiSyLink.left_gripper_links()),
                    (DAiSyLink.RIGHT_FOREARM, DAiSyLink.right_gripper_links()),
                )
            ]
        if not rules:
            return
        with world.modify_world():
            # Later rules win over earlier ones for the pairs they cover.
            world.collision_manager.extend_default_rules(rules=rules)

    @staticmethod
    def _buffer_rule(
        *, world: World, distance: float, links: list[StrEnum], others: list[Body]
    ) -> AvoidCollisionBetweenGroups:
        """
        :param distance: The buffer zone distance in metres.
        :param links: Links of the robot.
        :param others: The bodies the links keep the distance from.
        :return: The rule keeping them apart, which a contact still violates.
        """
        return AvoidCollisionBetweenGroups(
            buffer_zone_distance=distance,
            violated_distance=0.0,
            body_group_a=[world.get_body_by_name(name=link) for link in links],
            body_group_b=others,
        )

    def _check_goals_exist(
        self, *, stage: CableDemoStage, goal_tracker: DemoGoalTracker
    ) -> None:
        """
        :raises UnknownDemoGoal: If the settings name a goal the stage does not have, on
            which they would silently have no effect.
        """
        named_goals = [
            self.settings.turn_before,
            self.settings.trigger_goal,
            (
                DemoGoal.from_text(text=self.settings.fault.goal)
                if self.settings.fault is not None
                else None
            ),
        ]
        for goal in named_goals:
            if goal is not None and goal.stage == stage:
                goal_tracker.check_has_goal(goal=goal)

    def _plan_transformations(
        self,
        *,
        attempt_recorder: AttemptRecorder,
        workcell: CableWorkcell,
        decision: ReleaseDecision,
    ) -> list[PlanTransformation]:
        """
        :return: What rewrites the plans of the demo as the settings ask for; the turn
            comes first, since the others replace the goal it is inserted before.
        """
        settings = self.settings
        parameters = settings.replanning_parameters
        goal_tracker = attempt_recorder.goal_tracker
        replanning_log = ReplanningLog(
            path=self.files.replanning, trial=self.number, motion_tracker=goal_tracker
        )
        transformations: list[PlanTransformation] = []
        if settings.releases_after_handover:
            transformations.append(ReleaseAfterHandover())
        if settings.turn_before is not None:
            transformations.append(
                EarlyShoulderPanTurn(
                    parameters=parameters,
                    replanning_log=replanning_log,
                    goal=settings.turn_before,
                    goal_tracker=goal_tracker,
                )
            )
        recoveries = self._recoveries(
            attempt_recorder=attempt_recorder,
            workcell=workcell,
            decision=decision,
            replanning_log=replanning_log,
        )
        if settings.logs_triggers_only:
            transformations.append(
                TriggerObservation(
                    parameters=parameters,
                    replanning_log=replanning_log,
                    observed_triggers=[
                        *TriggerObservation.every_trigger(parameters=parameters),
                        ObservedTrigger(
                            trigger=GoalTakingTooLong(
                                time_limit=settings.goal_time_limit
                            ),
                            parameters=parameters,
                        ),
                    ],
                    left_to=recoveries,
                )
            )
        return [*transformations, *recoveries]

    def _recoveries(
        self,
        *,
        attempt_recorder: AttemptRecorder,
        workcell: CableWorkcell,
        decision: ReleaseDecision,
        replanning_log: ReplanningLog,
    ) -> list[PlanTransformation]:
        """
        :return: What recovers the goals a trigger stops, as the settings ask for.
        """
        settings = self.settings
        parameters = settings.replanning_parameters
        goal_tracker = attempt_recorder.goal_tracker
        recoveries: list[ReplanningTransformation] = []
        if settings.recovery is RecoveryKind.WRIST_ANGLE:
            recoveries.append(
                ReplanningOfOneGoal(
                    parameters=parameters,
                    replanning_log=replanning_log,
                    triggers=[Stalling()],
                    recovery=WristAngleRecovery(),
                    goal=settings.trigger_goal,
                    goal_tracker=goal_tracker,
                )
            )
        if settings.recovery is RecoveryKind.PAN_TURN:
            recoveries.append(
                ComposedReplanning(
                    parameters=parameters,
                    replanning_log=replanning_log,
                    triggers=settings.stopping_triggers,
                    retreat=RetractTarget.WHOLE_MOTION.retreat(parameters=parameters),
                    recovery=ShoulderPanTurnRecovery(avoids_collisions=False),
                )
            )
        if settings.releases_on_trigger:
            recoveries.append(
                ReleasingReplanning(
                    parameters=parameters,
                    replanning_log=replanning_log,
                    triggers=settings.stopping_triggers,
                    cable=workcell.cable,
                    decision=decision,
                )
            )
        if not settings.forced_recoveries:
            return recoveries
        return [
            *(
                EarlierGoalsOnly(
                    transformation=recovery,
                    goal=settings.trigger_goal,
                    goal_tracker=goal_tracker,
                )
                for recovery in recoveries
            ),
            ForcedReplanning(
                parameters=parameters,
                replanning_log=replanning_log,
                triggers=settings.stopping_triggers,
                strategies=settings.forced_recoveries,
                goal=settings.trigger_goal,
                goal_tracker=goal_tracker,
                attempt_recorder=attempt_recorder,
                unreachable_goal_response=settings.unreachable_goal_response,
            ),
        ]

    def _controller_changes(
        self, *, world: World, trigger_recorder: TriggerRecorder
    ) -> list[FaultInjection | CauseRemoval]:
        """
        :return: The injected fault and the removal of a cause the settings ask for.
        """
        fault_injection = None
        if self.settings.fault is not None:
            fault_injection = FaultInjection(
                fault=self.settings.fault,
                goal_tracker=trigger_recorder.goal_tracker,
                connection=world.get_connection_by_name(name=self.settings.fault.joint),
            )
        changes = [] if fault_injection is None else [fault_injection]
        if self.settings.removed_cause:
            changes.append(
                CauseRemoval(
                    cause=self._suspected_cause(
                        world=world, fault_injection=fault_injection
                    ),
                    trigger_recorder=trigger_recorder,
                    stall=self.settings.stall,
                    goal=self.settings.trigger_goal,
                )
            )
        return changes

    def _suspected_cause(
        self, *, world: World, fault_injection: FaultInjection | None
    ) -> SuspectedCause:
        """
        :return: The cause :attr:`TrialSettings.removed_cause` names.
        """
        match self.settings.removed_cause:
            case [joint]:
                return JointCause(
                    connection=world.get_connection_by_name(name=joint),
                    fault_injection=fault_injection,
                )
            case [first_body, second_body]:
                return BufferZoneCause(first_body=first_body, second_body=second_body)

    def _write_results(
        self,
        *,
        exception: BaseException | None,
        attempt_recorder: AttemptRecorder,
        trial_recorder: TrialRecorder,
        elapsed_time: float,
        layout: CableWorkcellLayout,
        nominal_layout: CableWorkcellLayout,
    ) -> None:
        """
        Write the record, the measurements and the recording of the trial.

        The run stores both in its database, so the process of the trial does not load
        the mappings of the database.

        :param exception: The error the trial ended with, ``None`` if it completed.
        :param elapsed_time: See :attr:`TrialMeasurements.elapsed_time`.
        """
        trigger_recorder = attempt_recorder.trigger_recorder
        attempt_recorder.end_trial(exception=exception)
        attempts = TrialRecoveryAttempts(
            number=self.number, seed=self.seed, attempts=attempt_recorder.attempts
        )
        measurements = TrialMeasurements(
            number=self.number,
            seed=self.seed,
            computing_time=process_time(),
            elapsed_time=elapsed_time,
            smallest_distances=list(trigger_recorder.smallest_distances.values()),
        )
        failure = (
            None if exception is None else f"{type(exception).__name__}: {exception}"
        )
        goal_tracker = trigger_recorder.goal_tracker
        record = RecoveryTrialRecord(
            number=self.number,
            seed=self.seed,
            options=self.options,
            injected_fault=self.settings.fault,
            outcome=TrialOutcome.from_error(error=exception),
            failure=failure,
            failing_goal=None if exception is None else str(goal_tracker.active_goal),
            failing_attempt=None if exception is None else goal_tracker.attempt,
            end_time=trigger_recorder.time,
            close_pairs_at_end=trigger_recorder.close_pairs(),
            self_collisions=TrialFiles.entries_in(self.files.collisions),
            triggers=trigger_recorder.triggers,
        )
        nominal_values = asdict(nominal_layout)
        recording = trial_recorder.recorded_trial(
            number=self.number,
            failure=failure,
            attributes=[
                TrialAttribute(name="seed", value=str(self.seed)),
                TrialAttribute(name="outcome", value=str(record.outcome)),
                TrialAttribute(name="failing goal", value=str(record.failing_goal)),
                TrialAttribute(name="triggers", value=str(len(record.triggers))),
                *(
                    TrialAttribute(name=name, value=f"{value:.4f}")
                    for name, value in asdict(layout).items()
                    if value != nominal_values[name]
                ),
            ],
        )
        self.files.recording.write_text(json.dumps(to_json(recording)))
        self.files.measurements.write_text(json.dumps(to_json(measurements)))
        self.files.attempts.write_text(json.dumps(to_json(attempts)))
        # Written last, since the run stores the trial once it finds the record.
        self.files.record.write_text(json.dumps(to_json(record)))


# %% a run of many trials


@dataclass(kw_only=True)
class RecoveryRunDatabase(RunDatabase):
    """
    The database of a run of this experiment, which also holds the
    :class:`RecoveryTrialRecord` of every trial.
    """

    def records(self) -> list[RecoveryTrialRecord]:
        """
        :return: The record of every trial of the run, ordered by number.
        """
        from experiments.orm.ormatic_interface import RecoveryTrialRecordDAO

        with self.session() as session:
            return [
                record.from_data_access_object()
                for record in session.scalars(
                    select(RecoveryTrialRecordDAO).order_by(
                        RecoveryTrialRecordDAO.number
                    )
                )
            ]

    def measurements(self) -> list[TrialMeasurements]:
        """
        :return: The measurements of every trial of the run, ordered by number; empty
            for a run from before they were taken.
        """
        from experiments.orm.ormatic_interface import TrialMeasurementsDAO

        with self.session() as session:
            return [
                measurements.from_data_access_object()
                for measurements in session.scalars(
                    select(TrialMeasurementsDAO).order_by(TrialMeasurementsDAO.number)
                )
            ]

    def recovery_attempts(self) -> list[TrialRecoveryAttempts]:
        """
        :return: The recovery attempts of every trial of the run, ordered by number;
            empty for a run from before they were recorded.
        """
        from experiments.orm.ormatic_interface import TrialRecoveryAttemptsDAO

        with self.session() as session:
            return [
                attempts.from_data_access_object()
                for attempts in session.scalars(
                    select(TrialRecoveryAttemptsDAO).order_by(
                        TrialRecoveryAttemptsDAO.number
                    )
                )
            ]


@dataclass(kw_only=True)
class PlannedTrial:
    """
    A trial of a run that is to be run.
    """

    number: int
    """
    Number of the trial in its run.
    """

    seed: int
    """
    The seed the workcell of the trial is drawn with.
    """

    options: list[str]
    """
    See :attr:`RecoveryTrialRecord.options`.
    """


@dataclass(kw_only=True)
class RecoveryRun:
    """
    Runs trials side by side, each in a process of its own with limited memory, and
    stores what they recorded in one database.
    """

    output_directory: Path
    """
    The directory of the run, whose parent holds the world shared by the runs of an
    experiment.
    """

    workers: int = 6
    """
    How many trials run at the same time.
    """

    memory_limit: str = "1800M"
    """
    The memory a trial may use before it is ended, as ``systemd-run`` takes it.
    """

    @property
    def database(self) -> RecoveryRunDatabase:
        """
        :return: The database of the run.
        """
        return RecoveryRunDatabase(path=self.output_directory / DatabaseFileName.TRIALS)

    def run(self, *, trials: list[PlannedTrial]) -> list[RecoveryTrialRecord]:
        """
        Run the trials the database does not hold yet, so a run that was interrupted can
        be continued.

        :param trials: The trials of the run.
        :return: The record of every trial of the run.
        :raises RunWithOtherOptions: If the database holds one of the trials with another
            seed or other options.
        """
        if not self.database.path.exists():
            CableDemoExperiment(
                output_directory=self.output_directory
            )._start_recording()
        stored = {record.number: record for record in self.database.records()}
        for trial in trials:
            record = stored.get(trial.number)
            if record is None:
                continue
            if [trial.seed, *trial.options] != [record.seed, *record.options]:
                raise RunWithOtherOptions(
                    run=str(self.output_directory),
                    started_with=record.options,
                    continued_with=trial.options,
                )
        missing = [trial for trial in trials if trial.number not in stored]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for files in pool.map(
                lambda trial: self._run_in_own_process(trial=trial), missing
            ):
                self._store(files=files)
        return self.database.records()

    def _run_in_own_process(self, *, trial: PlannedTrial) -> RecoveryTrialFiles:
        """
        :return: The files the trial wrote.
        """
        files = RecoveryTrialFiles(
            directory=self.output_directory / "trials", number=trial.number
        )
        files.directory.mkdir(parents=True, exist_ok=True)
        with files.output.open("w") as output, files.errors.open("w") as errors:
            subprocess.run(
                [
                    "systemd-run",
                    "--user",
                    "--scope",
                    "-q",
                    "-p",
                    f"MemoryMax={self.memory_limit}",
                    "-p",
                    "MemorySwapMax=0",
                    sys.executable,
                    "-m",
                    "experiments.daisy_cable_recovery",
                    Command.TRIAL,
                    TrialOption.NUMBER,
                    str(trial.number),
                    TrialOption.SEED,
                    str(trial.seed),
                    TrialOption.DIRECTORY,
                    str(files.directory),
                    *trial.options,
                ],
                stdout=output,
                stderr=errors,
                check=False,
            )
        return files

    def _store(self, *, files: RecoveryTrialFiles) -> None:
        """
        Store what the trial recorded and delete the files it was handed over in; a
        trial that wrote none, such as one that ran out of memory, stays missing.
        """
        if not files.record.exists():
            print(f"trial {files.number}: no record, see {files.errors}", flush=True)
            return
        record: RecoveryTrialRecord = from_json(json.loads(files.record.read_text()))
        recording: RecordedTrial = from_json(json.loads(files.recording.read_text()))
        measurements: TrialMeasurements = from_json(
            json.loads(files.measurements.read_text())
        )
        self.database.store(recorded=recording)
        attempts: TrialRecoveryAttempts = from_json(
            json.loads(files.attempts.read_text())
        )
        self.database.store(recorded=measurements)
        self.database.store(recorded=attempts)
        self.database.store(recorded=record)
        files.record.unlink()
        files.recording.unlink()
        files.measurements.unlink()
        files.attempts.unlink()
        print(
            f"trial {record.number}: seed {record.seed}, {record.outcome}"
            + (f" at {record.failing_goal}" if record.failing_goal else "")
            + f", {len(record.triggers)} triggers",
            flush=True,
        )
