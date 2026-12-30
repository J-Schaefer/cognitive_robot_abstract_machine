"""
Running the cable demo once per trial, each in a process of its own, and as an experiment of many trials.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path

import numpy as np
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from experiments.daisy_cable_replanning.cable_demo import DemoScript
from experiments.daisy_cable_replanning.collisions import (
    ActiveMotionTracker,
    ArmCollisionRecorder,
    IllegalJointStateDatabase,
)
from experiments.daisy_cable_replanning.elbow_flip import ElbowFlipSettings
from experiments.daisy_cable_replanning.replanning import (
    ReplanningLog,
    ReplanningParameters,
    ReplanningTransformation,
    StallWatchedJoints,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ComposedReplanning,
    ElbowFlipRecovery,
    NearContact,
    NearIllegalJointState,
    PlannedPathRecovery,
    Recovery,
    ReplanningTrigger,
    RetraceRecentControlCycles,
    RetractTarget,
    RetractToLastSafeJointState,
    Retreat,
    ShoulderPanTurnRecovery,
    Stalling,
    StallingClearOfCollisions,
)
from experiments.daisy_cable_replanning.shoulder_pan_turn import (
    ShoulderPanTurnSettings,
)
from experiments.trial_review.database import (
    DatabaseFileName,
    EnvironmentDatabase,
    RunDatabase,
)
from experiments.trial_review.recording import (
    RecordedRun,
    TrialAttribute,
    TrialRecorder,
)
from krrood.adapters.json_serializer import from_json, to_json
from ompl import util as ompl_util
from semantic_digital_twin.adapters.mujoco_video_recording import (
    MujocoVideoRecorder,
    VideoResolution,
)
from semantic_digital_twin.adapters.multi_sim import MujocoCamera
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from daisy_cable_demo import CableWorkcellLayout

# %% command line of a trial


class Command(StrEnum):
    """
    The commands of the command line of the experiment.
    """

    RECORD = "record"
    """
    Run the demo repeatedly and record the illegal joint states.
    """

    REPLAN = "replan"
    """
    Run the demo repeatedly with replanning around recorded illegal joint states.
    """

    SUMMARIZE = "summarize"
    """
    Summarize a finished experiment, or compare a replanning experiment with the
    experiment of the same seeds without replanning.
    """

    JOINT_STATES = "joint-states"
    """
    Count the illegal joint states of a finished series: logged, duplicated, written,
    and within the guard's reach.
    """

    VIDEO = "video"
    """
    Record one seed with and without replanning and put the videos side by side.
    """

    BROWSE = "browse"
    """
    Open the window listing recorded illegal joint states and keeping chosen ones.
    """

    TRIAL = "trial"
    """
    Run the demo once; used by the other commands to run each trial in a process of its
    own.
    """


class TrialOption(StrEnum):
    """
    The options of the :attr:`Command.TRIAL` command.
    """

    NUMBER = "--number"
    SEED = "--seed"
    DIRECTORY = "--directory"
    ILLEGAL_JOINT_STATES = "--illegal-joint-states"
    COLLISION_AVOIDANCE = "--collision-avoidance"
    ON_STAGNATION = "--on-stagnation"
    ON_CONTACT = "--on-contact"
    CONTACT_DISTANCE = "--contact-distance"
    RETRACT_TO = "--retract-to"
    ELBOW_FLIP = "--elbow-flip"
    NO_RETRACE = "--no-retrace"
    JOINT_LIMIT_MARGIN = "--joint-limit-margin"
    SHOULDER_PAN_TURN = "--shoulder-pan-turn"
    TURN_WITH_COLLISION_AVOIDANCE = "--turn-with-collision-avoidance"
    TURN_OPPOSITE_IF_REFUSED = "--turn-opposite-if-refused"
    FLIP_WITH_COLLISION_AVOIDANCE = "--flip-with-collision-avoidance"
    ON_STALL_CLEAR_OF_COLLISIONS = "--on-stall-clear-of-collisions"
    STALL_WAITS_FOR_JOINTS = "--stall-waits-for-joints"
    JOINT_STANDSTILL_VELOCITY = "--joint-standstill-velocity"
    TASK_VARIATION = "--task-variation"
    VIDEO = "--video"
    RECORD = "--record"
    TICKS_PER_SAMPLE = "--ticks-per-sample"


class TrialAttributeName(StrEnum):
    """
    The attributes a trial is recorded with, besides the layout of its workcell.
    """

    SEED = "seed"
    ILLEGAL_JOINT_STATES = "illegal joint states"
    REPLANNED_MOTIONS = "replanned motions"


# %% noise


@dataclass(frozen=True, kw_only=True)
class TrialNoise:
    """
    How far each trial deviates from the nominal cable demo; every deviation is drawn
    uniformly between minus and plus its bound.
    """

    post_position: float = 0.03
    """
    Largest shift of the cable post in x and y, in metres.
    """

    post_yaw: float = 0.05
    """
    Largest rotation of the cable post about the vertical, in radians.
    """

    hanger_height: float = 0.0
    """
    Largest shift of the hanger along the post, in metres.
    """

    hanger_distance: float = 0.0
    """
    Largest change of the hanger's distance from the post axis, in metres.
    """

    cable_length: float = 0.0
    """
    Largest change of the cable's length, in metres.
    """

    def perturbed_layout(
        self, *, layout: CableWorkcellLayout, random_generator: np.random.Generator
    ) -> CableWorkcellLayout:
        """
        :return: The layout with the post shifted and rotated, and the hanger and the
            cable changed, by uniform noise; the post is drawn first, so a trial of the
            same seed places the post the same with every bound of the rest.
        """
        shift_x, shift_y = random_generator.uniform(
            -self.post_position, self.post_position, size=2
        )
        post_yaw = layout.post_yaw + random_generator.uniform(
            -self.post_yaw, self.post_yaw
        )
        return replace(
            layout,
            post_x=layout.post_x + shift_x,
            post_y=layout.post_y + shift_y,
            post_yaw=post_yaw,
            hanger_height_on_post=layout.hanger_height_on_post
            + random_generator.uniform(-self.hanger_height, self.hanger_height),
            hanger_distance_from_post=layout.hanger_distance_from_post
            + random_generator.uniform(-self.hanger_distance, self.hanger_distance),
            cable_length=layout.cable_length
            + random_generator.uniform(-self.cable_length, self.cable_length),
        )


class TaskVariation(StrEnum):
    """
    How widely the trials vary the task around the nominal cable demo.
    """

    POST_PLACEMENT = "post-placement"
    """
    The post shifts by up to 3 cm and turns by up to 0.05 rad; the rest is nominal.
    """

    WIDE = "wide"
    """
    The post shifts by up to 6 cm and turns by up to 0.15 rad, the hanger moves by up
    to 3 cm along the post and 1 cm away from it, and the cable is up to 5 cm longer or
    shorter.
    """

    @property
    def noise(self) -> TrialNoise:
        """
        :return: The bounds of the deviations of this variation.
        """
        match self:
            case TaskVariation.POST_PLACEMENT:
                return TrialNoise()
            case TaskVariation.WIDE:
                return TrialNoise(
                    post_position=0.06,
                    post_yaw=0.15,
                    hanger_height=0.03,
                    hanger_distance=0.01,
                    cable_length=0.05,
                )


# %% recording


@dataclass(frozen=True, kw_only=True)
class TrialRecording:
    """
    How densely a trial is recorded for review, into :attr:`TrialFiles.recording`.
    """

    ticks_per_sample: int = 5
    """
    How many ticks apart the world's degrees of freedom are recorded.
    """


# %% one trial


@dataclass
class TrialFiles:
    """
    The files a trial writes, all in one directory.
    """

    directory: Path
    """
    The directory of the files of all trials.
    """

    number: int
    """
    Number of the trial.
    """

    @property
    def collisions(self) -> Path:
        """
        :return: The log of the illegal joint states the trial ran into.
        """
        return self.directory / f"trial_{self.number:03d}.collisions.jsonl"

    @property
    def replanning(self) -> Path:
        """
        :return: The log of the motions the trial replanned.
        """
        return self.directory / f"trial_{self.number:03d}.replanning.jsonl"

    @property
    def output(self) -> Path:
        """
        :return: What the trial's process wrote to its output stream.
        """
        return self.directory / f"trial_{self.number:03d}.log"

    @staticmethod
    def entries_in(log: Path) -> int:
        """
        :return: The number of entries in a log of the trial, none if it never wrote it.
        """
        return len(log.read_text().splitlines()) if log.exists() else 0

    @property
    def recording(self) -> Path:
        """
        :return: The trial as recorded for review, a JSON encoded
            :class:`~experiments.trial_review.recording.RecordedTrial`.
        """
        return self.directory / f"trial_{self.number:03d}.recording.json"

    @property
    def errors(self) -> Path:
        """
        :return: What the trial's process wrote to its error stream.
        """
        return self.directory / f"trial_{self.number:03d}.errors.log"


@dataclass
class TrialResult:
    """
    How one trial ended.
    """

    number: int
    """
    Number of the trial.
    """

    seed: int
    """
    The seed the trial's noise was drawn with.
    """

    failure: str | None
    """
    The last line the trial wrote to its error stream if it failed, or ``None`` if it
    completed.
    """

    illegal_joint_states: int
    """
    How many illegal joint states the trial ran into.
    """

    replanned_motions: int
    """
    How many motions the trial replanned.
    """


@dataclass
class CableDemoTrial:
    """
    One run of the cable demo in a newly built, kinematically simulated world whose
    cable post is perturbed by seeded noise, logging every self-collision of the arms.
    """

    number: int
    """
    Number of the trial.
    """

    seed: int
    """
    The seed the noise is drawn with.
    """

    files: TrialFiles
    """
    The files the trial writes.
    """

    task_variation: TaskVariation = TaskVariation.POST_PLACEMENT
    """
    How far the trial deviates from the nominal demo.
    """

    illegal_joint_states: list[Path] = field(default_factory=list)
    """
    Databases of illegal joint states the motions are replanned around; none to perform
    the demo as it is.
    """

    video: Path | None = None
    """
    The file a video of the trial is written to, or ``None`` for no video.
    """

    collision_avoidance: bool = False
    """
    Whether Giskard avoids collisions in every stage but homing, as the demo does when
    asked to.
    """

    replans_on_stagnation: bool = False
    """
    Whether a motion that stops approaching its target is replanned; only used when
    there are no :attr:`illegal_joint_states` to replan around.
    """

    replans_on_contact: bool = False
    """
    Whether a motion replanned on stagnation is also replanned once its arm comes
    closer than :attr:`ReplanningParameters.contact_trigger_distance` to a body it may
    not touch.
    """

    replans_on_stall_clear_of_collisions: bool = False
    """
    Whether a motion replanned on stagnation is also stopped by
    :class:`StallingClearOfCollisions`, which fires together with the stall trigger when
    no pair of the arm's bodies is inside its buffer zone.
    """

    retract_target: RetractTarget | None = None
    """
    Where an arm whose motion is replanned on stagnation retracts to first, or ``None``
    to plan from where it got stuck.
    """

    elbow_flip: ElbowFlipSettings | None = None
    """
    How a motion replanned on stagnation is recovered by flipping the elbow, after
    retracting to :attr:`retract_target` if one is given, or ``None`` to plan a path
    with OMPL instead.
    """

    shoulder_pan_turn: ShoulderPanTurnSettings | None = None
    """
    How a motion replanned on stagnation is recovered by turning the shoulder pan joint
    half a turn, after retracting to :attr:`retract_target`, or ``None`` to plan a path
    with OMPL instead; ignored with :attr:`elbow_flip`.
    """

    recording: TrialRecording | None = None
    """
    Where the trial is recorded for review, or ``None`` to not record it.
    """

    replanning_parameters: ReplanningParameters = field(
        default_factory=ReplanningParameters
    )
    """
    When a motion gives way to a recovery and how the recovery is planned.
    """

    @property
    def command_line(self) -> list[str]:
        """
        :return: The command line that runs this trial in a process of its own.
        """
        arguments = [
            sys.executable,
            "-m",
            "experiments.daisy_cable_replanning",
            Command.TRIAL,
            TrialOption.NUMBER,
            str(self.number),
            TrialOption.SEED,
            str(self.seed),
            TrialOption.DIRECTORY,
            str(self.files.directory),
        ]
        if self.illegal_joint_states:
            arguments += [
                TrialOption.ILLEGAL_JOINT_STATES,
                *(str(path) for path in self.illegal_joint_states),
            ]
        if self.task_variation is not TaskVariation.POST_PLACEMENT:
            arguments += [TrialOption.TASK_VARIATION, self.task_variation]
        if self.video is not None:
            arguments += [TrialOption.VIDEO, str(self.video)]
        if self.collision_avoidance:
            arguments.append(TrialOption.COLLISION_AVOIDANCE)
        if self.replans_on_stagnation:
            arguments.append(TrialOption.ON_STAGNATION)
        if self.replans_on_contact:
            arguments += [
                TrialOption.ON_CONTACT,
                TrialOption.CONTACT_DISTANCE,
                repr(self.replanning_parameters.contact_trigger_distance),
            ]
        if self.replans_on_stall_clear_of_collisions:
            arguments.append(TrialOption.ON_STALL_CLEAR_OF_COLLISIONS)
        if self.retract_target is not None:
            arguments += [TrialOption.RETRACT_TO, self.retract_target]
        if self.elbow_flip is not None:
            arguments += [
                TrialOption.ELBOW_FLIP,
                TrialOption.JOINT_LIMIT_MARGIN,
                repr(self.elbow_flip.joint_limit_margin),
            ]
            if not self.elbow_flip.retraces:
                arguments.append(TrialOption.NO_RETRACE)
            if self.elbow_flip.avoids_collisions:
                arguments.append(TrialOption.FLIP_WITH_COLLISION_AVOIDANCE)
        if self.shoulder_pan_turn is not None:
            arguments.append(TrialOption.SHOULDER_PAN_TURN)
            if self.shoulder_pan_turn.avoids_collisions:
                arguments.append(TrialOption.TURN_WITH_COLLISION_AVOIDANCE)
            if self.shoulder_pan_turn.tries_opposite_direction:
                arguments.append(TrialOption.TURN_OPPOSITE_IF_REFUSED)
        if self.replanning_parameters.stall_watched_joints is not None:
            arguments += [
                TrialOption.STALL_WAITS_FOR_JOINTS,
                self.replanning_parameters.stall_watched_joints,
                TrialOption.JOINT_STANDSTILL_VELOCITY,
                repr(self.replanning_parameters.joint_standstill_velocity),
            ]
        if self.recording is not None:
            arguments += [
                TrialOption.RECORD,
                TrialOption.TICKS_PER_SAMPLE,
                str(self.recording.ticks_per_sample),
            ]
        return arguments

    def run_in_own_process(self) -> TrialResult:
        """
        Run the trial in a process of its own, so one trial's world and failures stay
        out of the next.

        :return: How the trial ended.
        """
        self.files.directory.mkdir(parents=True, exist_ok=True)
        with (
            self.files.output.open("w") as output,
            self.files.errors.open("w") as errors,
        ):
            process = subprocess.run(
                self.command_line, stdout=output, stderr=errors, check=False
            )
        # A DataclassException ends its message with a suggestion line; report the error.
        error_lines = [
            line
            for line in self.files.errors.read_text().splitlines()
            if not line.startswith("Suggestion:")
        ]
        result = TrialResult(
            number=self.number,
            seed=self.seed,
            failure=(
                None
                if process.returncode == 0
                else (
                    error_lines[-1]
                    if error_lines
                    else f"exit code {process.returncode}"
                )
            ),
            illegal_joint_states=self.files.entries_in(self.files.collisions),
            replanned_motions=self.files.entries_in(self.files.replanning),
        )
        print(
            f"trial {self.number}: {result.failure or 'completed'}, "
            f"{result.illegal_joint_states} illegal joint states, "
            f"{result.replanned_motions} replanned motions",
            flush=True,
        )
        return result

    def run(self) -> None:
        """
        Build the world and perform every stage of the demo in it, replacing the files
        an earlier run of the trial wrote.
        """
        # The logs are appended to while the trial runs.
        for log in (self.files.collisions, self.files.replanning, self.files.recording):
            log.unlink(missing_ok=True)
        random_generator = np.random.default_rng(self.seed)
        # OMPL draws from one generator per process, seeded once before any planner.
        ompl_util.RNG.setSeed(self.seed)
        world = self.world_with_parked_daisy()
        robot = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[
            0
        ]
        motion_tracker = ActiveMotionTracker()
        ArmCollisionRecorder(
            _world=world,
            robot=robot,
            motion_tracker=motion_tracker,
            log=self.files.collisions,
            trial=self.number,
            joint_names=IllegalJointStateDatabase.for_daisy_arms().joint_names,
        )
        demo = DemoScript.daisy_cable_demo().load()
        layout = self.task_variation.noise.perturbed_layout(
            layout=demo.CableWorkcellLayout(), random_generator=random_generator
        )
        workcell = demo.CableWorkcell.find_or_add_to(world, robot, layout)
        transformations = self._plan_transformations(motion_tracker)
        plans = demo.CableDemoPlans(robot=robot, workcell=workcell)
        recorder = self._start_video(world)
        stall_watched_degrees_of_freedom = self.stall_watched_degrees_of_freedom(
            robot=robot
        )
        trial_recorder = TrialRecorder(
            ticks_per_sample=(
                self.recording.ticks_per_sample if self.recording is not None else 1
            )
        )
        with ExitStack() as stack:
            if recorder is not None:
                # Also written when a stage fails, which is often what the video shows.
                stack.callback(lambda: recorder.stop().write(self.video))
            if self.recording is not None:
                # Pushed, so the recording also learns of the error a stage failed with.
                stack.push(
                    lambda exception_type, exception, traceback: self._write_recording(
                        trial_recorder=trial_recorder,
                        layout_attributes=self._layout_attributes(
                            layout=layout, nominal=demo.CableWorkcellLayout()
                        ),
                        exception=exception,
                    )
                )
            for stage in demo.CableDemoStage:
                motion_tracker.begin_stage(stage=stage)
                trial_recorder.begin_plan(name=str(stage))
                executor = KinematicallySimulatedPlanExecutor(
                    context=StatechartContext.with_extensions(
                        world=world,
                        extensions=[
                            RobotAccess(robot=robot),
                            PlanRewriting(transformations=list(transformations)),
                        ],
                    ),
                    # Homing starts from wherever the arms are, as in the demo.
                    collision_avoidance=self.collision_avoidance
                    and stage is not demo.CableDemoStage.HOME,
                    moving_degrees_of_freedom=stall_watched_degrees_of_freedom,
                    standstill_velocity=self.replanning_parameters.joint_standstill_velocity,
                    extensions=[motion_tracker]
                    + ([trial_recorder] if self.recording is not None else []),
                )
                statechart = Statechart(context=executor.context)
                statechart.add_node(node=plans.for_stage(stage))
                executor.compile(statechart=statechart)
                executor.execute()

    def stall_watched_degrees_of_freedom(
        self, *, robot: DAiSy
    ) -> list[DegreeOfFreedom]:
        """
        :param robot: The robot performing the trial.
        :return: The joints of both arms whose motion keeps the executor from giving up
            on a motion: those of :attr:`ReplanningParameters.stall_watched_joints`, or
            the elbow and wrist joints if it names none.
        """
        watched_joints = (
            self.replanning_parameters.stall_watched_joints
            or StallWatchedJoints.ELBOW_AND_WRIST
        )
        return [
            connection.dof
            for arm in robot.all_arms
            for connection in watched_joints.watched_connections(arm=arm)
        ]

    @staticmethod
    def world_with_parked_daisy() -> World:
        """
        :return: A new world of DAiSy with its arms parked, before the workcell is added.
        """
        world = URDFParser.from_file(file_path=DAiSy.get_ros_file_path()).create_world()
        DAiSy.from_world(world=world)
        robot = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[
            0
        ]
        for arm in robot.all_arms:
            arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
                world=world
            )
        return world

    def _write_recording(
        self,
        *,
        trial_recorder: TrialRecorder,
        layout_attributes: list[TrialAttribute],
        exception: BaseException | None,
    ) -> None:
        """
        Write the trial as recorded to :attr:`TrialFiles.recording`; the run storing it
        in its database reads it from there, so the trial's process does not load the
        database's mappings.

        :param exception: The error the trial ended with, ``None`` if it completed.
        """
        recorded_trial = trial_recorder.recorded_trial(
            number=self.number,
            failure=(
                None
                if exception is None
                else f"{type(exception).__name__}: {exception}"
            ),
            attributes=[
                TrialAttribute(name=TrialAttributeName.SEED, value=str(self.seed)),
                TrialAttribute(
                    name=TrialAttributeName.ILLEGAL_JOINT_STATES,
                    value=str(self.files.entries_in(self.files.collisions)),
                ),
                TrialAttribute(
                    name=TrialAttributeName.REPLANNED_MOTIONS,
                    value=str(self.files.entries_in(self.files.replanning)),
                ),
                *layout_attributes,
            ],
        )
        self.files.recording.write_text(json.dumps(to_json(recorded_trial)))

    @staticmethod
    def _layout_attributes(
        *, layout: CableWorkcellLayout, nominal: CableWorkcellLayout
    ) -> list[TrialAttribute]:
        """
        :return: The values of the layout that differ from the nominal one.
        """
        nominal_values = asdict(nominal)
        return [
            TrialAttribute(name=name, value=f"{value:.4f}")
            for name, value in asdict(layout).items()
            if value != nominal_values[name]
        ]

    def _plan_transformations(
        self, motion_tracker: ActiveMotionTracker
    ) -> list[ReplanningTransformation]:
        """
        :return: The transformation replanning around the illegal joint states, or on
            stagnation, and on contact if asked, by OMPL, an elbow flip or a shoulder
            pan turn, if the trial replans at all.
        """
        replanning_log = ReplanningLog(
            path=self.files.replanning, trial=self.number, motion_tracker=motion_tracker
        )
        if self.illegal_joint_states:
            illegal_joint_states = IllegalJointStateDatabase.load_merged(
                self.illegal_joint_states
            )
            return [
                ComposedReplanning(
                    parameters=self.replanning_parameters,
                    replanning_log=replanning_log,
                    triggers=[
                        NearIllegalJointState(illegal_joint_states=illegal_joint_states)
                    ],
                    retreat=RetractToLastSafeJointState(avoids_collisions=True),
                    recovery=PlannedPathRecovery(
                        avoids_collisions=True,
                        illegal_joint_states=illegal_joint_states,
                    ),
                )
            ]
        if not self.replans_on_stagnation:
            return []
        triggers: list[ReplanningTrigger] = [Stalling()]
        if self.replans_on_contact:
            triggers.append(NearContact())
        if self.replans_on_stall_clear_of_collisions:
            triggers.append(StallingClearOfCollisions())
        return [
            ComposedReplanning(
                parameters=self.replanning_parameters,
                replanning_log=replanning_log,
                triggers=triggers,
                retreat=self._retreat(),
                recovery=self._recovery(),
            )
        ]

    def _recovery(self) -> Recovery:
        """
        :return: How a motion replanned on stagnation is recovered.
        """
        if self.elbow_flip is not None:
            return ElbowFlipRecovery(
                avoids_collisions=self.elbow_flip.avoids_collisions,
                joint_limit_margin=self.elbow_flip.joint_limit_margin,
            )
        if self.shoulder_pan_turn is not None:
            return ShoulderPanTurnRecovery(
                avoids_collisions=self.shoulder_pan_turn.avoids_collisions,
                tries_opposite_direction=(
                    self.shoulder_pan_turn.tries_opposite_direction
                ),
            )
        return PlannedPathRecovery(avoids_collisions=False)

    def _retreat(self) -> Retreat | None:
        """
        :return: Where the arm of a motion replanned on stagnation retracts to before
            it is recovered: :attr:`retract_target` if given, otherwise its recent
            control cycles, with collision avoidance on, before an elbow flip that
            retraces.
        """
        if self.retract_target is not None:
            return self.retract_target.retreat(parameters=self.replanning_parameters)
        if self.elbow_flip is not None and self.elbow_flip.retraces:
            return RetraceRecentControlCycles(avoids_collisions=True)
        return None

    def _start_video(self, world: World) -> MujocoVideoRecorder | None:
        """
        :return: A recorder capturing the world from now on, if a video is wanted.
        """
        if self.video is None:
            return None
        resolution = VideoResolution(width=640, height=480)
        recorder = MujocoVideoRecorder(
            world=world,
            capture_every_n_state_changes=8,
            resolution=resolution,
            camera=self._work_area_camera(world, resolution),
        )
        recorder.start()
        return recorder

    @staticmethod
    def _work_area_camera(world: World, resolution: VideoResolution) -> MujocoCamera:
        """
        :return: A camera, newly attached to the world's root, looking diagonally down
            at the arms and the cable hanger.
        """
        work_area = np.array([[-0.1, -0.2, 0.6], [0.9, 1.3, 1.5]])
        pose = MujocoCamera.overview_pose(bounds=work_area, distance_factor=0.75)
        # MuJoCo orders the quaternion scalar first, Quaternion.to_np scalar last.
        x, y, z, w = pose.quaternion.to_np().tolist()
        camera = MujocoCamera(
            name="cable_demo_camera",
            body=world.root,
            position=pose.position.to_np()[:3].tolist(),
            quaternion=[w, x, y, z],
            resolution=[float(resolution.width), float(resolution.height)],
        )
        world.root.add_simulator_property(simulator_property=camera)
        return camera


# %% experiment


@dataclass
class CableDemoExperiment:
    """
    Runs the cable demo a number of times, each trial in a process of its own, and
    collects the illegal joint states of all trials into one database.
    """

    output_directory: Path
    """
    Directory the trial files, the trial results and the database are written to.
    """

    trials: int = 100
    """
    How many times the demo is run.
    """

    first_seed: int = 0
    """
    Seed of the first trial; each further trial uses the next one.
    """

    workers: int = 2
    """
    How many trials run at the same time.
    """

    task_variation: TaskVariation = TaskVariation.POST_PLACEMENT
    """
    How far every trial deviates from the nominal demo.
    """

    illegal_joint_states: list[Path] = field(default_factory=list)
    """
    Databases of illegal joint states the motions are replanned around; none to perform
    the demo as it is.
    """

    collision_avoidance: bool = False
    """
    Whether Giskard avoids collisions in every stage of every trial but homing.
    """

    replans_on_stagnation: bool = False
    """
    Whether the trials replan a motion that stops approaching its target.
    """

    replans_on_contact: bool = False
    """
    Whether the trials also replan a motion replanned on stagnation once its arm nearly
    touches a body it may not touch.
    """

    retract_target: RetractTarget | None = None
    """
    Where an arm whose motion is replanned on stagnation retracts to first, or ``None``
    to plan from where it got stuck.
    """

    elbow_flip: ElbowFlipSettings | None = None
    """
    How a motion replanned on stagnation is recovered by flipping the elbow, after
    retracting to :attr:`retract_target` if one is given, or ``None`` to plan a path
    with OMPL instead.
    """

    shoulder_pan_turn: ShoulderPanTurnSettings | None = None
    """
    How a motion replanned on stagnation is recovered by turning the shoulder pan joint
    half a turn, after retracting to :attr:`retract_target`, or ``None`` to plan a path
    with OMPL instead; ignored with :attr:`elbow_flip`.
    """

    removes_duplicate_poses: bool = True
    """
    Whether states that repeat an earlier pose are left out of the database written
    after all trials; the trials' own logs keep every state.
    """

    duplicate_tolerance: float = 0.02
    """
    Largest joint difference, in radians, at which two states with the same colliding
    joints count as the same pose, the spacing the recorder logs states at.
    """

    ticks_per_sample: int = 5
    """
    How many ticks apart the trials record the world's degrees of freedom for review.
    """

    replanning_parameters: ReplanningParameters = field(
        default_factory=ReplanningParameters
    )
    """
    When a motion gives way to a recovery and how the recovery is planned.
    """

    @property
    def database_path(self) -> Path:
        """
        :return: The file the illegal joint states of all trials are written to.
        """
        return self.output_directory / "illegal_joint_states.json"

    @property
    def results_path(self) -> Path:
        """
        :return: The file the result of every trial is written to.
        """
        return self.output_directory / "trial_results.json"

    def run(self) -> list[TrialResult]:
        """
        Run every trial, then write the trial results and the database of the illegal
        joint states they ran into.

        :return: The result of every trial.
        """
        trial_directory = self.output_directory / "trials"
        trial_directory.mkdir(parents=True, exist_ok=True)
        run_database = self._start_recording()
        trials = [
            CableDemoTrial(
                number=number,
                seed=self.first_seed + number,
                files=TrialFiles(directory=trial_directory, number=number),
                task_variation=self.task_variation,
                illegal_joint_states=self.illegal_joint_states,
                collision_avoidance=self.collision_avoidance,
                replans_on_stagnation=self.replans_on_stagnation,
                replans_on_contact=self.replans_on_contact,
                retract_target=self.retract_target,
                elbow_flip=self.elbow_flip,
                shoulder_pan_turn=self.shoulder_pan_turn,
                replanning_parameters=self.replanning_parameters,
                recording=TrialRecording(ticks_per_sample=self.ticks_per_sample),
            )
            for number in range(self.trials)
        ]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(
                pool.map(
                    lambda trial: self._run_and_store(
                        trial=trial, run_database=run_database
                    ),
                    trials,
                )
            )

        self.results_path.write_text(json.dumps(to_json(results)))
        self.collected_database(trials).save(self.database_path)
        return results

    def _run_and_store(
        self, *, trial: CableDemoTrial, run_database: RunDatabase
    ) -> TrialResult:
        """
        Run the trial in a process of its own and store its recording, if it wrote one,
        in the run's database.

        :return: How the trial ended.
        """
        result = trial.run_in_own_process()
        if trial.files.recording.exists():
            run_database.store(
                recorded=from_json(json.loads(trial.files.recording.read_text()))
            )
        return result

    def _start_recording(self) -> RunDatabase:
        """
        Create the run's review database, replacing one of an earlier run, and store the
        nominal world in the series' database of environments unless it holds it.

        :return: The run's review database.
        """
        run_database = RunDatabase(path=self.output_directory / DatabaseFileName.TRIALS)
        run_database.path.unlink(missing_ok=True)
        environment_database = EnvironmentDatabase(
            path=self.output_directory.parent / DatabaseFileName.ENVIRONMENTS
        )
        world = CableDemoTrial.world_with_parked_daisy()
        demo = DemoScript.daisy_cable_demo().load()
        demo.CableWorkcell.find_or_add_to(
            world,
            world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0],
            demo.CableWorkcellLayout(),
        )
        run_database.store(
            recorded=RecordedRun(
                name=self.output_directory.name,
                command_line=" ".join(sys.argv),
                commit=subprocess.run(
                    ["git", "describe", "--always", "--dirty"],
                    capture_output=True,
                    text=True,
                    cwd=Path(__file__).parent,
                    check=False,
                ).stdout.strip(),
                environment_database=str(Path("..") / DatabaseFileName.ENVIRONMENTS),
                environment_name=environment_database.store_once(
                    label="daisy_cable_workcell", world=world
                ),
            )
        )
        return run_database

    def collected_database(
        self, trials: list[CableDemoTrial]
    ) -> IllegalJointStateDatabase:
        """
        :return: The illegal joint states the trials logged, without repeated poses if
            :attr:`removes_duplicate_poses`.
        """
        database = IllegalJointStateDatabase.for_daisy_arms()
        for trial in trials:
            if trial.files.collisions.exists():
                database.extend_from_log(trial.files.collisions)
        if not self.removes_duplicate_poses:
            return database
        distinct = database.without_duplicate_poses(self.duplicate_tolerance)
        print(
            f"{len(database.illegal_joint_states) - len(distinct.illegal_joint_states)}"
            f" of {len(database.illegal_joint_states)} illegal joint states repeat a "
            f"pose within {self.duplicate_tolerance} rad and were left out",
            flush=True,
        )
        return distinct
