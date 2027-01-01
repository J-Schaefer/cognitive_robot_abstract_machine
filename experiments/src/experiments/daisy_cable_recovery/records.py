"""
What a trial records of its triggers and of how it ended, and the executor extension
recording it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from coraplex.exceptions import MotionDidNotFinish
from coraplex.plans.failures import (
    MotionExceededSimulationTimeLimit,
    MotionMadeNoProgress,
    MotionViolatedCollisionAvoidance,
)
from cramph.composites import StoppedWhenTrue
from cramph.data_types import ObservationStateValue
from cramph.monitors import CountSimulationTimeSeconds
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from cramph.node import StatechartNode
from experiments.daisy_cable_recovery.exceptions import (
    ContactDuringRecovery,
    GoalUnreachable,
)
from experiments.daisy_cable_recovery.goals import DemoGoalTracker
from experiments.daisy_cable_recovery.monitors import (
    JointsNotFollowing,
    ObservedGoal,
    Oscillating,
    WristSingularity,
)
from experiments.daisy_cable_replanning.collisions import IllegalJointStateDatabase
from experiments.daisy_cable_replanning.exceptions import (
    BothHandsHoldTheCable,
    NoCollisionFreeStraightJointPath,
    NoElbowFlipWithinJointLimits,
    NoJointPathFound,
    NoShoulderPanTurnWithinJointLimits,
    NoValidGoalConfiguration,
    NoWristFlipWithinJointLimits,
)
from experiments.daisy_cable_replanning.replanning import MovingArm
from experiments.daisy_cable_replanning.replanning_strategies import (
    ArmNearContact,
    StalledClearOfCollisions,
)
from experiments.daisy_cable_replanning.straight_joint_paths import StraightJointPath
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood.exceptions import DataclassException
from semantic_digital_twin.robots.daisy import DAiSy, DAiSyJoint, DAiSyRightArm
from semantic_digital_twin.semantic_annotations.cable import Cable
from typing_extensions import Self

# %% outcomes


class TrialOutcome(StrEnum):
    """
    How a trial ended.
    """

    COMPLETED = "completed"
    """
    Every stage was performed.
    """

    STALLED = "stalled"
    """
    A goal made no progress for Giskard's 5 s limit and nothing recovered it.
    """

    STUCK_AGAIN = "stuck again after the recovery"
    """
    A trigger stopped a goal that no recovery was left for, or the recovery itself was
    stopped, see :attr:`AttemptOutcome.RECOVERY_STOPPED`.
    """

    COLLISION_VIOLATION = "collision violation"
    """
    Two bodies touched that may not.
    """

    RECOVERY_COLLIDES = "recovery refused, path collides"
    """
    The path of a recovery was refused because it collides.
    """

    RECOVERY_REFUSED = "recovery refused, other reason"
    """
    A recovery was refused because both hands hold the cable or a joint limit is in the
    way.
    """

    TIME_LIMIT = "time limit"
    """
    A stage took longer than its simulated time limit.
    """

    GOAL_UNREACHABLE = "goal unreachable"
    """
    A goal was given up because no configuration reaches it without a collision.
    """

    OTHER = "other"
    """
    Any other error, see :attr:`RecoveryTrialRecord.failure`.
    """

    @classmethod
    def from_error(cls, *, error: BaseException | None) -> Self:
        """
        :param error: What the trial raised, ``None`` if it completed.
        """
        match error:
            case None:
                return cls.COMPLETED
            case MotionMadeNoProgress():
                return cls.STALLED
            case MotionDidNotFinish():
                return cls.STUCK_AGAIN
            case MotionViolatedCollisionAvoidance() | ContactDuringRecovery():
                return cls.COLLISION_VIOLATION
            case NoCollisionFreeStraightJointPath():
                return cls.RECOVERY_COLLIDES
            case (
                BothHandsHoldTheCable()
                | NoShoulderPanTurnWithinJointLimits()
                | NoElbowFlipWithinJointLimits()
                | NoWristFlipWithinJointLimits()
            ):
                return cls.RECOVERY_REFUSED
            case GoalUnreachable():
                return cls.GOAL_UNREACHABLE
            case MotionExceededSimulationTimeLimit():
                return cls.TIME_LIMIT
            case _:
                return cls.OTHER


# %% monitors by name


class MonitorKind(StrEnum):
    """
    What a monitor watches for.
    """

    STALLING = "stalling"
    """
    See :class:`~experiments.daisy_cable_replanning.replanning_strategies.Stalling`.
    """

    STALLING_CLEAR_OF_COLLISIONS = "stalling clear of collisions"
    """
    See :class:`StalledClearOfCollisions`.
    """

    NEAR_CONTACT = "near contact"
    """
    See :class:`ArmNearContact`.
    """

    WRIST_SINGULARITY = "wrist singularity"
    """
    See :class:`WristSingularity`.
    """

    OSCILLATION = "oscillation"
    """
    See :class:`Oscillating`.
    """

    NOT_FOLLOWING = "joints not following"
    """
    See :class:`JointsNotFollowing`.
    """

    GOAL_TIME_LIMIT = "goal time limit"
    """
    See :class:`~experiments.daisy_cable_recovery.monitors.GoalTakingTooLong`.
    """


@dataclass(frozen=True, order=True, kw_only=True)
class MonitorSetting:
    """
    A monitor and the setting that tells it apart from others of its kind.
    """

    kind: MonitorKind
    """
    What the monitor watches for.
    """

    threshold: float
    """
    When it fires: seconds without progress for the stalls and the oscillation, seconds
    since the goal started for its time limit, metres for near contact, and radians for
    the others.
    """

    waits_for_joints: bool = False
    """
    Whether a stall only counts while the elbow and the wrist stand still.
    """

    @classmethod
    def from_monitor(cls, *, monitor: StatechartNode) -> Self | None:
        """
        :param monitor: A node of a statechart.
        :return: The setting of the monitor, ``None`` if it is none of
            :class:`MonitorKind`.
        """
        match monitor:
            case Stalled():
                return cls(
                    kind=MonitorKind.STALLING,
                    threshold=monitor.timeout.total_seconds(),
                    waits_for_joints=bool(monitor.moving_degrees_of_freedom),
                )
            case StalledClearOfCollisions():
                return cls(
                    kind=MonitorKind.STALLING_CLEAR_OF_COLLISIONS,
                    threshold=monitor.stalled.timeout.total_seconds(),
                    waits_for_joints=bool(monitor.stalled.moving_degrees_of_freedom),
                )
            case ArmNearContact():
                return cls(
                    kind=MonitorKind.NEAR_CONTACT,
                    threshold=max(
                        check.distance
                        for check in monitor.contact_pairs.collision_checks
                    ),
                )
            case WristSingularity():
                return cls(
                    kind=MonitorKind.WRIST_SINGULARITY,
                    threshold=monitor.smallest_turn,
                )
            case Oscillating():
                return cls(
                    kind=MonitorKind.OSCILLATION,
                    threshold=monitor.stalled.timeout.total_seconds(),
                )
            case JointsNotFollowing():
                return cls(
                    kind=MonitorKind.NOT_FOLLOWING, threshold=monitor.largest_lag
                )
            case CountSimulationTimeSeconds():
                return cls(kind=MonitorKind.GOAL_TIME_LIMIT, threshold=monitor.seconds)
            case _:
                return None

    def __str__(self) -> str:
        """
        :return: The setting as shown in tables, such as ``near contact 0.001``.
        """
        waits = ", waits for joints" if self.waits_for_joints else ""
        return f"{self.kind} {self.threshold:g}{waits}"


# %% injected faults


class FaultKind(StrEnum):
    """
    How a joint is kept from moving freely.
    """

    HOLD = "hold"
    """
    The joint does not move at all, as when the arm is caught.
    """

    SPRING = "spring"
    """
    The joint moves less the further it gets from where the goal started, as when the
    arm pulls on something that gives way.
    """

    LIMIT = "limit"
    """
    The position limits of the joint close in around where the goal started, which
    Giskard knows of.
    """


@dataclass(frozen=True, kw_only=True)
class InjectedFault:
    """
    A fault of one joint while one goal runs.
    """

    kind: FaultKind
    """
    How the joint is kept from moving freely.
    """

    joint: str
    """
    Name of the joint.
    """

    goal: str
    """
    The goal the fault lasts for, however often it runs, see :class:`DemoGoal`.
    """


# %% records


@dataclass(kw_only=True)
class ClosePair:
    """
    Two bodies near each other.
    """

    first_body: str
    """
    Name of one of the bodies.
    """

    second_body: str
    """
    Name of the other body.
    """

    distance: float
    """
    Distance between the bodies in metres, negative if they overlap.
    """

    buffer_zone_distance: float
    """
    Distance in metres below which Giskard keeps the bodies apart.
    """

    def is_inside_buffer_zone(self, *, tolerance: float = 1e-4) -> bool:
        """
        :param tolerance: How far inside in metres still counts as outside; the left
            shoulder rests 0.04 mm inside its buffer zone to the table.
        :return: Whether collision avoidance pushes the bodies apart.
        """
        return self.buffer_zone_distance - self.distance > tolerance


@dataclass(kw_only=True)
class TriggerRecord:
    """
    A trigger that fired, with the state it fired in.
    """

    goal: str
    """
    The goal that ran, see :class:`DemoGoal`.
    """

    attempt: int
    """
    How often the goal was started by then.
    """

    monitor: MonitorSetting
    """
    The monitor that fired.
    """

    stops_goal: bool
    """
    Whether the trigger stopped the goal, rather than only observing it.
    """

    time: float
    """
    Simulated seconds since the trial started.
    """

    arm: str
    """
    Name of the arm the goal moves.
    """

    joint_positions: list[float]
    """
    Exact positions of the joints of both arms, in the order of
    :meth:`IllegalJointStateDatabase.for_daisy_arms`.
    """

    close_pairs: list[ClosePair]
    """
    The pairs of bodies inside or just outside their buffer zone, the one deepest inside
    first.
    """

    closed_grippers: list[str]
    """
    Names of the arms whose gripper is closed, which hold the cable in the demo.
    """

    cable_parent: str
    """
    Name of the body the cable is attached to.
    """

    limiting_joints: list[str]
    """
    Names of the joints whose position limit blocks the goal; only known for stalls that
    did not stop the goal.
    """

    lagging_joints: list[str]
    """
    Names of the joints that do not follow their commands, if the monitor watches that.
    """

    covered_distances: list[float]
    """
    How far each joint of the arm moved over the last second in radians, there and back
    added up; only known for an oscillation.
    """

    net_movements: list[float]
    """
    How far each joint of the arm is from where it was a second ago, in radians; only
    known for an oscillation.
    """

    @property
    def wrist_2_position(self) -> float:
        """
        :return: The position of the second wrist joint of the arm the goal moves.
        """
        joint = (
            DAiSyJoint.RIGHT_WRIST_2
            if self.arm == DAiSyRightArm.__name__
            else DAiSyJoint.LEFT_WRIST_2
        )
        joint_names = IllegalJointStateDatabase.for_daisy_arms().joint_names
        return self.joint_positions[joint_names.index(joint)]


@dataclass(kw_only=True)
class RecoveryTrialRecord:
    """
    How a trial went: its options, its triggers and its outcome.
    """

    number: int
    """
    The number of the trial in its run, see
    :attr:`~experiments.trial_review.recording.RecordedTrial.number`.
    """

    seed: int
    """
    The seed the trial's workcell was drawn with.
    """

    options: list[str]
    """
    The options the trial ran with, as on the command line, without its number, seed and
    directory.
    """

    injected_fault: InjectedFault | None
    """
    The fault injected into the trial, ``None`` if there was none.
    """

    outcome: TrialOutcome
    """
    How the trial ended.
    """

    failure: str | None
    """
    The type and message of the error the trial ended with, ``None`` if it completed.
    """

    failing_goal: str | None
    """
    The goal the trial ended in, see :class:`DemoGoal`; ``None`` if it completed.
    """

    failing_attempt: int | None
    """
    How often the failing goal had been started; ``None`` if the trial completed.
    """

    end_time: float
    """
    Simulated seconds the trial took.
    """

    close_pairs_at_end: list[ClosePair]
    """
    The close pairs when the trial ended, see :attr:`TriggerRecord.close_pairs`.
    """

    self_collisions: int
    """
    How many joint states were logged in which the robot touched itself.
    """

    triggers: list[TriggerRecord]
    """
    Every trigger that fired, in order of time.
    """

    def has_fault_seen_by(self, *, trigger: TriggerRecord) -> bool:
        """
        :param trigger: A trigger of the trial.
        :return: Whether the trigger names the joint a fault was injected into, while it
            had that fault.
        """
        return (
            self.injected_fault is not None
            and trigger.goal == self.injected_fault.goal
            and self.injected_fault.joint
            in (*trigger.limiting_joints, *trigger.lagging_joints)
        )


@dataclass(kw_only=True)
class SmallestDistance:
    """
    How close two bodies came over a trial.
    """

    pair: ClosePair
    """
    The bodies, at their smallest distance.
    """

    goal: str
    """
    The goal that had started last, see :class:`DemoGoal`.
    """

    time: float
    """
    Simulated seconds since the trial started.
    """


@dataclass(kw_only=True)
class TrialMeasurements:
    """
    What a trial cost and how close its bodies came.
    """

    number: int
    """
    See :attr:`RecoveryTrialRecord.number`.
    """

    seed: int
    """
    See :attr:`RecoveryTrialRecord.seed`.
    """

    computing_time: float
    """
    Processor seconds the trial took, over all threads of its process.
    """

    elapsed_time: float
    """
    Seconds the trial took on the clock, which grow with the other load of the machine.
    """

    smallest_distances: list[SmallestDistance]
    """
    One entry per pair of bodies that came closer than
    :attr:`TriggerRecorder.close_pair_clearance` to its buffer zone.
    """


# %% attempts at recovering a goal


class Strategy(StrEnum):
    """
    A way of recovering a goal that a trigger stopped.
    """

    PAN_TURN = "pan-turn"
    """
    S1: half a turn of the shoulder pan, in the opposite direction if the first one
    collides.
    """

    ELBOW_FLIP = "elbow-flip"
    """
    S2: the elbow bent the other way.
    """

    WRIST_FLIP = "wrist-flip"
    """
    S3: the second wrist joint bent the other way.
    """

    PLANNED_PATH = "planned-path"
    """
    S4: a path OMPL plans to a configuration reaching the goal without a collision.
    """

    RETRY = "retry"
    """
    S5: nothing but the retrace.
    """

    WRIST_TURN = "wrist-turn"
    """
    The second wrist joint turned away from its singular angle where the goal was
    stopped.
    """

    @property
    def retraces_first(self) -> bool:
        """
        :return: Whether the arm retraces the whole motion before the strategy. The wrist
            turn does not, since the wrist is singular only where the goal was stopped.
        """
        return self is not Strategy.WRIST_TURN


class PathCheck(StrEnum):
    """
    What came out of looking for the path of a strategy.
    """

    FREE = "free"
    """
    The path is free of collisions.
    """

    COLLIDES = "collides"
    """
    Every path the strategy could take collides.
    """

    BEYOND_JOINT_LIMITS = "beyond joint limits"
    """
    The strategy ends too close to a joint limit or behind it.
    """

    BOTH_HANDS_ON_CABLE = "both hands on the cable"
    """
    The arm may not swing, since both hands hold the cable.
    """

    NO_FREE_GOAL_CONFIGURATION = "no free goal configuration"
    """
    Every configuration found for the goal collides.
    """

    NO_PATH_FOUND = "no path found"
    """
    The planner found no path in its time.
    """

    NOT_NEEDED = "not needed"
    """
    The strategy moves the arm along no path of its own.
    """

    NOT_LOOKED_FOR = "not looked for"
    """
    The attempt ended before the strategy started.
    """

    @classmethod
    def from_refusal(cls, *, refusal: DataclassException) -> Self:
        """
        :param refusal: Why a path was refused.
        """
        match refusal:
            case BothHandsHoldTheCable():
                return cls.BOTH_HANDS_ON_CABLE
            case NoValidGoalConfiguration():
                return cls.NO_FREE_GOAL_CONFIGURATION
            case NoJointPathFound():
                return cls.NO_PATH_FOUND
            case NoCollisionFreeStraightJointPath():
                return cls.COLLIDES
            case _:
                return cls.BEYOND_JOINT_LIMITS


class AttemptOutcome(StrEnum):
    """
    How an attempt at recovering a goal ended.
    """

    GOAL_REACHED = "goal reached"
    """
    The goal ran again and was reached.
    """

    STOPPED_AGAIN = "stopped again"
    """
    A trigger stopped the goal again.
    """

    REFUSED = "refused"
    """
    The path was refused and the next strategy started where the arm was.
    """

    RECOVERY_STOPPED = "recovery stopped"
    """
    The retrace or the strategy stalled or came too close to something, so it was
    stopped without a contact. The goal runs again only if another strategy is left.
    """

    CONTACT = "contact"
    """
    Two bodies touched that may not, in the recovery or in the goal after it.
    """

    GOAL_UNREACHABLE = "goal unreachable"
    """
    The goal was given up, since no configuration reaches it without a collision.
    """

    OTHER = "other"
    """
    The trial ended for another reason, see :attr:`RecoveryTrialRecord.outcome`.
    """


@dataclass(kw_only=True)
class RecoveryAttempt:
    """
    One strategy tried on a goal that a trigger stopped, from the trigger until the goal
    was reached or stopped again.
    """

    goal: str
    """
    The goal, see :class:`DemoGoal`.
    """

    stopped_attempt: int
    """
    See :attr:`TriggerRecord.attempt` of the trigger that stopped the goal.
    """

    strategy: Strategy
    """
    What was tried.
    """

    start_time: float
    """
    Simulated seconds since the trial started at which the goal was stopped.
    """

    free_goal_configurations: int
    """
    How many configurations, counted without full turns, reach the goal without a
    collision.
    """

    path_check: PathCheck = PathCheck.NOT_LOOKED_FOR
    """
    What came out of looking for the path of the strategy.
    """

    refusal: str | None = None
    """
    The message of the refusal, ``None`` if the path was not refused.
    """

    chosen_goal: int | None = None
    """
    See :attr:`~experiments.daisy_cable_replanning.straight_joint_paths.StraightJointPath.chosen_goal`;
    for a pan turn and a wrist turn, 1 is the opposite direction. Unknown for a planned
    path.
    """

    stopped_by: MonitorSetting | None = None
    """
    The monitor that stopped the recovery, if one did.
    """

    outcome: AttemptOutcome = AttemptOutcome.OTHER
    """
    How the attempt ended.
    """

    restart_time: float | None = None
    """
    Simulated seconds since the trial started at which the goal ran again, ``None`` if it
    did not.
    """

    end_time: float = 0.0
    """
    Simulated seconds since the trial started at which the attempt ended.
    """

    smallest_distance: ClosePair | None = None
    """
    The bodies of the arm that came closest over the attempt, ``None`` if none was near
    its buffer zone.
    """

    joint_rotations: list[float] = field(default_factory=lambda: [0.0] * 6)
    """
    How far each joint of the arm turned over the attempt in radians, there and back
    added up, from the shoulder pan to the third wrist joint.
    """

    further_goals_reached: int = 0
    """
    How many goals after this one were reached before the next trigger.
    """

    @property
    def is_refused(self) -> bool:
        """
        :return: Whether the strategy had no path, so the next one started, or, after the
            last one, the goal ran again.
        """
        return self.refusal is not None


@dataclass(kw_only=True)
class TrialRecoveryAttempts:
    """
    Every attempt at recovering a goal of a trial.
    """

    number: int
    """
    See :attr:`RecoveryTrialRecord.number`.
    """

    seed: int
    """
    See :attr:`RecoveryTrialRecord.seed`.
    """

    attempts: list[RecoveryAttempt]
    """
    The attempts, in order of time.
    """


# %% recording


@dataclass(kw_only=True)
class TriggerRecorder(TickingExecutorExtension):
    """
    Records every trigger of a trial on the tick it fires, over every executor it
    extends, one after another.
    """

    robot: DAiSy
    """
    The robot performing the trial.
    """

    cable: Cable
    """
    The cable the robot handles.
    """

    goal_tracker: DemoGoalTracker
    """
    Names the goal a trigger fires in; it has to be listed before this extension.
    """

    close_pair_clearance: float = 0.01
    """
    How far outside its buffer zone, in metres, a pair is still recorded.
    """

    triggers: list[TriggerRecord] = field(default_factory=list, init=False)
    """
    The triggers that fired so far.
    """

    smallest_distances: dict[tuple[str, str], SmallestDistance] = field(
        default_factory=dict, init=False
    )
    """
    How close each pair of bodies came so far, by the names of the bodies.
    """

    time: float = field(default=0.0, init=False)
    """
    Simulated seconds since the trial started.
    """

    _stage_start_time: float = field(default=0.0, init=False)
    """
    Simulated seconds since the trial started at which the running stage started.
    """

    _monitors: dict[StatechartNode, MonitorSetting] = field(
        default_factory=dict, init=False
    )
    """
    The monitors watching a goal of the running stage.
    """

    _firing: set[StatechartNode] = field(default_factory=set, init=False)
    """
    The monitors that observed True after the previous tick.
    """

    def after_compile(self, *, executor: StatechartExecutor) -> None:
        """
        Find the monitors watching the goals of the stage.
        """
        self._firing = set()
        self._find_monitors(executor=executor)

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Differs from :meth:`after_compile` in remembering which monitors fired already.
        """
        self._find_monitors(executor=executor)

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Record every monitor that observes True and did not after the previous tick, and
        how close the bodies are.
        """
        self.time = self._stage_start_time + executor.time
        self._record_distances()
        firing = {
            monitor
            for monitor in self._monitors
            if monitor.observation_state == ObservationStateValue.TRUE
        }
        self.triggers.extend(
            self._record_of(monitor=monitor, setting=setting)
            for monitor, setting in self._monitors.items()
            if monitor in firing - self._firing
        )
        self._firing = firing

    def after_run(self, *, executor: StatechartExecutor) -> None:
        """
        Let the time of the next stage go on from here.
        """
        self._stage_start_time = self.time

    def _record_distances(self) -> None:
        """
        Remember the pairs that are closer than ever before.
        """
        for pair in self.close_pairs():
            bodies = (pair.first_body, pair.second_body)
            smallest = self.smallest_distances.get(bodies)
            if smallest is None or pair.distance < smallest.pair.distance:
                self.smallest_distances[bodies] = SmallestDistance(
                    pair=pair, goal=str(self.goal_tracker.active_goal), time=self.time
                )

    def close_pairs(self) -> list[ClosePair]:
        """
        :return: The pairs collision avoidance checks that are inside their buffer zone
            or less than :attr:`close_pair_clearance` outside it, the one deepest inside
            first.
        """
        manager = self.robot._world.collision_manager
        contacts = manager.collision_detector.check_collisions(
            collision_matrix=manager.collision_matrix
        ).contacts
        pairs = [
            ClosePair(
                first_body=min(contact.body_a.name.name, contact.body_b.name.name),
                second_body=max(contact.body_a.name.name, contact.body_b.name.name),
                distance=float(contact.distance),
                buffer_zone_distance=manager.get_buffer_zone_distance(
                    body_a=contact.body_a, body_b=contact.body_b
                ),
            )
            for contact in contacts
        ]
        return sorted(
            (
                pair
                for pair in pairs
                if pair.distance - pair.buffer_zone_distance < self.close_pair_clearance
            ),
            key=lambda pair: (
                pair.distance - pair.buffer_zone_distance,
                pair.first_body,
                pair.second_body,
            ),
        )

    def _find_monitors(self, *, executor: StatechartExecutor) -> None:
        """
        Collect the monitors that stop or observe a goal of the executor's statechart.
        """
        watching = []
        for node in executor.statechart.nodes:
            # A step of a recovery is stopped as well, but moves the arm to no pose.
            if isinstance(node, StoppedWhenTrue) and any(
                isinstance(part, CartesianPose) for part in node.descendants
            ):
                watching.append(node.monitor)
            if isinstance(node, ObservedGoal):
                watching.extend(node.monitors)
        settings = {
            node: MonitorSetting.from_monitor(monitor=node) for node in watching
        }
        self._monitors = {
            node: setting for node, setting in settings.items() if setting is not None
        }

    def _record_of(
        self, *, monitor: StatechartNode, setting: MonitorSetting
    ) -> TriggerRecord:
        """
        :return: The record of the monitor firing in the current state.
        """
        world = self.robot._world
        goal = next(
            node
            for node in monitor.parent_node.descendants
            if isinstance(node, CartesianPose)
        )
        return TriggerRecord(
            goal=str(self.goal_tracker.active_goal),
            attempt=self.goal_tracker.attempt,
            monitor=setting,
            stops_goal=isinstance(monitor.parent_node, StoppedWhenTrue),
            time=self.time,
            arm=MovingArm.arm_with_tool_frame(
                self.robot, goal.kinematic_chain.tip
            ).name.name,
            joint_positions=[
                float(world.get_connection_by_name(name=name).position)
                for name in IllegalJointStateDatabase.for_daisy_arms().joint_names
            ],
            close_pairs=self.close_pairs(),
            closed_grippers=[
                arm.name.name
                for arm in self.robot.all_arms
                if StraightJointPath.is_closed(end_effector=arm.end_effector)
            ],
            cable_parent=self.cable.root.parent_kinematic_structure_entity.name.name,
            limiting_joints=(
                sorted(
                    {
                        limit.degree_of_freedom.name.name
                        for limit in monitor.find_blocked_position_limits()
                    }
                )
                if isinstance(monitor, Stalled)
                else []
            ),
            lagging_joints=(
                [connection.name.name for connection in monitor.lagging_connections]
                if isinstance(monitor, JointsNotFollowing)
                else []
            ),
            covered_distances=(
                monitor.oscillating_joints.covered_distances.tolist()
                if isinstance(monitor, Oscillating)
                else []
            ),
            net_movements=(
                monitor.oscillating_joints.net_movements.tolist()
                if isinstance(monitor, Oscillating)
                else []
            ),
        )
