"""
Recovering stuck motions of the cable demo by flipping the elbow of the stuck arm.
"""

from __future__ import annotations

from math import pi
from pathlib import Path

import numpy as np
import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting
from cramph.composites import Parallel, Sequence
from cramph.context import StatechartContext
from cramph.failure_handling import HandledOnFailure
from cramph.statechart import Statechart
from experiments.daisy_cable_replanning.collisions import ActiveMotionTracker
from experiments.daisy_cable_replanning.command_line import _elbow_flip, _parser
from experiments.daisy_cable_replanning.elbow_flip import (
    ElbowFlip,
    ElbowFlipPath,
    ElbowFlipSettings,
    FlippedJoint,
)
from experiments.daisy_cable_replanning.exceptions import (
    BothHandsHoldTheCable,
    NoElbowFlipWithinJointLimits,
)
from experiments.daisy_cable_replanning.replanning import (
    MovingArm,
    ProbedJointState,
    ReplannedGoal,
    ReplanningLog,
    ReplanningParameters,
)
from experiments.daisy_cable_replanning.replanning_strategies import (
    ComposedReplanning,
    ElbowFlipRecovery,
    RetraceRecentControlCycles,
    RetractTarget,
    Stalling,
)
from experiments.daisy_cable_replanning.trials import CableDemoTrial, TrialFiles
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.joint_tasks import RetraceRecentJointStates
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% helpers


def _robot(world: World) -> DAiSy:
    """
    :return: The DAiSy of the world.
    """
    return world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]


def _tool_pose(world: World, arm: Arm, positions: np.ndarray) -> np.ndarray:
    """
    :return: The pose of the arm's tool frame with its joints at the positions.
    """
    ProbedJointState(world=world, connections=arm.active_connections).write(positions)
    return world.compute_forward_kinematics_np(
        root=world.root, tip=arm.end_effector.tool_frame
    ).copy()


def _flip_path(world: World, tmp_path: Path, margin: float) -> ElbowFlipPath:
    """
    :return: The elbow flip of the right arm, in a statechart of its own.
    """
    robot = _robot(world)
    path = ElbowFlipPath(
        name="elbow flip",
        connections=robot.right_arm.active_connections,
        moving_arm=MovingArm(arm=robot.right_arm, robot=robot, world=world),
        joint_limit_margin=margin,
        parameters=ReplanningParameters(),
        replanning_log=ReplanningLog(
            path=tmp_path / "log.jsonl", trial=0, motion_tracker=ActiveMotionTracker()
        ),
    )
    Statechart(context=StatechartContext(world=world)).add_node(node=path)
    return path


# A bent right arm reaching forward over the table, clear of everything.
_REACHING_RIGHT_ARM = np.array([0.3, -1.0, 1.2, -0.5, 1.0, 0.2])

# %% flipped configurations


@pytest.mark.parametrize("margin", [pi / 4, pi / 2])
@pytest.mark.parametrize("arm_index", [0, 1])
def test_flipped_configurations_keep_the_tool_pose_and_the_joint_limit_margin(
    parked_daisy_world: World, margin: float, arm_index: int
):
    arm = _robot(parked_daisy_world).all_arms[arm_index]
    pose = _tool_pose(parked_daisy_world, arm, _REACHING_RIGHT_ARM)

    flipped = ElbowFlip(arm=arm, joint_limit_margin=margin).flipped_configurations(
        positions=_REACHING_RIGHT_ARM
    )

    assert flipped
    for configuration in flipped:
        assert _tool_pose(parked_daisy_world, arm, configuration) == pytest.approx(
            pose, abs=1e-9
        )
        assert (
            configuration[FlippedJoint.ELBOW]
            == -_REACHING_RIGHT_ARM[FlippedJoint.ELBOW]
        )
        for joint in FlippedJoint:
            limits = arm.active_connections[joint].dof.limits
            assert (
                limits.lower.position + margin
                <= configuration[joint]
                <= limits.upper.position - margin
            )


def test_flipped_configurations_are_sorted_nearest_first(parked_daisy_world: World):
    arm = _robot(parked_daisy_world).right_arm

    flipped = ElbowFlip(arm=arm, joint_limit_margin=pi / 4).flipped_configurations(
        positions=_REACHING_RIGHT_ARM
    )

    distances = [np.max(np.abs(c - _REACHING_RIGHT_ARM)) for c in flipped]
    assert distances == sorted(distances)


def test_elbow_bent_further_than_the_margin_allows_has_no_flip(
    parked_daisy_world: World,
):
    arm = _robot(parked_daisy_world).right_arm
    positions = _REACHING_RIGHT_ARM.copy()
    positions[FlippedJoint.ELBOW] = pi / 2 + 0.1

    assert (
        ElbowFlip(arm=arm, joint_limit_margin=pi / 2).flipped_configurations(
            positions=positions
        )
        == []
    )
    assert ElbowFlip(arm=arm, joint_limit_margin=pi / 4).flipped_configurations(
        positions=positions
    )


# %% the motion


def test_flip_path_runs_from_the_arm_to_the_nearest_flip_and_is_logged(
    parked_daisy_world: World, tmp_path: Path
):
    path = _flip_path(parked_daisy_world, tmp_path, margin=pi / 4)
    ProbedJointState(world=parked_daisy_world, connections=path.connections).write(
        _REACHING_RIGHT_ARM
    )
    nearest = ElbowFlip(
        arm=path.moving_arm.arm, joint_limit_margin=pi / 4
    ).flipped_configurations(positions=_REACHING_RIGHT_ARM)[0]

    waypoints = path.plan_waypoints()

    assert waypoints[0] == pytest.approx(_REACHING_RIGHT_ARM)
    assert waypoints[-1] == pytest.approx(nearest)
    assert path.replanning_log.path.read_text().count("\n") == 1


def test_flip_path_reports_an_elbow_too_bent_for_the_margin(
    parked_daisy_world: World, tmp_path: Path
):
    path = _flip_path(parked_daisy_world, tmp_path, margin=pi / 2)
    positions = _REACHING_RIGHT_ARM.copy()
    positions[FlippedJoint.ELBOW] = pi / 2 + 0.1
    ProbedJointState(world=parked_daisy_world, connections=path.connections).write(
        positions
    )

    with pytest.raises(NoElbowFlipWithinJointLimits):
        path.plan_waypoints()


def test_flip_path_refuses_to_flip_while_both_grippers_are_closed(
    parked_daisy_world: World, tmp_path: Path
):
    path = _flip_path(parked_daisy_world, tmp_path, margin=pi / 4)
    ProbedJointState(world=parked_daisy_world, connections=path.connections).write(
        _REACHING_RIGHT_ARM
    )
    for arm in _robot(parked_daisy_world).all_arms:
        arm.end_effector.get_joint_state_by_type(
            state_type=GripperState.CLOSE
        ).apply_to(world=parked_daisy_world)

    with pytest.raises(BothHandsHoldTheCable):
        path.plan_waypoints()


def test_flip_path_flips_while_one_gripper_is_closed(
    parked_daisy_world: World, tmp_path: Path
):
    path = _flip_path(parked_daisy_world, tmp_path, margin=pi / 4)
    ProbedJointState(world=parked_daisy_world, connections=path.connections).write(
        _REACHING_RIGHT_ARM
    )
    robot = _robot(parked_daisy_world)
    robot.right_arm.end_effector.get_joint_state_by_type(
        state_type=GripperState.CLOSE
    ).apply_to(world=parked_daisy_world)
    robot.left_arm.end_effector.get_joint_state_by_type(
        state_type=GripperState.OPEN
    ).apply_to(world=parked_daisy_world)

    assert path.plan_waypoints()[0] == pytest.approx(_REACHING_RIGHT_ARM)


# %% plan transformation


@pytest.mark.parametrize("retraces", [True, False])
def test_flip_recovers_the_stuck_goal_after_retracing_if_asked(
    parked_daisy_world: World, tmp_path: Path, retraces: bool
):
    """
    The flip runs after a retrace of the recent control cycles only if asked.
    """
    robot = _robot(parked_daisy_world)
    plan = Sequence(
        nodes=[
            CartesianPose(
                kinematic_chain=KinematicChain(
                    root=parked_daisy_world.root,
                    tip=robot.right_arm.end_effector.tool_frame,
                ),
                goal_pose=Pose3Dimensional(reference_frame=parked_daisy_world.root),
            )
        ]
    )
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=parked_daisy_world,
            extensions=[
                RobotAccess(robot=robot),
                PlanRewriting(
                    transformations=[
                        ComposedReplanning(
                            parameters=ReplanningParameters(),
                            replanning_log=ReplanningLog(
                                path=tmp_path / "log.jsonl",
                                trial=0,
                                motion_tracker=ActiveMotionTracker(),
                            ),
                            triggers=[Stalling()],
                            retreat=(
                                RetraceRecentControlCycles(avoids_collisions=True)
                                if retraces
                                else None
                            ),
                            recovery=ElbowFlipRecovery(
                                avoids_collisions=False,
                                joint_limit_margin=ElbowFlipSettings.joint_limit_margin,
                            ),
                        )
                    ]
                ),
            ],
        )
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=plan)

    executor.prepare(statechart=statechart)

    (handled,) = plan.nodes
    steps = handled.failure_handling_strategy.transformation.steps
    assert type(handled) is HandledOnFailure
    assert [type(step) for step in steps] == (
        [RetraceRecentJointStates, Parallel] if retraces else [Parallel]
    )
    assert [type(node) for node in steps[-1].nodes if type(node) is ElbowFlipPath] == [
        ElbowFlipPath
    ]


# %% command line


@pytest.mark.parametrize(
    "settings",
    [
        ElbowFlipSettings(),
        ElbowFlipSettings(retraces=False, joint_limit_margin=pi / 2),
        ElbowFlipSettings(avoids_collisions=True),
    ],
)
def test_trial_command_line_carries_the_elbow_flip_settings(
    tmp_path: Path, settings: ElbowFlipSettings
):
    """
    The trial's command line carries every elbow flip setting.
    """
    trial = CableDemoTrial(
        number=0,
        seed=0,
        files=TrialFiles(directory=tmp_path, number=0),
        replans_on_stagnation=True,
        elbow_flip=settings,
    )
    arguments = trial.command_line[trial.command_line.index("trial") :]

    assert _elbow_flip(_parser().parse_args(arguments)) == settings


# %% flip after retracing the whole motion


@pytest.mark.parametrize("avoids_collisions", [True, False])
def test_flip_follows_the_retract_target_and_checks_only_without_avoidance(
    parked_daisy_world: World, tmp_path: Path, avoids_collisions: bool
):
    """
    With a retract target, the flip retreats there, and checks its path for collisions
    only when it does not flip with collision avoidance on.
    """
    trial = CableDemoTrial(
        number=0,
        seed=0,
        files=TrialFiles(directory=tmp_path, number=0),
        replans_on_stagnation=True,
        retract_target=RetractTarget.WHOLE_MOTION,
        elbow_flip=ElbowFlipSettings(avoids_collisions=avoids_collisions),
    )
    robot = _robot(parked_daisy_world)
    recovery = trial._recovery()

    step = recovery.recovery_step(
        replanned=ReplannedGoal(
            goal=CartesianPose(
                kinematic_chain=KinematicChain(
                    root=parked_daisy_world.root,
                    tip=robot.right_arm.end_effector.tool_frame,
                ),
                goal_pose=Pose3Dimensional(reference_frame=parked_daisy_world.root),
            ),
            arm=robot.right_arm,
            robot=robot,
            world=parked_daisy_world,
        ),
        parameters=trial.replanning_parameters,
        replanning_log=ReplanningLog(
            path=tmp_path / "log.jsonl", trial=0, motion_tracker=ActiveMotionTracker()
        ),
    )

    assert trial._retreat() == RetractTarget.WHOLE_MOTION.retreat(
        parameters=trial.replanning_parameters
    )
    assert recovery.avoids_collisions == avoids_collisions
    assert step.checks_collisions == (not avoids_collisions)
