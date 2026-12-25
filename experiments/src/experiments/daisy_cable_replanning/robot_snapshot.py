"""
Images of DAiSy in a given joint state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from experiments.daisy_cable_replanning.cable_demo import DemoScript
from experiments.daisy_cable_replanning.collisions import ArmCollisionPairs
from experiments.trial_review.world_view import WorldRendering
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.collision_checking.collision_matrix import CollisionMatrix
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from typing_extensions import Self

# %% robot snapshot


@dataclass
class RobotSnapshot(WorldRendering):
    """
    DAiSy next to the nominal cable workcell of the demo, put into joint states and
    rendered.

    .. note:: Rendering next to a Qt window needs MuJoCo's EGL backend, which MuJoCo
        chooses once, when it is imported: start the process with ``MUJOCO_GL=egl``.
    """

    robot: DAiSy
    """
    The robot shown.
    """

    connections: list[ActiveConnection1DOF]
    """
    The joints a shown joint state gives positions of, in order.
    """

    arm_pairs: ArmCollisionPairs
    """
    The bodies of the arms and the pairs of them that may not touch.
    """

    _self_collision_matrix: CollisionMatrix = field(init=False, repr=False)
    """
    The pairs of robot bodies involving an arm, checked for contact.
    """

    def __post_init__(self):
        self._self_collision_matrix = self.arm_pairs.self_collision_matrix(distance=0.0)

    @classmethod
    def create_with_cable_workcell(cls, *, joint_names: list[str]) -> Self:
        """
        :param joint_names: The joints a shown joint state gives positions of.
        :return: A snapshot of DAiSy with parked arms next to the nominal workcell.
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
        # Before the workcell is added, so the post and hanger are not robot bodies.
        arm_pairs = ArmCollisionPairs(world=world, robot=robot)
        demo = DemoScript.daisy_cable_demo().load()
        demo.CableWorkcell.find_or_add_to(world, robot, demo.CableWorkcellLayout())
        return cls(
            world=world,
            robot=robot,
            connections=[
                world.get_connection_by_name(name=name) for name in joint_names
            ],
            arm_pairs=arm_pairs,
            _simulation=cls._paused_simulation(world),
        )

    def show(self, positions: list[float]) -> None:
        """
        Put the joints into the positions.

        :param positions: Positions of :attr:`connections`.
        """
        with self.world.batch_state_changes():
            for connection, position in zip(self.connections, positions):
                connection.position = position

    def contacts(self) -> list[ClosestPoints]:
        """
        :return: The pairs of robot bodies involving an arm that touch in the current
            joint state, the deepest first.
        """
        detector = self.world.collision_manager.collision_detector
        return sorted(
            (
                contact
                for contact in detector.check_collisions(
                    collision_matrix=self._self_collision_matrix
                ).contacts
                if contact.distance <= 0.0
            ),
            key=lambda contact: contact.distance,
        )
