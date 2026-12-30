"""
Setting the buffer zones of the forearms.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from experiments.daisy_cable_recovery.trials import (
    RecoveryTrial,
    RecoveryTrialFiles,
    TrialSettings,
    WristLinkNearHanger,
)
from experiments.daisy_cable_replanning.cable_demo import DemoScript
from semantic_digital_twin.robots.daisy import DAiSy, DAiSyLink

from .conftest import DaisyWorkcell

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)


@pytest.mark.parametrize("gripper_buffer", [None, 0.008])
@pytest.mark.parametrize("hanger_buffer", [None, 0.005])
def test_each_buffer_of_the_forearms_is_set_on_its_own(
    daisy_workcell: DaisyWorkcell,
    tmp_path: Path,
    gripper_buffer: float | None,
    hanger_buffer: float | None,
):
    """
    Both arms get the buffer to their own gripper and to the hanger; the buffer to the
    gripper of the other arm and of a gripper to the hanger stay.
    """
    world = daisy_workcell.world
    # The rules know their pairs only once they were applied.
    world.collision_manager.update_collision_matrix()
    distance = world.collision_manager.get_buffer_zone_distance
    body = world.get_body_by_name
    trial = RecoveryTrial(
        number=0,
        seed=0,
        files=RecoveryTrialFiles(directory=tmp_path, number=0),
        settings=TrialSettings(
            forearm_gripper_buffer=gripper_buffer, forearm_hanger_buffer=hanger_buffer
        ),
        options=[],
    )
    own_grippers = [
        (body(name=forearm), body(name=link))
        for forearm, links in (
            (DAiSyLink.LEFT_FOREARM, DAiSyLink.left_gripper_links()),
            (DAiSyLink.RIGHT_FOREARM, DAiSyLink.right_gripper_links()),
        )
        for link in links
    ]
    others = [
        (body(name=DAiSyLink.RIGHT_FOREARM), body(name=DAiSyLink.LEFT_GRIPPER_BASE)),
        (body(name=DAiSyLink.RIGHT_GRIPPER_BASE), daisy_workcell.hanger),
    ]
    others_before = [distance(body_a=a, body_b=b) for a, b in others]
    hanger_before = distance(
        body_a=body(name=DAiSyLink.RIGHT_FOREARM), body_b=daisy_workcell.hanger
    )

    trial._set_forearm_buffers(
        world=world,
        demo=DemoScript.daisy_cable_demo().load(),
        workcell=daisy_workcell,
    )
    world.collision_manager.update_collision_matrix()

    assert {distance(body_a=a, body_b=b) for a, b in own_grippers} == {
        gripper_buffer or DAiSy.forearm_to_own_gripper_buffer_zone_distance
    }
    assert distance(
        body_a=body(name=DAiSyLink.LEFT_FOREARM), body_b=daisy_workcell.hanger
    ) == (hanger_buffer or hanger_before)
    assert [distance(body_a=a, body_b=b) for a, b in others] == others_before


def test_the_wrist_gets_a_buffer_to_the_hanger_and_the_fingers_keep_theirs(
    daisy_workcell: DaisyWorkcell, tmp_path: Path
):
    """
    The first wrist link and the gripper base of both arms get it, the forearms and the
    finger tips do not.
    """
    world = daisy_workcell.world
    world.collision_manager.update_collision_matrix()

    def distances(links: list[str]) -> list[float]:
        return [
            world.collision_manager.get_buffer_zone_distance(
                body_a=world.get_body_by_name(name=link), body_b=daisy_workcell.hanger
            )
            for link in links
        ]

    others = [DAiSyLink.RIGHT_FOREARM, DAiSyLink.RIGHT_GRIPPER_LEFT_FINGER_TIP]
    others_before = distances(others)
    trial = RecoveryTrial(
        number=0,
        seed=0,
        files=RecoveryTrialFiles(directory=tmp_path, number=0),
        settings=TrialSettings(wrist_hanger_buffer=0.005),
        options=[],
    )

    trial._set_forearm_buffers(
        world=world,
        demo=DemoScript.daisy_cable_demo().load(),
        workcell=daisy_workcell,
    )
    world.collision_manager.update_collision_matrix()

    assert distances(list(WristLinkNearHanger)) == [0.005] * len(WristLinkNearHanger)
    assert distances(others) == others_before
