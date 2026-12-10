"""Classic stumble force threshold, foot selection, and environment-level aggregation."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import SceneEntityCfg

from legged_lab.tasks.amp import mdp

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_stumble_detects_either_foot_once_and_ignores_other_bodies():
    forces = torch.zeros(8, 3, 3)
    # Unselected torso contacts must not count as foot collisions.
    forces[:, 0, 0] = 1000.0
    forces[1, 1] = torch.tensor([0.0, 0.0, 100.0])
    forces[2, 1] = torch.tensor([30.0, 40.0, 10.0])  # Exactly 5:1 is not a stumble.
    forces[3, 1] = torch.tensor([30.0, 40.0, 9.0])
    forces[4, 2] = torch.tensor([0.0, -51.0, -10.0])  # Both force signs are handled.
    forces[5, 1:] = torch.tensor([-51.0, 0.0, 10.0])  # Two feet still yield one.
    forces[6, 2] = torch.tensor([1.0, 0.0, 0.0])
    forces[7, 1] = torch.tensor([30.0, 40.0, -10.0])
    sensor = SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=SimpleNamespace(torch=forces)))
    env = SimpleNamespace(scene={"contact_forces": sensor})

    result = mdp.feet_stumble(env, SceneEntityCfg("contact_forces", body_ids=[1, 2]))

    torch.testing.assert_close(result, torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]))
