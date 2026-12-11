"""Selected body outputs and real Newton FK velocity semantics."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC, MotionEpisode
from legged_lab.motion_lib.preprocessing.transforms import augment_body as augment


@pytest.mark.unit
@pytest.mark.parametrize("fields", [(), ("pos", "pos"), ("unknown",)])
def test_reject_invalid_field_selection(tmp_path, fields):
    with pytest.raises(ValueError, match="fields must"):
        augment.augment_body_dataset(
            tmp_path, tmp_path.with_name(tmp_path.name + "_output"), body_names=("pelvis",), fields=fields, num_envs=2
        )


@pytest.mark.unit
def test_body_order_and_selected_schema():
    names = ("right_wrist_yaw_link", "pelvis", "left_wrist_yaw_link")
    features = augment._body_features(names, ("vel", "quat"))
    assert set(features) == {"motion.body_link_linear_velocity_w", "motion.body_link_quaternion_w"}
    assert features["motion.body_link_linear_velocity_w"]["shape"] == (3, 3)
    assert features["motion.body_link_quaternion_w"]["names"] == {
        "body": list(names),
        "component": ["x", "y", "z", "w"],
    }


def _motion(num_frames=5):
    root = np.zeros((num_frames, 3), dtype=np.float32)
    root[:, 0] = np.arange(num_frames) * 0.1
    root[:, 2] = 1.0
    quaternion = np.zeros((num_frames, 4), dtype=np.float32)
    angle = np.arange(num_frames, dtype=np.float32) * 0.2
    quaternion[:, 2] = np.sin(angle / 2)
    quaternion[:, 3] = np.cos(angle / 2)
    linear = np.zeros_like(root)
    linear[1:, 0] = 0.3
    angular = np.zeros_like(root)
    angular[2:, 2] = 0.7
    angular[2:, 1] = 0.4
    joints = np.zeros((num_frames, len(G1_ROBOT_SPEC.joint_names)), dtype=np.float32)
    return MotionEpisode(
        id="kinematics",
        fps=50.0,
        joint_names=G1_ROBOT_SPEC.joint_names,
        root_link_position_w=root,
        root_link_quaternion_w=quaternion,
        root_link_linear_velocity_w=linear,
        root_link_angular_velocity_w=angular,
        joint_position=joints,
        joint_velocity=joints.copy(),
    )


@pytest.mark.integration
@pytest.mark.kitless
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_newton_body_velocity_and_batch_refresh(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("Newton FK integration requires CUDA")

    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab_newton.physics import FeatherstoneSolverCfg, MJWarpSolverCfg, NewtonCfg

    from legged_lab.robots import UNITREE_G1_29DOF_CFG

    solver = FeatherstoneSolverCfg() if device == "cpu" else MJWarpSolverCfg()
    cfg = sim_utils.SimulationCfg(device=device, physics=NewtonCfg(solver_cfg=solver, use_cuda_graph=False))
    with sim_utils.build_simulation_context(sim_cfg=cfg) as sim:
        scene_cfg = InteractiveSceneCfg(num_envs=2, env_spacing=3.0)
        scene_cfg.robot = UNITREE_G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        robot = scene["robot"]
        names = ("left_wrist_yaw_link", "pelvis", "right_ankle_roll_link")
        bodies = augment._body_indices(robot, names)
        joints = augment._joint_indices(robot)
        motion = _motion()
        fields = ("pos", "quat", "vel", "ang_vel")

        def compute(value, batch_size=2, selected=fields):
            return augment._compute_body_states(value, sim, scene, robot, joints, bodies, batch_size, selected)

        batched = compute(motion)
        single = compute(motion, batch_size=1)
        for key in batched:
            np.testing.assert_allclose(batched[key], single[key], atol=2e-6)
        # Velocity-only queries must refresh FK without a preceding pose read.
        velocities = compute(motion, selected=("ang_vel", "vel"))
        for key, value in velocities.items():
            np.testing.assert_allclose(value, batched[key], atol=2e-6)
        poses = compute(motion, selected=("pos", "quat"))
        for key, value in poses.items():
            np.testing.assert_allclose(value, batched[key], atol=2e-6)

        pos = batched["motion.body_link_position_w"]
        quat = batched["motion.body_link_quaternion_w"]
        vel = batched["motion.body_link_linear_velocity_w"]
        omega = batched["motion.body_link_angular_velocity_w"]
        np.testing.assert_allclose(pos[:, 1], motion.root_link_position_w, atol=2e-6)
        np.testing.assert_allclose(quat[:, 1], motion.root_link_quaternion_w, atol=2e-6)
        np.testing.assert_allclose(vel[0], 0, atol=2e-6)
        np.testing.assert_allclose(vel[1], np.broadcast_to([0.3, 0, 0], (3, 3)), atol=2e-6)
        np.testing.assert_allclose(
            omega, np.broadcast_to(motion.root_link_angular_velocity_w[:, None], omega.shape), atol=2e-6
        )

        # Rigid rotation about the root link origin, expressed in world axes.
        from isaaclab.utils.math import quat_apply

        com_b = robot.data.body_com_pos_b.torch[0, bodies].cpu()
        com_offset = quat_apply(torch.from_numpy(quat), com_b.expand(len(quat), -1, -1)).numpy()
        expected = motion.root_link_linear_velocity_w[:, None] + np.cross(
            motion.root_link_angular_velocity_w[:, None], pos - motion.root_link_position_w[:, None]
        )
        np.testing.assert_allclose(vel, expected, atol=3e-6)
        np.testing.assert_allclose(vel[:, 1], motion.root_link_linear_velocity_w, atol=3e-6)
        com_velocity = expected + np.cross(motion.root_link_angular_velocity_w[:, None], com_offset)
        assert np.max(np.abs(vel - com_velocity)) > 1e-4

        # Joint velocity is checked against a centered FK position derivative.
        joint = G1_ROBOT_SPEC.joint_names.index("left_elbow_joint")
        base = _motion(2)
        base.root_link_position_w[:] = [0, 0, 1]
        base.root_link_quaternion_w[:] = [0, 0, 0, 1]
        base.root_link_linear_velocity_w[:] = 0
        base.root_link_angular_velocity_w[:] = 0
        base.joint_velocity[:, joint] = 0.6
        actual = compute(base)["motion.body_link_linear_velocity_w"][0]
        offsets = []
        epsilon = 1e-3
        for sign in (-1, 1):
            q = base.joint_position.copy()
            q[:, joint] = sign * epsilon
            compute(replace(base, joint_position=q))
            offsets.append(robot.data.body_link_pos_w.torch[0, bodies].cpu().numpy().copy())
        expected = (offsets[1] - offsets[0]) / (2 * epsilon) * 0.6
        np.testing.assert_allclose(actual, expected, atol=5e-5)


@pytest.mark.integration
@pytest.mark.kitless
def test_augmented_lerobot_roundtrip(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("Newton FK integration requires CUDA")
    pytest.importorskip("lerobot")
    from lerobot.datasets import LeRobotDataset

    from legged_lab.motion_lib.preprocessing.lerobot import LeRobotMotionWriter
    from legged_lab.motion_lib.runtime.config import LeRobotSourceCfg, MotionReadCfg
    from legged_lab.motion_lib.runtime.library import MotionLibrary

    source, output = tmp_path / "source", tmp_path / "output"
    motion = replace(
        _motion(),
        action=np.arange(5 * 29, dtype=np.float32).reshape(5, 29) * 0.01,
        command_velocity=np.tile(np.array([0.5, 0.0, 0.2], dtype=np.float32), (5, 1)),
        metadata={"state_timing": "before_action", "action": {"scale": 0.25}},
    )
    with LeRobotMotionWriter(
        repo_id="legged-lab/test", root=source, robot=G1_ROBOT_SPEC, fps=50, example=motion
    ) as writer:
        writer.add_episode(motion)
        writer.add_episode(replace(motion, id="second"))
    names = ("right_wrist_yaw_link", "pelvis")
    fields = ("pos", "quat", "vel", "ang_vel")
    monkeypatch.setattr(augment, "DATASETS_DIR", tmp_path)
    written = augment.augment_body_dataset(
        "source", "output", body_names=names, fields=fields, num_envs=2, device="cuda:0"
    )
    assert written == output.resolve()
    result = LeRobotDataset("legged-lab/test", root=output, video_backend="pyav")
    original = LeRobotDataset("legged-lab/test", root=source, video_backend="pyav")
    assert result.num_episodes == 2
    assert result.num_frames == 2 * motion.num_frames
    for key, spec in original.features.items():
        assert result.features[key] == spec
        np.testing.assert_array_equal(result.hf_dataset[:][key], original.hf_dataset[:][key])
    for key, spec in augment._body_features(names, fields).items():
        assert result.features[key]["names"] == spec["names"]
    np.testing.assert_array_equal(result.hf_dataset[:5]["motion.joint_position"], motion.joint_position)
    np.testing.assert_allclose(result.hf_dataset[:5]["timestamp"], np.arange(5) / 50, atol=1e-7)
    library = MotionLibrary({"body": LeRobotSourceCfg("legged-lab/test", root=output)})
    try:
        read = MotionReadCfg({key: (0.0,) for key in augment._body_features(names, fields)})
        batch = library.read_windows("body", [0, 1], [0.02, 0.04], read)
        assert batch["motion.body_link_position_w"].shape == (2, 1, 2, 3)
        np.testing.assert_allclose(
            batch["motion.body_link_position_w"][:, 0, 1].numpy(), motion.root_link_position_w[[1, 2]], atol=2e-6
        )
    finally:
        library.close()
