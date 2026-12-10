"""Tests for canonical motion conversion and NumPy motion math."""

import numpy as np
import pytest

from legged_lab.motion_lib.preprocessing.conversion import (
    angular_velocity_from_quat_difference,
    canonicalize_quaternion,
    convert_angle_unit,
    convert_length_unit,
    convert_motion_episode,
    convert_quat,
    forward_difference,
    make_quaternion_continuous,
    normalize,
    quat_box_minus,
    quat_slerp,
    reorder_joints,
)
from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC


def test_g1_root_com_offset_matches_shipped_usd() -> None:
    from pxr import Usd

    from legged_lab.robots import UNITREE_G1_29DOF_CFG

    stage = Usd.Stage.Open(UNITREE_G1_29DOF_CFG.spawn.usd_path)
    pelvis = stage.GetPrimAtPath(f"{stage.GetDefaultPrim().GetPath()}/pelvis")
    offset = pelvis.GetAttribute("physics:centerOfMass").Get()
    np.testing.assert_allclose(G1_ROBOT_SPEC.root_com_position_b, offset, atol=1.0e-8)


def test_pure_pitch_keeps_root_link_velocity_zero_with_stationary_link_origin() -> None:
    angle = np.array([0.0, 0.2, 0.4], dtype=np.float32)
    quaternion = np.zeros((3, 4), dtype=np.float32)
    quaternion[:, 1] = np.sin(angle / 2)
    quaternion[:, 3] = np.cos(angle / 2)
    kwargs = dict(
        motion_id="pitch",
        fps=10.0,
        robot=G1_ROBOT_SPEC,
        source_joint_names=G1_ROBOT_SPEC.joint_names,
        root_link_position_w=np.zeros((3, 3), dtype=np.float32),
        root_link_quaternion=quaternion,
        joint_position=np.zeros((3, len(G1_ROBOT_SPEC.joint_names)), dtype=np.float32),
    )
    motion = convert_motion_episode(**kwargs)
    np.testing.assert_allclose(motion.root_link_linear_velocity_w, 0.0, atol=1e-6)
    np.testing.assert_allclose(motion.root_link_angular_velocity_w, [[0, 2, 0]] * 3, atol=3e-6)
    # A source that already records link-origin velocity must pass through unchanged.
    supplied = np.full((3, 3), 0.3, dtype=np.float32)
    direct = convert_motion_episode(**kwargs, root_link_linear_velocity_w=supplied)
    np.testing.assert_array_equal(direct.root_link_linear_velocity_w, supplied)


def test_reorder_joints_uses_target_order_and_discards_extra_joints() -> None:
    values = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)

    result = reorder_joints(values, ("ankle", "hip", "knee"), ("hip", "knee"))

    np.testing.assert_array_equal(result, np.array([[2.0, 3.0]], dtype=np.float32))
    assert result.dtype == np.float32
    assert result.flags.c_contiguous


def test_reorder_joints_rejects_missing_target_joint() -> None:
    with pytest.raises(ValueError, match="missing target joints"):
        reorder_joints(np.zeros((2, 1)), ("hip",), ("hip", "knee"))


def test_convert_units() -> None:
    length = convert_length_unit(np.array([1.0, 1000.0]), "mm")
    angle = convert_angle_unit(np.array([0.0, 180.0]), "deg")

    np.testing.assert_allclose(length, np.array([0.001, 1.0], dtype=np.float32))
    np.testing.assert_allclose(angle, np.array([0.0, np.pi], dtype=np.float32), rtol=1.0e-6)
    assert length.dtype == np.float32
    assert angle.dtype == np.float32


def test_quaternion_operations_are_independent() -> None:
    quaternion_wxyz = np.array([[2.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]])

    reordered = convert_quat(quaternion_wxyz, to="xyzw")
    normalized = normalize(reordered)
    continuous = make_quaternion_continuous(normalized)

    np.testing.assert_array_equal(reordered, np.array([[0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, -2.0]]))
    np.testing.assert_array_equal(normalized, np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]]))
    np.testing.assert_array_equal(continuous, np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]))


def test_canonicalize_quaternion_converts_wxyz_and_sign_continuity() -> None:
    quaternion_wxyz = np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    result = canonicalize_quaternion(quaternion_wxyz, "wxyz")

    np.testing.assert_array_equal(result, np.array([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=np.float32))


def test_finite_difference_repeats_final_derivative() -> None:
    values = np.array([[0.0], [0.5], [1.5]])

    derivative = forward_difference(values, dt=0.5)

    np.testing.assert_array_equal(derivative, np.array([[1.0], [2.0], [2.0]], dtype=np.float32))


def test_quaternion_angular_velocity_uses_world_frame() -> None:
    square_root_half = np.sqrt(0.5)
    quaternion = np.array(
        [
            [0.0, 0.0, square_root_half, square_root_half],
            [0.5, 0.5, 0.5, 0.5],
        ]
    )

    world_velocity = angular_velocity_from_quat_difference(quaternion, dt=1.0)

    expected_world = np.array([[0.0, np.pi / 2.0, 0.0]] * 2, dtype=np.float32)
    np.testing.assert_allclose(world_velocity, expected_world, atol=1.0e-6)


def test_quat_box_minus_matches_world_frame_orientation_difference() -> None:
    angle = np.float32(np.pi / 3.0)
    q_previous = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    q_current = np.array([[0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)]], dtype=np.float32)

    result = quat_box_minus(q_current, q_previous)

    np.testing.assert_allclose(result, np.array([[0.0, 0.0, angle]], dtype=np.float32), atol=1.0e-6)


def test_quat_slerp_matches_spherical_interpolation_for_small_resolvable_angles() -> None:
    angle = 0.05
    fractions = np.array([0.25], dtype=np.float32)
    q_start = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    q_end = np.array([[0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)]], dtype=np.float32)

    result = quat_slerp(q_start, q_end, fractions)

    expected_angle = angle * float(fractions[0])
    expected = np.array([[0.0, 0.0, np.sin(expected_angle / 2.0), np.cos(expected_angle / 2.0)]], dtype=np.float32)
    np.testing.assert_allclose(result, expected, atol=5.0e-8)


def test_convert_motion_episode_reorders_joints_and_derives_velocities() -> None:
    joint_names = G1_ROBOT_SPEC.joint_names
    source_joint_names = tuple(reversed(joint_names))
    num_joints = len(joint_names)
    root_position = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    root_quaternion = np.array([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=np.float32)
    joint_position = np.stack([np.arange(num_joints, dtype=np.float32), np.arange(num_joints, dtype=np.float32) + 1.0])

    motion = convert_motion_episode(
        motion_id="turn",
        fps=2.0,
        robot=G1_ROBOT_SPEC,
        source_joint_names=source_joint_names,
        root_link_position_w=root_position,
        root_link_quaternion=root_quaternion,
        joint_position=joint_position,
    )

    np.testing.assert_allclose(
        motion.root_link_position_w[:, :2],
        np.array([[1.0, 0.0], [2.0, 0.0]]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        motion.root_link_linear_velocity_w[:, :2],
        np.array([[2.0, 0.0], [2.0, 0.0]]),
        atol=1e-6,
    )
    np.testing.assert_allclose(motion.root_link_quaternion_w, root_quaternion, atol=1e-6)
    np.testing.assert_array_equal(
        motion.joint_position[0],
        np.arange(num_joints - 1, -1, -1, dtype=np.float32),
    )
    np.testing.assert_allclose(motion.joint_velocity, np.full_like(motion.joint_velocity, 2.0))


def test_preprocessing_robot_axes_match_configured_articulation():
    from legged_lab.robots import UNITREE_G1_29DOF_CFG

    assert G1_ROBOT_SPEC.joint_names == tuple(UNITREE_G1_29DOF_CFG.joint_ordering)
    assert G1_ROBOT_SPEC.body_names == tuple(UNITREE_G1_29DOF_CFG.body_ordering)
