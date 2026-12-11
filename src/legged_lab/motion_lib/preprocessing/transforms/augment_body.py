# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Add selected G1 body states to a canonical LeRobot motion dataset using Newton FK.

Each cloned robot receives one independent input frame. ``sim.forward()`` updates
kinematics without advancing physics, so the output describes the supplied poses
rather than the result of actuator tracking or a dynamics rollout. Positions and
XYZW quaternions describe link frames; linear velocities describe link origins.
Both linear and angular velocities are expressed in world coordinates.

Use :func:`augment_body_dataset` for dataset processing. The command-line entry
point lives in ``scripts/motion_lib/augment_body.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from legged_lab.paths import DATASETS_DIR

from ..conversion import make_quaternion_continuous
from ..lerobot import (
    ACTION,
    COMMAND_VELOCITY,
    FEET_CENTER_POSITION_W,
    FEET_NORMAL_FORCE_W,
    JOINT_POSITION,
    JOINT_VELOCITY,
    MOTION_ID,
    ROOT_LINK_ANGULAR_VELOCITY_W,
    ROOT_LINK_LINEAR_VELOCITY_W,
    ROOT_LINK_POSITION_W,
    ROOT_LINK_QUATERNION_W,
    motion_features,
)
from ..motion import G1_ROBOT_SPEC, MotionEpisode

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset

    from isaaclab.assets import Articulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

logger = logging.getLogger(__name__)

_LOCAL_REPO_ID = "legged-lab/local-motion"
_TASK = "motion"
# Field selection -> (dataset feature, articulation data property, component names).
# Pose and linear velocity share the link origin in the serialized contract.
_BODY_FIELDS = {
    "pos": ("motion.body_link_position_w", "body_link_pos_w", ("x", "y", "z")),
    "quat": ("motion.body_link_quaternion_w", "body_link_quat_w", ("x", "y", "z", "w")),
    "vel": ("motion.body_link_linear_velocity_w", "body_link_lin_vel_w", ("x", "y", "z")),
    "ang_vel": ("motion.body_link_angular_velocity_w", "body_link_ang_vel_w", ("x", "y", "z")),
}


def augment_body_dataset(
    input_root: str | Path,
    output_root: str | Path,
    *,
    body_names: Sequence[str],
    fields: Sequence[str] = ("pos", "quat"),
    num_envs: int = 128,
    device: str = "cuda:0",
) -> Path:
    """Write selected G1 body states to a new dataset using Newton forward kinematics.

    This function validates the request before loading data or starting Newton,
    and owns the simulation context for the duration of processing.

    Args:
        input_root: Existing canonical LeRobot motion dataset, optionally with
            recorded actions and velocity commands. Relative paths
            are resolved below ``legged_lab.paths.DATASETS_DIR``.
        output_root: New dataset directory, with the same path resolution rules.
            It must not exist or be inside the input dataset.
        body_names: Exact G1 link names in the order to store in feature metadata.
        fields: Non-empty, unique selection of ``pos`` (link position [m]),
            ``quat`` (link XYZW orientation), ``vel`` (link-origin linear velocity [m/s]),
            and ``ang_vel`` (link angular velocity [rad/s]), all in world axes.
        num_envs: Number of frames evaluated in parallel.
        device: Newton simulation device.

    Returns:
        Absolute path to the completed dataset.

    Raises:
        ValueError: Paths or requested body fields are invalid, or the input data
            violates the canonical motion dataset contract.
    """
    input_path = _resolve_dataset_path(input_root)
    output_path = _resolve_dataset_path(output_root)
    selected_bodies = tuple(body_names)
    selected_fields = tuple(fields)
    _validate_arguments(input_path, output_path, selected_bodies, selected_fields, num_envs)
    _augment_dataset(input_path, output_path, selected_bodies, selected_fields, num_envs, device)
    return output_path


def _resolve_dataset_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = DATASETS_DIR / path
    return path.resolve()


def _validate_arguments(
    input_path: Path, output_path: Path, body_names: tuple[str, ...], fields: tuple[str, ...], num_envs: int
) -> None:
    if not input_path.is_dir():
        raise ValueError(f"input dataset directory does not exist: {input_path}")
    if output_path.exists():
        raise ValueError(f"output path already exists: {output_path}")
    if input_path in output_path.parents:
        raise ValueError("output path must not be inside the input dataset")
    if num_envs < 1:
        raise ValueError(f"num_envs must be positive, got {num_envs}")
    if not body_names:
        raise ValueError("at least one body must be specified")
    if len(set(body_names)) != len(body_names):
        raise ValueError(f"body names must be unique, got {body_names}")
    if not fields or len(set(fields)) != len(fields) or set(fields) - _BODY_FIELDS.keys():
        raise ValueError(f"fields must be a non-empty, unique selection of {tuple(_BODY_FIELDS)}, got {fields}")


def _body_features(body_names: tuple[str, ...], fields: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Describe only the requested outputs, in the requested body order."""
    return {
        _BODY_FIELDS[field][0]: {
            "dtype": "float32",
            "shape": (len(body_names), len(_BODY_FIELDS[field][2])),
            "names": {"body": list(body_names), "component": list(_BODY_FIELDS[field][2])},
            "info": {
                "frame": "world",
                "units": {"pos": "m", "quat": "dimensionless", "vel": "m/s", "ang_vel": "rad/s"}[field],
                **({"reference_point": "link_origin"} if field in ("pos", "vel") else {}),
                **({"orientation": "link", "quaternion_order": "xyzw"} if field == "quat" else {}),
                **({"rigid_body": "link"} if field == "ang_vel" else {}),
            },
        }
        for field in fields
    }


def _augment_dataset(
    input_path: Path,
    output_path: Path,
    body_names: tuple[str, ...],
    fields: tuple[str, ...],
    num_envs: int,
    device: str,
) -> None:
    from lerobot.datasets import LeRobotDataset
    from lerobot.utils.constants import DEFAULT_FEATURES

    import isaaclab.sim as sim_utils
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    source = LeRobotDataset(
        repo_id=_LOCAL_REPO_ID,
        root=input_path,
        download_videos=False,
        video_backend="pyav",
    )
    _validate_source_dataset(source, DEFAULT_FEATURES)

    sim_cfg = sim_utils.SimulationCfg(device=device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        _write_augmented_dataset(source, output_path, body_names, fields, num_envs, sim)


def _write_augmented_dataset(
    source: LeRobotDataset,
    output_path: Path,
    body_names: tuple[str, ...],
    fields: tuple[str, ...],
    num_envs: int,
    sim: SimulationContext,
) -> None:
    from lerobot.datasets import LeRobotDataset
    from lerobot.utils.constants import DEFAULT_FEATURES

    from isaaclab.assets import ArticulationCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass

    from legged_lab.robots import UNITREE_G1_29DOF_CFG

    @configclass
    class BodySceneCfg(InteractiveSceneCfg):
        """Cloned G1 articulations for independent state evaluation."""

        robot: ArticulationCfg = UNITREE_G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    scene = InteractiveScene(BodySceneCfg(num_envs=num_envs, env_spacing=2.0))
    sim.reset()
    robot: Articulation = scene["robot"]
    joint_indices = _joint_indices(robot)
    body_indices = _body_indices(robot, body_names)

    features = {key: spec for key, spec in source.features.items() if key not in DEFAULT_FEATURES}
    features.update(_body_features(body_names, fields))
    output = LeRobotDataset.create(
        repo_id=_LOCAL_REPO_ID,
        root=output_path,
        robot_type=G1_ROBOT_SPEC.name,
        fps=int(source.fps),
        features=features,
        use_videos=False,
        video_backend="pyav",
    )
    try:
        for episode_number, motion, data in _iter_motion_episodes(source):
            body_states = _compute_body_states(motion, sim, scene, robot, joint_indices, body_indices, num_envs, fields)
            output.save_episode(
                {
                    **data,
                    "size": motion.num_frames,
                    "task": [_TASK] * motion.num_frames,
                    "episode_index": output.num_episodes,
                    "index": [],
                    "task_index": [],
                    **body_states,
                }
            )
            logger.info("Processed episode %s/%s: %s", episode_number + 1, source.num_episodes, motion.id)
    finally:
        output.finalize()

    result = LeRobotDataset(repo_id=_LOCAL_REPO_ID, root=output_path, download_videos=False, video_backend="pyav")
    if result.num_episodes != source.num_episodes or result.num_frames != source.num_frames:
        raise RuntimeError(
            "output episode/frame counts differ from input: "
            f"{result.num_episodes}/{result.num_frames} versus {source.num_episodes}/{source.num_frames}"
        )
    for key in _body_features(body_names, fields):
        if result.features[key]["names"]["body"] != list(body_names):
            raise RuntimeError(f"output feature {key!r} lost its body order")
    print(f"Augmented dataset written to {output_path}")


def _validate_source_dataset(dataset: LeRobotDataset, default_features: dict[str, dict[str, Any]]) -> None:
    """Require canonical G1 motion fields, allowing recorded controls."""
    if dataset.meta.info.robot_type != G1_ROBOT_SPEC.name:
        raise ValueError(f"input robot_type must be {G1_ROBOT_SPEC.name!r}")
    if dataset.num_episodes < 1:
        raise ValueError("input dataset must contain at least one episode")
    if dataset.fps <= 0 or int(dataset.fps) != dataset.fps:
        raise ValueError(f"input dataset FPS must be a positive integer, got {dataset.fps}")

    expected = {**motion_features(G1_ROBOT_SPEC), **default_features}
    missing = sorted(set(expected) - set(dataset.features))
    allowed_measurements = {FEET_CENTER_POSITION_W, FEET_NORMAL_FORCE_W}
    extra = sorted(set(dataset.features) - set(expected) - {ACTION, COMMAND_VELOCITY} - allowed_measurements)
    if missing or extra:
        raise ValueError(
            f"input dataset is not canonical motion with optional controls and measurements; "
            f"missing={missing}, extra={extra}"
        )
    present_measurements = set(dataset.features).intersection(allowed_measurements)
    if present_measurements and present_measurements != allowed_measurements:
        raise ValueError("foot center and normal-force measurements must be provided together")
    for key, spec in expected.items():
        actual = dataset.features[key]
        if actual["dtype"] != spec["dtype"] or tuple(actual["shape"]) != tuple(spec["shape"]):
            raise ValueError(f"input feature {key!r} has an incompatible dtype or shape")
        if "names" in spec and actual.get("names") != spec["names"]:
            raise ValueError(f"input feature {key!r} has incompatible semantic names")

    tasks = dataset.meta.tasks
    if tasks is None:
        task_names: set[str] = set()
    elif "task" in tasks.columns:
        task_names = set(tasks["task"].tolist())
    else:
        task_names = set(tasks.index.tolist())
    if task_names != {_TASK}:
        raise ValueError(f"input dataset must contain only the {_TASK!r} task")


def _joint_indices(robot: Articulation) -> list[int]:
    names = robot.joint_names
    if set(names) != set(G1_ROBOT_SPEC.joint_names) or len(names) != len(G1_ROBOT_SPEC.joint_names):
        raise ValueError(f"simulation joint names do not match the G1 motion contract: {names}")
    source_indices = {name: index for index, name in enumerate(G1_ROBOT_SPEC.joint_names)}
    return [source_indices[name] for name in names]


def _body_indices(robot: Articulation, body_names: tuple[str, ...]) -> list[int]:
    available = {name: index for index, name in enumerate(robot.body_names)}
    missing = [name for name in body_names if name not in available]
    if missing:
        raise ValueError(f"bodies are absent from the G1 articulation: {missing}; available={robot.body_names}")
    return [available[name] for name in body_names]


def _iter_motion_episodes(dataset: LeRobotDataset) -> Iterator[tuple[int, MotionEpisode, dict[str, Any]]]:
    episodes = dataset.meta.episodes
    if episodes is None:
        raise ValueError("input dataset has no episode metadata")
    frames = dataset.hf_dataset
    for episode_number, episode in enumerate(episodes):
        start = int(episode["dataset_from_index"])
        stop = int(episode["dataset_to_index"])
        data = frames[start:stop]
        motion_ids = data[MOTION_ID]
        if not motion_ids or len(set(motion_ids)) != 1:
            raise ValueError(f"episode {episode_number} must contain exactly one motion.id")
        motion = MotionEpisode(
            id=motion_ids[0],
            fps=float(dataset.fps),
            joint_names=G1_ROBOT_SPEC.joint_names,
            root_link_position_w=_float32_array(data, ROOT_LINK_POSITION_W),
            root_link_quaternion_w=_float32_array(data, ROOT_LINK_QUATERNION_W),
            root_link_linear_velocity_w=_float32_array(data, ROOT_LINK_LINEAR_VELOCITY_W),
            root_link_angular_velocity_w=_float32_array(data, ROOT_LINK_ANGULAR_VELOCITY_W),
            joint_position=_float32_array(data, JOINT_POSITION),
            joint_velocity=_float32_array(data, JOINT_VELOCITY),
        )
        yield episode_number, motion, data


def _float32_array(data: dict[str, Any], key: str) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(data[key]), dtype=np.float32)


def _compute_body_states(
    motion: MotionEpisode,
    sim: SimulationContext,
    scene: InteractiveScene,
    robot: Articulation,
    joint_indices: list[int],
    body_indices: list[int],
    num_envs: int,
    fields: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Evaluate requested body states in meters, XYZW, m/s and rad/s.

    All outputs use world axes, with environment placement removed from positions.
    Linear velocity is measured at each link origin. Root and joint
    velocities come from the input motion, so no cross-frame differencing is needed.
    """
    num_bodies = len(body_indices)
    result = {
        _BODY_FIELDS[field][0]: np.empty((motion.num_frames, num_bodies, len(_BODY_FIELDS[field][2])), dtype=np.float32)
        for field in fields
    }
    needs_velocity = "vel" in fields or "ang_vel" in fields
    body_ids = torch.as_tensor(body_indices, device=sim.device, dtype=torch.long)

    for start in range(0, motion.num_frames, num_envs):
        stop = min(start + num_envs, motion.num_frames)
        count = stop - start
        env_ids = torch.arange(count, device=sim.device)
        root_position = torch.as_tensor(motion.root_link_position_w[start:stop], device=sim.device)
        root_quaternion = torch.as_tensor(motion.root_link_quaternion_w[start:stop], device=sim.device)
        root_pose = torch.cat((root_position + scene.env_origins[:count], root_quaternion), dim=-1)
        joints = torch.as_tensor(motion.joint_position[start:stop, joint_indices], device=sim.device)

        robot.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        robot.write_joint_position_to_sim_index(position=joints, env_ids=env_ids)
        if needs_velocity:
            root_velocity = torch.as_tensor(
                np.concatenate(
                    (motion.root_link_linear_velocity_w[start:stop], motion.root_link_angular_velocity_w[start:stop]),
                    axis=-1,
                ),
                device=sim.device,
            )
            joint_velocity = torch.as_tensor(motion.joint_velocity[start:stop, joint_indices], device=sim.device)
            robot.write_root_link_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
            robot.write_joint_velocity_to_sim_index(velocity=joint_velocity, env_ids=env_ids)
        sim.forward()

        for field in fields:
            key, attribute, _ = _BODY_FIELDS[field]
            value = getattr(robot.data, attribute).torch.index_select(0, env_ids).index_select(1, body_ids)
            if field == "pos":
                value = value - scene.env_origins[:count, None, :]
            result[key][start:stop] = value.cpu().numpy()

    for key, value in result.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(f"Newton FK produced non-finite {key} for motion {motion.id!r}")
    if "quat" in fields:
        quaternion = result[_BODY_FIELDS["quat"][0]]
        for body_index in range(num_bodies):
            quaternion[:, body_index] = make_quaternion_continuous(quaternion[:, body_index])
        if not np.allclose(np.linalg.norm(quaternion, axis=-1), 1.0, atol=1.0e-5):
            raise ValueError(f"Newton FK produced non-unit body quaternions for motion {motion.id!r}")
    return result
