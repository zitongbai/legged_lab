# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-ground G1 environment used as the foundation for AMP locomotion."""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs.mdp import reset_scene_to_default
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import KaminoPADMMSolverCfg, MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from legged_lab.envs import ManagerBasedAmpEnvCfg
from legged_lab.envs.mdp import follow_camera
from legged_lab.managers import MotionDataManagerCfg, MotionDataTermCfg
from legged_lab.motion_lib.runtime.config import LeRobotSourceCfg, MotionReadCfg
from legged_lab.robots import UNITREE_G1_29DOF_CFG

from ... import mdp

SIM_DT = 0.005
DECIMATION = 4
AMP_HISTORY_STEPS = 4
POLICY_HISTORY_STEPS = 5
AMP_WINDOW_OFFSETS = tuple((step - AMP_HISTORY_STEPS + 1) * DECIMATION * SIM_DT for step in range(AMP_HISTORY_STEPS))
MOTION_STATE_FIELDS = {
    "root_position_w_field": "motion.root_link_position_w",
    "root_quaternion_w_field": "motion.root_link_quaternion_w",
    "root_linear_velocity_w_field": "motion.root_link_linear_velocity_w",
    "root_angular_velocity_w_field": "motion.root_link_angular_velocity_w",
    "joint_position_field": "motion.joint_position",
    "joint_velocity_field": "motion.joint_velocity",
}
AMP_EXPERT_FIELDS = {
    key: MOTION_STATE_FIELDS[key]
    for key in (
        "root_quaternion_w_field",
        "root_angular_velocity_w_field",
        "joint_position_field",
        "joint_velocity_field",
    )
}


@configclass
class AmpPhysicsCfg(PresetCfg):
    """Physics presets sized for the G1 articulation and ground contacts."""

    # Match Isaac Lab's G1 locomotion preset and request reproducible physics.
    isaacsim_physx: PhysxCfg = PhysxCfg(deterministic=True, gpu_max_rigid_patch_count=10 * 2**15)
    ovphysx: OvPhysxCfg = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=200,
            nconmax=100,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=True,
    )
    newton_kamino: NewtonCfg = NewtonCfg(
        solver_cfg=KaminoPADMMSolverCfg(sparse_jacobian=True),
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class AmpSceneCfg(InteractiveSceneCfg):
    """Flat terrain, the local 29-DOF Unitree G1, and contact sensing."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    robot: ArticulationCfg = UNITREE_G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        update_period=SIM_DT,
        history_length=3,
        track_air_time=True,
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


@configclass
class ActionsCfg:
    """Position targets for all 29 G1 joints."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True)


@configclass
class CommandsCfg:
    """Omnidirectional walking commands used by the flat G1 task."""

    base_velocity = mdp.LinkVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 6.0),
        rel_standing_envs=0.15,
        rel_in_place_turn_envs=0.17,
        rel_low_speed_envs=0.23,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=1.0,
        debug_vis=False,
        ranges=mdp.LinkVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.25, 1.65),
            lin_vel_y=(-0.65, 0.65),
            ang_vel_z=(-1.55, 1.55),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class ObservationsCfg:
    """Walking policy, privileged critic, and AMP discriminator observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Five noisy proprioceptive and command frames for the actor."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            history_length=POLICY_HISTORY_STEPS,
            flatten_history_dim=True,
        )
        root_local_rot_tan_norm = ObsTerm(
            func=mdp.root_local_rot_tan_norm,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            history_length=POLICY_HISTORY_STEPS,
            flatten_history_dim=True,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            history_length=POLICY_HISTORY_STEPS,
            flatten_history_dim=True,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            history_length=POLICY_HISTORY_STEPS,
            flatten_history_dim=True,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            history_length=POLICY_HISTORY_STEPS,
            flatten_history_dim=True,
        )
        actions = ObsTerm(
            func=mdp.last_action,
            history_length=POLICY_HISTORY_STEPS,
            flatten_history_dim=True,
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Five clean state and command frames, including root linear velocity."""

        base_lin_vel = ObsTerm(
            func=mdp.base_link_lin_vel, history_length=POLICY_HISTORY_STEPS, flatten_history_dim=True
        )
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, history_length=POLICY_HISTORY_STEPS, flatten_history_dim=True)
        root_local_rot_tan_norm = ObsTerm(
            func=mdp.root_local_rot_tan_norm, history_length=POLICY_HISTORY_STEPS, flatten_history_dim=True
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            history_length=POLICY_HISTORY_STEPS,
            flatten_history_dim=True,
        )
        joint_pos = ObsTerm(func=mdp.joint_pos, history_length=POLICY_HISTORY_STEPS, flatten_history_dim=True)
        joint_vel = ObsTerm(func=mdp.joint_vel, history_length=POLICY_HISTORY_STEPS, flatten_history_dim=True)
        actions = ObsTerm(func=mdp.last_action, history_length=POLICY_HISTORY_STEPS, flatten_history_dim=True)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()

    @configclass
    class DiscriminatorCfg(ObsGroup):
        """One simulated frame in the discriminator's feature order."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    disc: DiscriminatorCfg = DiscriminatorCfg()


@configclass
class EventCfg:
    """Reference resets and flat-ground dynamics randomization."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    reset_from_motion = EventTerm(
        func=mdp.reset_robot_from_motion,
        mode="reset",
        params={
            "term_name": "reset",
            **MOTION_STATE_FIELDS,
            "use_motion_root_position": True,
            "use_motion_root_quaternion": True,
            "height_offset": 0.1,
            "default_pose_probability": 0.2,
            "pose_range": {
                "x": (-0.25, 0.25),
                "y": (-0.25, 0.25),
                "z": (-0.02, 0.02),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-0.25, 0.25),
            },
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_link_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}, "asset_name": "robot"},
    )


@configclass
class RewardsCfg:
    """Flat G1 velocity tracking, gait shaping, and failure penalties."""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_link_lin_vel_xy_yaw_frame_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.35},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.35},
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    lin_vel_z_l2 = RewTerm(func=mdp.link_lin_vel_z_l2, weight=-1.5)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])},
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.25e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint"])},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"]),
        },
    )
    joint_deviation_legs = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_hip_pitch_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
            ),
        },
    )
    joint_deviation_arms = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.05,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
            ),
        },
    )
    joint_deviation_waist = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.1,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*_joint")},
    )
    stand_still_stability = RewTerm(
        func=mdp.stand_still_stability,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "contact_threshold": 10.0,
            "linear_velocity_std": 0.15,
            "angular_velocity_std": 0.3,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 0.35,
            "command_threshold": 0.1,
            "angular_command_threshold": 0.2,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_link_slide,
        weight=-0.75,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    feet_contact_spin = RewTerm(
        func=mdp.feet_contact_yaw_rate,
        weight=-0.3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "threshold": 1.0,
        },
    )
    feet_flight = RewTerm(
        func=mdp.feet_flight_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 1.0,
        },
    )
    undesired_arm_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_elbow_link", ".*_wrist_.*"]),
            "threshold": 1.0,
        },
    )
    undesired_knee_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-5.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_knee_link", "right_knee_link"]),
            "threshold": 1.0,
        },
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


@configclass
class TerminationsCfg:
    """End an episode on timeout, excessive root tilt, a fall, or torso/pelvis contact."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    terrain_bounds: DoneTerm | None = None
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.pi / 4})
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["pelvis", "torso_link"]),
            "threshold": 1.0,
        },
    )


@configclass
class AmpMotionDataCfg(MotionDataManagerCfg):
    """G1 reference motions for resets and AMP expert windows."""

    sources: dict[str, LeRobotSourceCfg] = {
        "g1_motion": LeRobotSourceCfg(
            repo_id="legged-lab/local-motion",
            root="lerobotv3_data/g1_amp_motiondecode_50hz",
        )
    }
    terms: dict[str, MotionDataTermCfg] = {
        "reset": MotionDataTermCfg(
            sources=("g1_motion",), read=MotionReadCfg(offsets={key: (0.0,) for key in MOTION_STATE_FIELDS.values()})
        ),
        "expert": MotionDataTermCfg(
            sources=("g1_motion",),
            read=MotionReadCfg(offsets={feature: AMP_WINDOW_OFFSETS for feature in AMP_EXPERT_FIELDS.values()}),
            batch_size=2048,
            drop_last=False,
            repeat=True,
        ),
    }


@configclass
class AmpEnvCfg(ManagerBasedAmpEnvCfg):
    """Flat-ground G1 velocity-tracking task with AMP style learning."""

    scene: AmpSceneCfg = AmpSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    motion_data: AmpMotionDataCfg = AmpMotionDataCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Align the physics step and contact sensor with G1 control."""
        self.decimation = DECIMATION
        self.episode_length_s = 20.0
        self.sim.dt = SIM_DT
        self.sim.render_interval = self.decimation
        self.sim.physics = AmpPhysicsCfg()
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(8.0, 0.0, 5.0))

    def play_mode(self) -> None:
        """Play short episodes with the training velocity-command distribution.

        Isaac Lab applies explicit Hydra scalar overrides after these defaults.
        Environment origins retain the scene's regular grid on an infinite
        collision plane.
        """
        super().play_mode()
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.events.reset_from_motion = None
        self.events.reset_default = EventTerm(func=reset_scene_to_default, mode="reset")
        self.commands.base_velocity.debug_vis = True
        # Use fixed physical properties and disable external pushes during playback.
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.push_robot = None
        self.episode_length_s = 10.0
        self.events.follow_camera = EventTerm(
            func=follow_camera,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=True,
            params={
                "asset_name": "robot",
                "env_index": 0,
                "eye_offset": (1.8, -1.8, 1.1),
                "lookat_offset": (0.0, 0.0, 0.2),
            },
        )
