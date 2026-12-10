"""Perceptive official rough-terrain task inheriting the complete G1 AMP task."""

import torch
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import reset_scene_to_default
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from legged_lab.envs.mdp import follow_camera
from legged_lab.robots import G1_STANDING_TORSO_HEIGHT
from legged_lab.tasks.amp.mdp.observations import height_scan_image
from legged_lab.tasks.amp.mdp.perceptive import completed_episode_terrain_levels
from legged_lab.tasks.amp.mdp.rewards import FootSupportPenalty, feet_stumble
from legged_lab.tasks.amp.mdp.terminations import LocalTerrainHeightTermination
from legged_lab.terrains.config import AMP_ROUGH_TERRAINS_CFG

from .env_cfg import DECIMATION, SIM_DT, AmpEnvCfg, AmpSceneCfg, ObservationsCfg, RewardsCfg, TerminationsCfg

FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
# The loaded USD includes a toe sphere beyond the four corner spheres in the URDF.
SOLE_POSITION = (0.045, 0.0, -0.035)
SCAN_START_HEIGHT = 0.2


def foot_grid_pattern(cfg: patterns.GridPatternCfg, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Raise yaw-aligned ray starts vertically without rotating the height offset.

    Args:
        cfg: Rectangle size and point spacing [m], ordering, and ray direction.
        device: Device on which to construct the ray tensors.

    Returns:
        Local start positions [m] and directions, each with shape ``(num_rays, 3)``.
        With yaw alignment, the added start height remains aligned with world z.
    """
    starts, directions = patterns.grid_pattern(cfg, device)
    starts[:, 2] = SCAN_START_HEIGHT
    return starts, directions


@configclass
class G1FootScanCfg(RayCasterCfg):
    """Uniform rectangle covering the foot collision bounds plus a small margin."""

    offset = RayCasterCfg.OffsetCfg(pos=SOLE_POSITION)
    ray_alignment = "yaw"
    pattern_cfg = patterns.GridPatternCfg(func=foot_grid_pattern, resolution=0.01, size=(0.21, 0.08), ordering="xy")
    mesh_prim_paths = ["/World/ground"]
    global_world_only = True
    max_distance = 3.0
    update_period = SIM_DT * DECIMATION
    debug_vis = False


@configclass
class FootSupportRewardsCfg(RewardsCfg):
    """Keep AMP rewards and add continuous terrain-to-sole mismatch cost."""

    foot_support = RewardTermCfg(
        func=FootSupportPenalty,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODY_NAMES, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES, preserve_order=True),
            "scan_names": ("left_foot_scan", "right_foot_scan"),
            "sole_position": SOLE_POSITION,
            "sole_normal": (0.0, 0.0, 1.0),
            "distance_tolerance": 0.015,
            "distance_ramp": 0.04,
            "contact_on_force": 20.0,
            "contact_off_force": 10.0,
            "support_ramp_time": 0.04,
        },
    )


@configclass
class PerceptiveAmpRewardsCfg(FootSupportRewardsCfg):
    """Penalize foot collisions with vertical surfaces in rough-terrain AMP."""

    feet_stumble = RewardTermCfg(
        func=feet_stumble,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES, preserve_order=True)},
    )


@configclass
class PerceptiveAmpSceneCfg(AmpSceneCfg):
    """Tile-centered motion resets and a torso-yaw terrain scan."""

    terrain = AmpSceneCfg().terrain.replace(
        terrain_type="generator",
        terrain_generator=AMP_ROUGH_TERRAINS_CFG.copy(),
        use_terrain_origins=True,
        max_init_terrain_level=0,
    )
    heightmap = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(3.2, 2.0), ordering="xy"),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        update_period=SIM_DT * DECIMATION,
        debug_vis=False,
    )
    left_foot_scan = G1FootScanCfg(prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link")
    right_foot_scan = G1FootScanCfg(prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link")


@configclass
class PerceptiveAmpObservationsCfg(ObservationsCfg):
    """Retain AMP proprioception/noise/discriminator groups and add spatial input."""

    @configclass
    class TerrainCfg(ObservationGroupCfg):
        scan = ObservationTermCfg(
            func=height_scan_image,
            params={"sensor_cfg": SceneEntityCfg("heightmap"), "offset": G1_STANDING_TORSO_HEIGHT},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.concatenate_dim = 0

    terrain: TerrainCfg = TerrainCfg()


@configclass
class PerceptiveAmpCurriculumCfg:
    """Promote completed locomotion episodes using the official terrain curriculum."""

    terrain_levels = CurriculumTermCfg(func=completed_episode_terrain_levels)


@configclass
class PerceptiveAmpTerminationsCfg(TerminationsCfg):
    """Measure root clearance above nearby rough terrain instead of world zero."""

    base_height = TerminationTermCfg(func=LocalTerrainHeightTermination, params={"minimum_height": 0.2})


@configclass
class PerceptiveAmpEnvCfg(AmpEnvCfg):
    """AMP with official stairs, slopes and rough ground, without behavior cloning."""

    scene: PerceptiveAmpSceneCfg = PerceptiveAmpSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: PerceptiveAmpObservationsCfg = PerceptiveAmpObservationsCfg()
    rewards: PerceptiveAmpRewardsCfg = PerceptiveAmpRewardsCfg()
    terminations: PerceptiveAmpTerminationsCfg = PerceptiveAmpTerminationsCfg()
    curriculum: PerceptiveAmpCurriculumCfg = PerceptiveAmpCurriculumCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # Match the official G1 rough task's Newton constraint capacity.
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 300
        self.sim.physics.default = self.sim.physics.newton_mjwarp

    def play_mode(self) -> None:
        """Keep training commands and use the selected rough tile's spawn elevation."""
        from legged_lab.terrains import FlatShadedTerrainImporter

        # Keep this terrain layout independent of AmpEnvCfg's collection preset.
        ManagerBasedRLEnvCfg.play_mode(self)
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.events.reset_from_motion = None
        self.events.reset_default = EventTermCfg(func=reset_scene_to_default, mode="reset")
        self.scene.num_envs = 1
        self.scene.terrain.use_terrain_origins = True
        generator = self.scene.terrain.terrain_generator
        generator.num_rows = 5
        generator.num_cols = 5
        generator.curriculum = False
        generator.difficulty_range = (0.85, 0.85)
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.push_robot = None
        self.curriculum.terrain_levels = None
        self.terminations.terrain_bounds = None
        self.scene.heightmap.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.commands.base_velocity.marker_pos_offset = (0.0, 0.0, 1.1)
        self.sim.default_visualizer_cfg.enable_markers = True
        self.sim.default_visualizer_cfg.enable_live_plots = False
        self.scene.terrain.class_type = FlatShadedTerrainImporter
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.12, 0.18, 0.24), roughness=1.0, metallic=0.0
        )
        self.sim.visualizer_cfgs = [NewtonGLVisualizerCfg(enable_shadows=True)]
        self.events.follow_camera = EventTermCfg(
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
