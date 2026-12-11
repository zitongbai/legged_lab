# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based RL environment with environment-owned reference motion data."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import index_fill_

from legged_lab.managers import MotionDataManager

from .manager_based_amp_env_cfg import ManagerBasedAmpEnvCfg


class ManagerBasedAmpEnv(ManagerBasedRLEnv):
    """Attach environment-owned motion datasets to a manager-based RL environment."""

    cfg: ManagerBasedAmpEnvCfg

    def load_managers(self) -> None:
        """Create the motion manager before terms that may consume its data."""
        self.motion_data_manager: MotionDataManager | None = None
        if self.cfg.motion_data is not None:
            self.motion_data_manager = MotionDataManager(self.cfg.motion_data, self)
            print("[INFO] Motion Data Manager: ", self.motion_data_manager)
        super().load_managers()

    def _reset_idx(self, env_ids: torch.Tensor | slice):
        """Evaluate completed trajectories, then prepare references for reset events.

        Follow the pinned ManagerBasedRLEnv reset order, inserting motion reset
        after curriculum evaluation and before scene reset and reset events.
        """
        self.curriculum_manager.compute(env_ids=env_ids)
        motion_log = {}
        if self.motion_data_manager is not None:
            motion_log = self.motion_data_manager.reset(env_ids)
        self.scene.reset(env_ids)
        if "reset" in self.event_manager.active_terms:
            self.event_manager.apply(
                mode="reset", env_ids=env_ids, global_env_step_count=self._sim_step_counter // self.cfg.decimation
            )
        self.extras["log"] = motion_log
        for manager in (
            self.observation_manager,
            self.action_manager,
            self.reward_manager,
            self.curriculum_manager,
            self.command_manager,
            self.event_manager,
            self.termination_manager,
            self.recorder_manager,
        ):
            self.extras["log"].update(manager.reset(env_ids))
        index_fill_(self.episode_length_buf, env_ids, 0)

    def close(self) -> None:
        """Release motion resources before the simulation and scene are destroyed."""
        manager = getattr(self, "motion_data_manager", None)
        if not self._is_closed and manager is not None:
            manager.close()
            self.motion_data_manager = None
        super().close()
