# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the generated task registrations."""

from importlib.metadata import distribution

import gymnasium as gym

import legged_lab.tasks  # noqa: F401


def test_task_registrations():
    expected = {
        "LeggedLab-Amp-G1": ("env_cfg:AmpEnvCfg", "PPORunnerCfg"),
        "LeggedLab-Amp-Perceptive-G1": ("perceptive_env_cfg:PerceptiveAmpEnvCfg", "PerceptivePPORunnerCfg"),
    }
    plugins = distribution("legged_lab").entry_points.select(group="isaaclab.tasks")
    assert [(ep.name, ep.value) for ep in plugins] == [("legged_lab", "legged_lab.tasks")]
    assert {
        spec.id
        for spec in gym.registry.values()
        if spec.id.startswith("LeggedLab-") or str(spec.entry_point).startswith("legged_lab.")
    } == set(expected)
    for task, (env_cfg, runner) in expected.items():
        spec = gym.spec(task)
        assert spec.entry_point == "legged_lab.envs:ManagerBasedAmpEnv"
        assert spec.kwargs["default_agent"] == "rsl_rl"
        assert spec.kwargs["env_cfg_entry_point"] == f"legged_lab.tasks.amp.config.g1.{env_cfg}"
        assert spec.kwargs["rsl_rl_cfg_entry_point"] == f"legged_lab.tasks.amp.config.g1.agents.rsl_rl_ppo_cfg:{runner}"
