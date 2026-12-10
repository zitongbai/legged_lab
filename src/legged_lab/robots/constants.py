# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot constants shared by simulation configurations and offline learning."""

G1_29DOF_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
"""Canonical G1 joint order for motion data and controller tensors."""

# Newton FK of the configured default pose, with the lowest USD foot collider on z=0.
G1_STANDING_TORSO_HEIGHT = 0.8282
"""G1 torso height [m] in the configured standing pose."""

G1_FOOT_CENTER_OFFSET = (0.035, 0.0, -0.035)
"""Sole reference [m] in either ankle-roll link frame of the G1 rev 1.0 USD.

The XY midpoint uses the heel/forefoot support spheres at x=-0.05/0.12;
Z is their bottom surface, at -0.03 minus the 0.005 m radius.
"""
