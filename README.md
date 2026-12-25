# 🤖 Legged Lab

[![Newton](https://img.shields.io/badge/Physics-Newton-silver.svg)](https://github.com/newton-physics/newton)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0.0-silver)](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](LICENCE)

## Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [News & Updates](#news-updates)
- [Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [Setup Steps](#setup-steps)
- [Usage](#usage)
  - [Prepare Motion Data](#prepare-motion-data)
  - [Training & Play](#training-and-play)
  - [Deployment (sim2sim & sim2real)](#deployment)
- [Roadmap](#roadmap)
- [Acknowledgement](#acknowledgement)

<a id="overview"></a>
## 📖 Overview

This repository is an extension for legged robot reinforcement learning based on Isaac Lab, which allows to develop in an isolated environment, outside of the core Isaac Lab repository. The AMP algorithm extends [RSL-RL](https://github.com/leggedrobotics/rsl_rl) and runs on the Newton MJWarp physics backend by default.

**Key Features:**

- `AMP` Adversarial Motion Priors (AMP) for humanoid robots, including Unitree G1. We suggest retargeting the human motion data by [GMR](https://github.com/YanjieZe/GMR).
- `Perceptive AMP` for Unitree G1 on flat tiles, rough ground, and slopes. The policy uses a torso height scan alongside proprioception.

<a id="demo"></a>
## Demo

### Real-World Deployment (Sim2Real)

The Unitree G1 runs an AMP policy trained with Legged Lab and deployed using [legged_ros2](#deployment).

<p align="center">

https://github.com/user-attachments/assets/a3d4fe37-1423-48d8-b779-4126821041a2

</p>

### Simulation (Isaac Lab)

Adversarial Motion Priors for Unitree G1 (`LeggedLab-Amp-G1`, `model_10200.pt`, Newton MJWarp):

| Low-Speed Walk (`vx = 0.4 m/s`) | Medium-Speed Walk (`vx = 0.9 m/s`) | High-Speed Walk (`vx = 1.5 m/s`) |
| :---: | :---: | :---: |
| <video src="https://github.com/user-attachments/assets/b1793c50-5baa-4036-9f00-f92ef3dfc925" width="280" controls></video> | <video src="https://github.com/user-attachments/assets/f83f2a15-7f3b-4d04-9a60-627e762bc81f" width="280" controls></video> | <video src="https://github.com/user-attachments/assets/cc936e95-4c8a-4788-9a97-57c6e72b550d" width="280" controls></video> |

| Sidestepping (`vy = 0.5 m/s`) | In-Place Turn (`wz = 1.2 rad/s`) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/1d669723-8889-4970-8721-f4e54048da84" width="280" controls></video> | <video src="https://github.com/user-attachments/assets/4ab0ee33-cc00-4cb8-93c4-c885f465d459" width="280" controls></video> |

<a id="news-updates"></a>
## 🔥 News & Updates

- 2026/12/25: We deployed an AMP policy on a Unitree G1 and released [legged_ros2](https://github.com/zitongbai/legged_ros2) for [MuJoCo sim2sim and real-world deployment](#deployment).
- 2026/12/09: Migrate G1 AMP to Isaac Lab 3.0.0 and Newton. Add perceptive AMP and LeRobot v3 motion data.
- 2026/06/30: Adapt to Isaac Lab v2.3.2. Fix `pretrained_checkpoint` import path (`isaaclab.utils` → `isaaclab_rl.utils`).
- 2026/02/09: Add Dockerfile + bash script workflow, including host path requirement for local `rsl_rl`.
- 2025/12/16: Test in Isaac Lab 2.3.1 and RSL-RL 3.2.0.
- 2025/12/05: Use git lfs to store large files, including motion data and robot models.
- 2025/11/23: Add Symmetry data augmentation in AMP training.
- 2025/11/22: New implementation of AMP.
- 2025/11/19: Add DeepMimic for G1.
- 2025/10/14: Update to support rsl_rl v3.1.1. Only walking in flat terrain is supported now.
- 2025/08/24: Support using more steps observations and motion data in AMP training.
- 2025/08/22: Compatible with Isaac Lab 2.2.0.
- 2025/08/21: Add support for retargeting human motion data by [GMR](https://github.com/YanjieZe/GMR).

<a id="installation"></a>
## ⚙️ Installation

<a id="prerequisites"></a>
### Prerequisites

- **uv**: Install [uv](https://docs.astral.sh/uv/) to set up Python 3.12 and Isaac Lab 3.0.0.
- **GPU**: Use an NVIDIA GPU with a CUDA 13-compatible driver for training.
- **Git LFS**: Required for downloading large model files.

<a id="setup-steps"></a>
### Setup Steps

1.  **Clone the Repository**
    Clone this repository into its own directory.

    ```bash
    # Option 1: HTTPS
    git clone https://github.com/zitongbai/legged_lab

    # Option 2: SSH
    git clone git@github.com:zitongbai/legged_lab.git

    cd legged_lab
    ```

2.  **Pull Git LFS Assets**
    Install and initialize `git-lfs` on your machine (one-time), then pull large assets (USD models and motion data) for this repository.

    ```bash
    git lfs install --local
    git lfs pull
    ```

3.  **Install the Package**
    From the repository root, install the official Isaac Lab wheel, RSL-RL, and motion tools in a local `.venv`.

    ```bash
    uv sync --locked --extra motion-data --extra video --extra viser
    ```

4.  **Check the Installation**

    ```bash
    uv run isaaclab list_envs --keyword LeggedLab
    ```

    You should see `LeggedLab-Amp-G1` and `LeggedLab-Amp-Perceptive-G1`.

    On shared Linux servers, if the Isaac Lab asset cache under `/tmp` belongs to another account, select a writable directory before training:

    ```bash
    mkdir -p -m 700 "$PWD/temp/isaaclab-tmp"
    export TMPDIR="$PWD/temp/isaaclab-tmp"
    ```

<a id="usage"></a>
## 🚀 Usage

<a id="prepare-motion-data"></a>
### 1. Prepare Motion Data

We have already provided 160 MotionDecode clips at 50 Hz in the `datasets/lerobotv3_data/g1_amp_motiondecode_50hz/` folder for training. To preview the bundled motions in Viser, run:

```bash
uv run --extra motion-data --extra viser python scripts/motion_lib/viewer.py \
    --dataset lerobotv3_data/g1_amp_motiondecode_50hz
```

If you want to add more motion data, you can do so by following the steps below.

1. Prepare G1 motion files in LAFAN1 or MotionDecode format. Set the source root and motion selection in the corresponding YAML under `scripts/motion_lib/config/`.
2. Use a helper script to convert the motion data to LeRobot v3. For example, for MotionDecode:

    ```bash
    uv run --extra motion-data python scripts/motion_lib/convert.py \
        --source motiondecode --config motiondecode/g1.yaml \
        --output local/g1_motiondecode --repo-id legged-lab/g1-motiondecode
    ```

3. Set the motion source in [AmpMotionDataCfg](src/legged_lab/tasks/amp/config/g1/env_cfg.py) to your dataset. Relative dataset paths start at `datasets/`.

<a id="training-and-play"></a>
### 2. Training & Play

#### 🏃 Adversarial Motion Priors (AMP)

<details>
<summary>Train</summary>

To train the AMP algorithm, you can run the following command:

```bash
uv run --extra motion-data isaaclab train --rl_library rsl_rl --task LeggedLab-Amp-G1 --max_iterations 50000
```

To train on rough terrain, use `--task LeggedLab-Amp-Perceptive-G1`. For a quick check of either task, set `--num_envs 16 --max_iterations 2 --seed 42`.

To select a different GPU:

```bash
# replace `x` with the gpu id you want to use
CUDA_VISIBLE_DEVICES=x uv run --extra motion-data isaaclab train --rl_library rsl_rl --task LeggedLab-Amp-G1
```

For more details about the arguments, run `uv run --extra motion-data isaaclab train --help`.

</details>

<details>
<summary>Play</summary>

You can play the trained model in Viser or record a video with Newton GL. Use the same task ID as the checkpoint:

```bash
# replace the checkpoint path with the path to your trained model
CHECKPOINT=/absolute/path/to/model.pt
uv run --extra motion-data --extra viser isaaclab play --rl_library rsl_rl \
    --task LeggedLab-Amp-G1 --checkpoint "$CHECKPOINT" --num_envs 1 --viz viser --real-time

uv run --extra motion-data --extra video isaaclab play --rl_library rsl_rl \
    --task LeggedLab-Amp-G1 --checkpoint "$CHECKPOINT" --num_envs 1 --viz newton_gl --video --video_length 500
```

The video will be saved in the `logs/rsl_rl/experiment_name/run_name/videos/play` directory.

</details>

<a id="deployment"></a>
### Deployment (sim2sim & sim2real)

To try a pretrained G1 policy in MuJoCo, follow the [legged_ros2 setup guide](https://github.com/zitongbai/legged_ros2/tree/humble#installation).
The repository includes ONNX models and matching controller configurations for both AMP and Perceptive AMP.
You can start with the flat-ground example without training a policy yourself.

For sim2real, see the [G1 hardware guide](https://github.com/zitongbai/legged_ros2/tree/humble#hardware-and-perception).
`legged_ros2` is under active development, so use the documentation that matches your checkout.

<a id="roadmap"></a>
## 🗺️ Roadmap

- [ ] Add more legged robots, such as Unitree H1
- [x] Self-contact penalty in AMP
- [x] Asymmetric Actor-Critic in AMP
- [x] Symmetric Reward
- [x] MuJoCo sim2sim via [legged_ros2](#deployment)
- [x] Sim2real on Unitree G1
- [ ] Add support for image observations
- [x] Walk in rough terrain with AMP

<a id="acknowledgement"></a>
## 🙏 Acknowledgement

We would like to express our gratitude to the following open-source projects:

- [**Isaac Lab**](https://github.com/isaac-sim/IsaacLab) - The foundation of this project.
- [**RSL-RL**](https://github.com/leggedrobotics/rsl_rl) - Reinforcement learning algorithms for legged robots.
- [**AMP_for_hardware**](https://github.com/Alescontrela/AMP_for_hardware) - Inspiration for AMP implementation.
- [**GMR**](https://github.com/YanjieZe/GMR) - Excellent motion retargeting library.
- [**MimicKit**](https://github.com/xbpeng/MimicKit) - Reference for imitation learning.
- [**MotionDecode**](https://huggingface.co/datasets/CMRobot/MotionDecode) - Chingmu provided the Unitree G1 motion data used to build our 50 Hz AMP demonstrations.
