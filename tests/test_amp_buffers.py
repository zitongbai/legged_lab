# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for AMP temporal-history and replay buffers."""

import pytest
import torch

from legged_lab.algorithms.rsl_rl.amp import AmpReplayBuffer, DiscriminatorHistory

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_discriminator_history_keeps_chronological_windows():
    """Non-terminal transitions shift each environment's history independently."""
    history = DiscriminatorHistory(torch.tensor([[0.0], [10.0]]), history_length=3)

    windows = history.advance(
        returned_frame=torch.tensor([[1.0], [11.0]]),
        dones=torch.tensor([False, False]),
    )

    torch.testing.assert_close(windows, torch.tensor([[[0.0], [0.0], [1.0]], [[10.0], [10.0], [11.0]]]))
    torch.testing.assert_close(history.frames, windows)


def test_discriminator_history_uses_final_frame_then_starts_new_episode():
    """A done row ends with final_obs and is then initialized from the autoreset observation."""
    history = DiscriminatorHistory(torch.tensor([[0.0], [10.0]]), history_length=3)
    history.advance(torch.tensor([[1.0], [11.0]]), torch.tensor([False, False]))

    terminal_windows = history.advance(
        returned_frame=torch.tensor([[100.0], [12.0]]),
        dones=torch.tensor([True, False]),
        final_frame=torch.tensor([[2.0], [12.0]]),
    )

    torch.testing.assert_close(
        terminal_windows,
        torch.tensor([[[0.0], [1.0], [2.0]], [[10.0], [11.0], [12.0]]]),
    )
    torch.testing.assert_close(
        history.frames,
        torch.tensor([[[100.0], [100.0], [100.0]], [[10.0], [11.0], [12.0]]]),
    )

    next_windows = history.advance(
        returned_frame=torch.tensor([[101.0], [13.0]]),
        dones=torch.tensor([False, False]),
    )
    torch.testing.assert_close(next_windows[0], torch.tensor([[100.0], [100.0], [101.0]]))


def test_discriminator_history_requires_final_frame_for_done_rows():
    """A missing final observation must fail instead of mixing the reset frame into the old episode."""
    history = DiscriminatorHistory(torch.tensor([[0.0]]), history_length=3)

    with pytest.raises(RuntimeError, match="compute_final_obs"):
        history.advance(torch.tensor([[100.0]]), torch.tensor([True]))


def test_discriminator_history_can_reset_selected_rows():
    """Explicit partial resets repeat only the selected environments' initial frames."""
    history = DiscriminatorHistory(torch.tensor([[0.0], [10.0], [20.0]]), history_length=2)
    history.advance(torch.tensor([[1.0], [11.0], [21.0]]), torch.tensor([False, False, False]))

    history.reset(torch.tensor([[100.0], [300.0]]), env_ids=torch.tensor([0, 2]))

    torch.testing.assert_close(
        history.frames,
        torch.tensor([[[100.0], [100.0]], [[10.0], [11.0]], [[300.0], [300.0]]]),
    )


def test_amp_replay_buffer_overwrites_oldest_step_and_samples_windows():
    """Replay storage keeps complete windows from the most recent environment steps."""
    replay = AmpReplayBuffer(max_length=2, batch_size=2, device="cpu")
    replay.append(torch.full((2, 3, 1), 1.0))
    replay.append(torch.full((2, 3, 1), 2.0))
    replay.append(torch.full((2, 3, 1), 3.0))

    batches = list(replay.mini_batch_generator(fetch_length=2, num_mini_batches=2, num_epochs=1))

    assert replay.length == 2
    assert [batch.shape for batch in batches] == [(2, 3, 1), (2, 3, 1)]
    sampled_values = torch.cat(batches)[:, 0, 0].sort().values
    torch.testing.assert_close(sampled_values, torch.tensor([2.0, 2.0, 3.0, 3.0]))
