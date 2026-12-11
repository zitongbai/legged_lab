# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Temporal-history and replay storage for AMP discriminator inputs."""

from collections.abc import Iterator

import torch


class DiscriminatorHistory:
    """Maintain chronological discriminator windows without crossing episode boundaries.

    Frames are stored oldest-to-newest with shape ``(num_envs, history_length, frame_dim)``.
    The first frame of an episode is repeated across the initial window, matching the warm-up
    behavior of Isaac Lab's observation history buffers.
    """

    def __init__(self, initial_frame: torch.Tensor, history_length: int):
        """Initialize every environment from its first frame.

        Args:
            initial_frame: Initial discriminator frame with shape ``(num_envs, frame_dim)``.
            history_length: Number of frames retained per environment.

        Raises:
            ValueError: If the frame is not two-dimensional or the history length is invalid.
        """
        if initial_frame.ndim != 2:
            raise ValueError(
                f"Expected initial_frame with shape (num_envs, frame_dim), got {tuple(initial_frame.shape)}."
            )
        if history_length < 1:
            raise ValueError(f"history_length must be positive, got {history_length}.")

        self._history_length = history_length
        self._frames = initial_frame.unsqueeze(1).expand(-1, history_length, -1).clone()

    """
    Properties.
    """

    @property
    def history_length(self) -> int:
        """Number of frames in each discriminator window."""
        return self._history_length

    @property
    def frames(self) -> torch.Tensor:
        """Current history buffer with shape ``(num_envs, history_length, frame_dim)``."""
        return self._frames

    """
    Operations.
    """

    def advance(
        self,
        returned_frame: torch.Tensor,
        dones: torch.Tensor,
        final_frame: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Append one transition and prepare done environments for their next episode.

        ``returned_frame`` is the normal same-step autoreset observation. It belongs to the new
        episode for done environments. ``final_frame`` is therefore substituted only for done
        rows while constructing the window for the transition that just completed. Afterwards,
        done rows are initialized from ``returned_frame`` for the next call.

        Args:
            returned_frame: Observation returned by the environment, shaped ``(num_envs, frame_dim)``.
            dones: Episode-boundary mask, shaped ``(num_envs,)``.
            final_frame: Pre-reset frame from ``extras["final_obs"]``. Required when any row is done.

        Returns:
            Transition windows shaped ``(num_envs, history_length, frame_dim)``.

        Raises:
            ValueError: If an input shape, dtype, or device is incompatible with the history.
            RuntimeError: If a terminal frame is missing for a done environment.
        """
        self._validate_frame(returned_frame, "returned_frame")
        if dones.ndim != 1 or dones.shape[0] != self._frames.shape[0]:
            raise ValueError(f"Expected dones with shape ({self._frames.shape[0]},), got {tuple(dones.shape)}.")
        if dones.device != self._frames.device:
            raise ValueError(f"Expected dones on {self._frames.device}, got {dones.device}.")

        done_mask = dones.bool()
        has_dones = bool(torch.any(done_mask).item())
        transition_frame = returned_frame
        if has_dones:
            if final_frame is None:
                raise RuntimeError(
                    "A terminal discriminator frame is required when an environment is done. "
                    "Enable ManagerBasedRLEnvCfg.compute_final_obs."
                )
            self._validate_frame(final_frame, "final_frame")
            transition_frame = returned_frame.clone()
            transition_frame[done_mask] = final_frame[done_mask]

        transition_window = torch.cat((self._frames[:, 1:], transition_frame.unsqueeze(1)), dim=1)
        self._frames.copy_(transition_window)

        if has_dones:
            reset_frames = returned_frame[done_mask].unsqueeze(1)
            self._frames[done_mask] = reset_frames.expand(-1, self._history_length, -1)

        return transition_window

    def reset(self, initial_frame: torch.Tensor, env_ids: torch.Tensor | None = None):
        """Reinitialize all or selected environments by repeating their initial frame.

        Args:
            initial_frame: Frames for all environments or only ``env_ids``.
            env_ids: Environments to reset. When omitted, all environments are reset.

        Raises:
            ValueError: If the supplied frame batch does not match the reset selection.
        """
        if initial_frame.ndim != 2 or initial_frame.shape[1] != self._frames.shape[2]:
            raise ValueError(
                f"Expected initial_frame with frame dimension {self._frames.shape[2]}, "
                f"got {tuple(initial_frame.shape)}."
            )
        if initial_frame.device != self._frames.device or initial_frame.dtype != self._frames.dtype:
            raise ValueError("initial_frame must use the history buffer's device and dtype.")

        if env_ids is None:
            if initial_frame.shape[0] != self._frames.shape[0]:
                raise ValueError(f"Expected {self._frames.shape[0]} initial frames, got {initial_frame.shape[0]}.")
            self._frames.copy_(initial_frame.unsqueeze(1).expand_as(self._frames))
            return

        if env_ids.ndim != 1 or env_ids.device != self._frames.device:
            raise ValueError("env_ids must be a one-dimensional tensor on the history buffer's device.")
        if initial_frame.shape[0] != env_ids.numel():
            raise ValueError(f"Expected {env_ids.numel()} selected initial frames, got {initial_frame.shape[0]}.")
        self._frames[env_ids] = initial_frame.unsqueeze(1).expand(-1, self._history_length, -1)

    """
    Internal helpers.
    """

    def _validate_frame(self, frame: torch.Tensor, name: str):
        expected_shape = (self._frames.shape[0], self._frames.shape[2])
        if tuple(frame.shape) != expected_shape:
            raise ValueError(f"Expected {name} with shape {expected_shape}, got {tuple(frame.shape)}.")
        if frame.device != self._frames.device:
            raise ValueError(f"Expected {name} on {self._frames.device}, got {frame.device}.")
        if frame.dtype != self._frames.dtype:
            raise ValueError(f"Expected {name} with dtype {self._frames.dtype}, got {frame.dtype}.")


class AmpReplayBuffer:
    """Store batched discriminator samples in a fixed-size ring buffer.

    This buffer stores complete temporal windows. It is separate from
    :class:`DiscriminatorHistory`, which assembles consecutive frames for each live environment.
    """

    def __init__(self, max_length: int, batch_size: int, device: str | torch.device):
        """Initialize an empty replay buffer.

        Args:
            max_length: Maximum number of environment steps retained.
            batch_size: Number of parallel environments in every appended batch.
            device: Storage device.

        Raises:
            ValueError: If ``max_length`` or ``batch_size`` is not positive.
        """
        if max_length < 1:
            raise ValueError(f"max_length must be positive, got {max_length}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        self._max_length = max_length
        self._batch_size = batch_size
        self._device = torch.device(device)
        self._num_pushes = 0
        self._buffer: torch.Tensor | None = None

    """
    Properties.
    """

    @property
    def batch_size(self) -> int:
        """Number of parallel samples in each append."""
        return self._batch_size

    @property
    def device(self) -> torch.device:
        """Storage device."""
        return self._device

    @property
    def max_length(self) -> int:
        """Maximum number of appended environment steps retained."""
        return self._max_length

    @property
    def length(self) -> int:
        """Number of populated environment steps."""
        return min(self._num_pushes, self._max_length)

    """
    Operations.
    """

    def append(self, data: torch.Tensor):
        """Append one batched set of discriminator samples.

        Args:
            data: Samples shaped ``(batch_size, ...)``.

        Raises:
            ValueError: If the batch or sample shape changes.
        """
        if data.shape[0] != self._batch_size:
            raise ValueError(f"Expected batch size {self._batch_size}, got {data.shape[0]}.")
        data = data.to(self._device)
        if self._buffer is None:
            self._buffer = torch.empty(
                (self._max_length, *data.shape),
                dtype=data.dtype,
                device=self._device,
            )
        elif tuple(data.shape) != tuple(self._buffer.shape[1:]):
            raise ValueError(f"Expected sample shape {tuple(self._buffer.shape[1:])}, got {tuple(data.shape)}.")

        write_index = self._num_pushes % self._max_length
        self._buffer[write_index].copy_(data)
        self._num_pushes += 1

    def mini_batch_generator(
        self,
        fetch_length: int,
        num_mini_batches: int,
        num_epochs: int,
    ) -> Iterator[torch.Tensor]:
        """Yield shuffled mini-batches from the most recent replay contents.

        Args:
            fetch_length: Number of environment steps sampled per epoch.
            num_mini_batches: Number of equally sized batches per epoch.
            num_epochs: Number of reshuffled passes over the sampled data.

        Yields:
            Tensors shaped ``(mini_batch_size, ...)``.

        Raises:
            RuntimeError: If the buffer is empty.
            ValueError: If the requested sample count is invalid or cannot be divided evenly.
        """
        if self._buffer is None or self.length == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer.")
        if fetch_length < 1 or fetch_length > self.length:
            raise ValueError(f"fetch_length must be in [1, {self.length}], got {fetch_length}.")
        if num_mini_batches < 1 or num_epochs < 1:
            raise ValueError("num_mini_batches and num_epochs must be positive.")

        epoch_batch_size = self._batch_size * fetch_length
        if epoch_batch_size % num_mini_batches != 0:
            raise ValueError(f"Sample count {epoch_batch_size} is not divisible by {num_mini_batches} mini-batches.")

        populated = self._buffer[: self.length].flatten(0, 1)
        selected_indices = torch.randperm(populated.shape[0], device=self._device)[:epoch_batch_size]
        mini_batch_size = epoch_batch_size // num_mini_batches
        for _ in range(num_epochs):
            epoch_indices = selected_indices[torch.randperm(epoch_batch_size, device=self._device)]
            for batch_index in range(num_mini_batches):
                start = batch_index * mini_batch_size
                stop = start + mini_batch_size
                yield populated[epoch_indices[start:stop]]

    def sample(self, count: int) -> torch.Tensor:
        """Draw one discriminator batch from all populated agent windows."""
        if self._buffer is None or self.length == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer.")
        populated = self._buffer[: self.length].flatten(0, 1)
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= len(populated):
            raise ValueError(f"AMP replay sample count must be in [1, {len(populated)}], got {count}.")
        indices = torch.randperm(len(populated), device=self._device)[:count]
        return populated.index_select(0, indices)
