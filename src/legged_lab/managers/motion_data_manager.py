# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Motion sampling and projected batches for AMP consumers."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import replace
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.managers import ManagerBase, ManagerTermBase
from isaaclab.utils.string import string_to_callable

from legged_lab.motion_lib.runtime.config import MotionSamplingCfg
from legged_lab.motion_lib.runtime.library import MotionLibrary
from legged_lab.motion_lib.runtime.loading import (
    validate_source_schemas,
)
from legged_lab.motion_lib.runtime.sampling import MotionSampler

from .motion_data_manager_cfg import MotionDataManagerCfg, MotionDataTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class MotionDataTerm(ManagerTermBase):
    """Own one consumer's sampler and synchronous projected batch consumption."""

    cfg: MotionDataTermCfg

    def __init__(self, cfg: MotionDataTermCfg, env: ManagerBasedEnv, library: MotionLibrary, *, name: str):
        super().__init__(cfg, env)
        self.library = library
        validate_source_schemas(library, cfg.sources, cfg.read)
        if cfg.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._sampling = _consumer_sampling(cfg.sampling, name)
        self._sampler = MotionSampler(library, cfg.sources, self._sampling, cfg.read)
        self._closed = False

    @property
    def features(self) -> dict:
        """Source feature metadata shared by compatible consumer sources."""
        return self.library.source(self.cfg.sources[0]).features

    @property
    def num_frames(self) -> int:
        return sum(self.library.source(name).num_frames for name in self.cfg.sources)

    @property
    def num_episodes(self) -> int:
        return sum(self.library.source(name).num_episodes for name in self.cfg.sources)

    @property
    def epoch(self) -> int:
        """Zero-based pass index for sequential and shuffled sampling."""
        return self._sampler.epoch

    @property
    def sampling_bins(self) -> dict[str, dict[int, np.ndarray]]:
        """Adaptive bin boundaries [first_frame, stop_frame), keyed by source and episode."""
        return self._sampler.sampling_bins

    @property
    def sampling_episode_ids(self) -> dict[str, np.ndarray]:
        """Original episode IDs in each source's episode-weight array order."""
        return self._sampler.sampling_episode_ids

    def sample_episode_ids(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw source indices and original episode IDs without reading motion fields.

        Available for random modes, including adaptive sampling. Source indices
        refer to ``cfg.sources``. This consumes only this term's
        random sampler and does not change assigned environment references.
        """
        self._raise_if_closed()
        return self._sampler.sample_episode_ids(count)

    def sample_start_times(
        self, source_indices: Sequence[int] | np.ndarray, episode_ids: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        """Draw legal start times [s] for explicit source/episode pairs in input order.

        Available for random modes, including adaptive sampling. Repeated
        episodes get independent draws. Only the sampler state advances;
        trajectories are neither reassigned nor decoded by this operation.
        """
        self._raise_if_closed()
        return self._sampler.sample_start_times(source_indices, episode_ids)

    def sample(self, count: int | None = None, device: str | torch.device | None = None) -> dict[str, torch.Tensor]:
        """Consume windows; traversal modes return a short tail unless drop_last is set.

        Epochs advance independently of environment resets and PPO updates.
        Random modes use replacement and always return the requested count.
        """
        self._raise_if_closed()
        anchors = self._sample_anchors(self.cfg.batch_size if count is None else count)
        batch = self.library.read_batch(self.cfg.sources, *anchors, self.cfg.read)
        destination = device if device is not None else self.cfg.output_device
        return batch if destination is None else {key: value.to(destination) for key, value in batch.items()}

    def select_episodes(self, episodes: dict[str, tuple[int, ...]]) -> None:
        """Restrict this consumer before its first draw, without changing shared catalogs."""
        self._raise_if_closed()
        if self._sampler.cursor or self._sampler.epoch:
            raise RuntimeError("Episode selection must be established before sampling")
        self._sampler = MotionSampler(self.library, self.cfg.sources, self._sampling, self.cfg.read, episodes=episodes)

    def update_sampling_weights(
        self,
        *,
        source_weights: tuple[float, ...] | None = None,
        episode_weights: dict[str, np.ndarray] | None = None,
        bin_weights: dict[str, dict[int, np.ndarray]] | None = None,
    ) -> None:
        """Apply external priorities to future draws; failure statistics stay with the task."""
        self._raise_if_closed()
        self._sampler.update_weights(
            source_weights=source_weights, episode_weights=episode_weights, bin_weights=bin_weights
        )

    def close(self) -> None:
        self._closed = True

    def _sample_anchors(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("Sample count must be a positive integer")
        if self._sampling.mode in ("sequential", "shuffle"):
            remaining = self._sampler.local_frames - self._sampler.cursor
            if self.cfg.drop_last and count > self._sampler.local_frames:
                raise ValueError("drop_last would produce an empty epoch")
            if remaining == 0 or (self.cfg.drop_last and remaining < count):
                if not self.cfg.repeat:
                    raise StopIteration
                self._sampler.restart_epoch()
        return self._sampler.sample(count)

    def _raise_if_closed(self) -> None:
        if self._closed:
            raise RuntimeError("Motion term is closed")


class MotionDataManager(ManagerBase):
    """Share one motion library across named task terms and their lifecycles."""

    cfg: MotionDataManagerCfg

    def __init__(self, cfg: MotionDataManagerCfg, env: ManagerBasedEnv):
        self._terms: dict[str, MotionDataTerm] = {}
        self.library: MotionLibrary | None = None
        super().__init__(cfg, env)

    def __str__(self) -> str:
        lines = [f"<MotionDataManager> sources={self.library.source_names}, terms={self.active_terms}"]
        for name, term in self._terms.items():
            sampling = term.cfg.sampling
            lines.append(
                f"  {name}: base_seed={sampling.seed}, rank={sampling.rank}, world_size={sampling.world_size},"
                f" consumer_seed={term._sampling.seed}"
            )
        return "\n".join(lines)

    @property
    def active_terms(self) -> list[str]:
        return list(self._terms)

    def get_term(self, name: str) -> MotionDataTerm:
        return self._terms[name]

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> dict:
        """Reset each motion consumer for the selected environments."""
        for term in self._terms.values():
            term.reset(env_ids)
        return {}

    def close(self) -> None:
        for term in self._terms.values():
            term.close()
        if self.library is not None:
            self.library.close()

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        return [(name, (float(term.num_frames), float(term.num_episodes))) for name, term in self._terms.items()]

    def _prepare_terms(self) -> None:
        if not isinstance(self.cfg, MotionDataManagerCfg) or not self.cfg.terms:
            raise ValueError("MotionDataManager requires source and term configurations")
        # The launcher sets these before the RL runner initializes torch.distributed.
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid motion sampling RANK/WORLD_SIZE")
        self.library = MotionLibrary(self.cfg.sources, self.cfg.library)
        try:
            for name, cfg in self.cfg.terms.items():
                if not isinstance(name, str) or not name or not isinstance(cfg, MotionDataTermCfg):
                    raise ValueError("Expected named MotionDataTermCfg entries")
                seed = self._env.cfg.seed if cfg.sampling.seed is None else cfg.sampling.seed
                if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
                    raise ValueError(f"Motion term {name!r} requires a non-negative sampling seed or env.cfg.seed")
                # ManagerBase owns a deep copy; caller templates remain reusable across environments.
                cfg.sampling = replace(cfg.sampling, seed=int(seed), rank=rank, world_size=world_size)
                term_type = string_to_callable(cfg.class_type) if isinstance(cfg.class_type, str) else cfg.class_type
                if not isinstance(term_type, type) or not issubclass(term_type, MotionDataTerm):
                    raise TypeError("class_type must resolve to a MotionDataTerm subclass")
                self._terms[name] = term_type(cfg, self._env, self.library, name=name)
        except BaseException:
            # Construction is a resource boundary: release started readers and propagate unchanged.
            self.close()
            raise


def _consumer_sampling(cfg: MotionSamplingCfg, name: str) -> MotionSamplingCfg:
    """Derive stable consumer seeds without depending on term order or Python hash randomization."""
    label = hashlib.blake2b(name.encode(), digest_size=16).digest()
    seed = np.random.SeedSequence([cfg.seed, int.from_bytes(label, "little")]).generate_state(1, dtype=np.uint64)
    return replace(cfg, seed=int(seed[0]))
