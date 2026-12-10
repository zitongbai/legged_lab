"""Unit contracts for hierarchical motion-anchor sampling."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("lerobot")

from legged_lab.motion_lib.runtime.config import MotionReadCfg, MotionSamplingCfg
from legged_lab.motion_lib.runtime.sampling import MotionSampler

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


class _Dataset:
    episode_ids = np.array([100, 200, 300], dtype=np.int64)
    lengths = np.array([2, 4, 8], dtype=np.int64)
    fps = 10.0

    def episode_positions(self, episode_ids: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(self.episode_ids, episode_ids)
        if np.any(positions >= len(self.episode_ids)) or not np.array_equal(self.episode_ids[positions], episode_ids):
            raise ValueError("unknown episode")
        return positions


class _EmptyDataset(_Dataset):
    episode_ids = np.array([0], dtype=np.int64)
    lengths = np.array([0], dtype=np.int64)


class _Library:
    def __init__(self) -> None:
        self.dataset = _Dataset()
        self.datasets = {"motion": self.dataset, "empty": _EmptyDataset()}
        self.read_calls = 0

    def validate_read(self, source: str, read: MotionReadCfg) -> None:
        del source, read

    def source(self, source: str) -> _Dataset:
        return self.datasets[source]


def _sampler(library: _Library, cfg: MotionSamplingCfg, *, episodes: tuple[int, ...] | None = None) -> MotionSampler:
    return MotionSampler(
        library,
        ("motion",),
        cfg,
        MotionReadCfg({"state": (0.0,)}),
        episodes=None if episodes is None else {"motion": episodes},
    )


def test_split_sampling_exposes_catalog_order_without_decoding() -> None:
    library = _Library()
    sampler = _sampler(library, MotionSamplingCfg(seed=3), episodes=(300, 100))

    np.testing.assert_array_equal(sampler.sampling_episode_ids["motion"], [300, 100])
    source_ids, episode_ids = sampler.sample_episode_ids(12)
    assert source_ids.tolist() == [0] * 12
    assert set(episode_ids.tolist()) <= {100, 300}
    times = sampler.sample_start_times(source_ids, episode_ids)
    assert times.shape == (12,)
    assert np.all((times >= 0.0) & (times < 0.8))
    assert library.read_calls == 0


def test_episode_base_and_uniform_ratio_keep_zero_window_episodes_ineligible() -> None:
    library = _Library()
    # The first two episodes cannot hold the requested complete window.
    read = MotionReadCfg({"state": (-0.2, 0.2)}, boundary="error")
    sampler = MotionSampler(
        library,
        ("motion",),
        MotionSamplingCfg(seed=5, episode_base="uniform", episode_uniform_ratio=1.0),
        read,
    )
    source_ids, episode_ids = sampler.sample_episode_ids(128)
    assert source_ids.tolist() == [0] * 128
    assert episode_ids.tolist() == [300] * 128


def test_episode_uniform_mixture_skips_sources_without_eligible_windows() -> None:
    library = _Library()
    sampler = MotionSampler(
        library,
        ("empty", "motion"),
        MotionSamplingCfg(seed=9, episode_uniform_ratio=0.5),
        MotionReadCfg({"state": (0.0,)}),
    )
    source_ids, episode_ids = sampler.sample_episode_ids(128)
    assert source_ids.tolist() == [1] * 128
    assert set(episode_ids.tolist()) <= {100, 200, 300}


def test_adaptive_split_times_stay_inside_selected_bins_and_preserve_duplicates() -> None:
    library = _Library()
    sampler = _sampler(
        library,
        MotionSamplingCfg(mode="adaptive", seed=7, bin_duration_s=0.2, uniform_ratio=0.0),
    )
    bounds = sampler.sampling_bins["motion"][200][1]
    source_ids = np.zeros(6, dtype=np.int64)
    episode_ids = np.full(6, 200, dtype=np.int64)
    sampler.update_weights(bin_weights={"motion": {200: np.array([0.0, 1.0])}})
    times = sampler.sample_start_times(source_ids, episode_ids)
    frames = np.rint(times * 10.0).astype(np.int64)
    assert np.all((frames >= bounds[0]) & (frames < bounds[1]))


def test_split_and_bundled_sampling_share_state_and_traversal_rejects_split() -> None:
    cfg = MotionSamplingCfg(seed=11, mode="adaptive", bin_duration_s=0.2, uniform_ratio=0.25)
    split = _sampler(_Library(), cfg)
    bundled = _sampler(_Library(), cfg)
    split_source, split_episodes = split.sample_episode_ids(4)
    split_times = split.sample_start_times(split_source, split_episodes)
    expected = bundled.sample(4)
    for actual, reference in zip((split_source, split_episodes, split_times), expected, strict=True):
        np.testing.assert_array_equal(actual, reference)

    traversal = _sampler(_Library(), MotionSamplingCfg(seed=11, mode="sequential"))
    with pytest.raises(ValueError, match="split"):
        traversal.sample_episode_ids(1)
