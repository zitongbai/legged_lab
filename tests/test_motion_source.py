"""Tests for the dataset-independent motion source contract."""

import numpy as np
import pytest

from legged_lab.motion_lib.preprocessing.motion import G1_ROBOT_SPEC, MotionEpisode
from legged_lab.motion_lib.preprocessing.sources.base import MotionRecord, MotionSource


def _make_motion(*, motion_id: str = "motion", joint_names=G1_ROBOT_SPEC.joint_names) -> MotionEpisode:
    num_frames = 2
    zeros_3 = np.zeros((num_frames, 3), dtype=np.float32)
    root_quaternion = np.zeros((num_frames, 4), dtype=np.float32)
    root_quaternion[:, 3] = 1.0
    joint_values = np.zeros((num_frames, len(joint_names)), dtype=np.float32)
    return MotionEpisode(
        id=motion_id,
        fps=30.0,
        joint_names=joint_names,
        root_link_position_w=zeros_3.copy(),
        root_link_quaternion_w=root_quaternion,
        root_link_linear_velocity_w=zeros_3.copy(),
        root_link_angular_velocity_w=zeros_3.copy(),
        joint_position=joint_values.copy(),
        joint_velocity=joint_values.copy(),
    )


class _TestSource(MotionSource):
    def __init__(self, motion: object):
        self.motion = motion
        super().__init__("g1", (MotionRecord(id="motion", source="motion.csv"),))

    @property
    def fps(self) -> float:
        return 30.0

    def _load_motion(self, record: MotionRecord) -> MotionEpisode:
        return self.motion  # type: ignore[return-value]


def test_load_motion_supports_index_and_stable_id() -> None:
    motion = _make_motion()
    source = _TestSource(motion)

    assert source[0] is motion
    assert source.load_motion("motion") is motion
    assert len(source) == 1
    assert source.robot is G1_ROBOT_SPEC
    assert source.fps == motion.fps
    assert source.motion_ids == ("motion",)
    assert source.records == (MotionRecord(id="motion", source="motion.csv"),)


def test_iteration_is_lazy_and_uses_record_order() -> None:
    class _MultiSource(MotionSource):
        def __init__(self):
            super().__init__(
                "g1",
                (
                    MotionRecord(id="other", source="other.csv"),
                    MotionRecord(id="motion", source="motion.csv"),
                ),
            )

        @property
        def fps(self) -> float:
            return 30.0

        def _load_motion(self, record: MotionRecord) -> MotionEpisode:
            return _make_motion(motion_id=record.id)

    source = _MultiSource()

    assert tuple(motion.id for motion in source) == ("other", "motion")
    assert tuple(motion.id for motion in source.iter_motions(("motion", 0))) == ("motion", "other")


def test_motion_ids_must_be_unique() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        MotionSource.__init__(
            _TestSource.__new__(_TestSource),
            "g1",
            (
                MotionRecord(id="motion", source="first/motion.csv"),
                MotionRecord(id="motion", source="second/motion.csv"),
            ),
        )


def test_source_requires_sampling_frequency() -> None:
    class _MissingFpsSource(MotionSource):
        def _load_motion(self, record: MotionRecord) -> MotionEpisode:
            return _make_motion(motion_id=record.id)

    with pytest.raises(TypeError, match="abstract.*fps"):
        _MissingFpsSource("g1", (MotionRecord(id="motion", source="motion.csv"),))


def test_source_rejects_noncanonical_output() -> None:
    source = _TestSource(object())

    with pytest.raises(TypeError, match="must return MotionEpisode"):
        source[0]


def test_source_rejects_noncanonical_joint_order() -> None:
    source = _TestSource(_make_motion(joint_names=tuple(reversed(G1_ROBOT_SPEC.joint_names))))

    with pytest.raises(ValueError, match="robot order"):
        source[0]


def test_load_motion_rejects_invalid_keys() -> None:
    source = _TestSource(_make_motion())

    with pytest.raises(IndexError, match="out of range"):
        source[1]
    with pytest.raises(KeyError, match="not present"):
        source.load_motion("missing")
    with pytest.raises(TypeError, match="integer index or string ID"):
        source.load_motion(True)
