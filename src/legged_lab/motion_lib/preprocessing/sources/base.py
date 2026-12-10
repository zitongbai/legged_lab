"""Base interface for source-specific motion adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import final

from ..motion import MotionEpisode, RobotSpec, get_robot_spec

type MotionLocator = str | Path | int


@dataclass(frozen=True)
class MotionRecord:
    """Stable canonical ID and source-specific locator for one motion."""

    id: str
    source: MotionLocator

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("motion record ID must be a non-empty string")
        if (
            not isinstance(self.source, (str, Path, int))
            or isinstance(self.source, bool)
            or (isinstance(self.source, str) and not self.source)
        ):
            raise ValueError("motion record source must be a non-empty string, Path, or integer")


class MotionSource(ABC):
    """Expose a native motion dataset as lazily converted canonical episodes.

    Subclasses own native file discovery and parsing. The public boundary of
    this class is always MotionEpisode; source-specific conventions must not
    leak beyond _load_motion.
    """

    def __init__(self, robot_name: str, records: Sequence[MotionRecord]):
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise TypeError("records must be a sequence of MotionRecord objects")
        normalized_records = tuple(records)
        if not normalized_records:
            raise ValueError("records must be non-empty")
        if any(not isinstance(record, MotionRecord) for record in normalized_records):
            raise TypeError("records must contain MotionRecord objects")

        index_by_id: dict[str, int] = {}
        for index, record in enumerate(normalized_records):
            if record.id in index_by_id:
                raise ValueError(f"motion record IDs must be unique, got {record.id!r}")
            index_by_id[record.id] = index

        self._robot = get_robot_spec(robot_name)
        self._records = normalized_records
        self._index_by_id = index_by_id
        self._motion_ids = tuple(record.id for record in normalized_records)

    def __len__(self) -> int:
        return len(self._records)

    @final
    def __getitem__(self, index: int) -> MotionEpisode:
        return self.load_motion(index)

    @final
    def __iter__(self) -> Iterator[MotionEpisode]:
        return self.iter_motions()

    @property
    def robot(self) -> RobotSpec:
        """Canonical robot contract produced by this source."""
        return self._robot

    @property
    @abstractmethod
    def fps(self) -> float:
        """Common motion sampling frequency [Hz], available without loading frames."""

    @property
    def records(self) -> tuple[MotionRecord, ...]:
        """Source records in deterministic order."""
        return self._records

    @property
    def motion_ids(self) -> tuple[str, ...]:
        """Stable motion IDs in deterministic order."""
        return self._motion_ids

    @final
    def load_motion(self, key: int | str) -> MotionEpisode:
        """Load one native motion and convert it to the canonical contract."""
        record = self._resolve_record(key)
        motion = self._load_motion(record)
        self._validate_motion(motion, expected_id=record.id)
        return motion

    @final
    def iter_motions(self, keys: Iterable[int | str] | None = None) -> Iterator[MotionEpisode]:
        """Lazily convert all motions or a selected ordered subset."""
        selected_keys: Iterable[int | str] = range(len(self)) if keys is None else keys
        for key in selected_keys:
            yield self.load_motion(key)

    @abstractmethod
    def _load_motion(self, record: MotionRecord) -> MotionEpisode:
        """Parse one native record and return a canonical motion episode."""

    def _resolve_record(self, key: int | str) -> MotionRecord:
        if isinstance(key, bool) or not isinstance(key, (int, str)):
            raise TypeError("motion key must be an integer index or string ID")
        if isinstance(key, int):
            try:
                return self._records[key]
            except IndexError:
                raise IndexError(f"motion index is out of range: {key}") from None
        try:
            return self._records[self._index_by_id[key]]
        except KeyError:
            raise KeyError(f"motion ID is not present: {key!r}") from None

    def _validate_motion(self, motion: MotionEpisode, *, expected_id: str) -> None:
        if not isinstance(motion, MotionEpisode):
            raise TypeError(f"{type(self).__name__} must return MotionEpisode, got {type(motion).__name__}")
        if motion.id != expected_id:
            raise ValueError(f"motion ID must match the configured ID {expected_id!r}, got {motion.id!r}")
        if motion.joint_names != self._robot.joint_names:
            raise ValueError(
                f"motion joints must match the {self._robot.name!r} robot order: "
                f"expected {self._robot.joint_names}, got {motion.joint_names}"
            )
