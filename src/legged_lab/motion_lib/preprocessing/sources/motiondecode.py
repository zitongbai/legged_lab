"""Source adapter for the MotionDecode Unitree G1 CSV representation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Self

import numpy as np
import yaml

from legged_lab.paths import DATASETS_DIR, REPO_ROOT

from ..conversion import convert_motion_episode
from ..motion import MotionEpisode
from .base import MotionRecord, MotionSource

_ROOT_COLUMNS = (
    "root_pos_x(m)",
    "root_pos_y(m)",
    "root_pos_z(m)",
    "root_rot_w",
    "root_rot_x",
    "root_rot_y",
    "root_rot_z",
)


@dataclass(frozen=True)
class MotionDecodeDatasetConfig:
    """Native MotionDecode source contract for one robot."""

    root: str | Path
    robot: str
    joint_names: tuple[str, ...]
    fps: float
    motions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.root, (str, Path)):
            raise TypeError("root must be a string or Path")
        if isinstance(self.root, str) and not self.root.strip():
            raise ValueError("root must be non-empty")
        if not isinstance(self.robot, str) or not self.robot:
            raise ValueError("robot must be a non-empty string")
        if not isinstance(self.joint_names, tuple):
            raise TypeError("joint_names must be a tuple")
        if not self.joint_names or any(not isinstance(name, str) or not name for name in self.joint_names):
            raise ValueError("joint_names must contain non-empty strings")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("joint_names must contain unique names")
        if isinstance(self.fps, bool) or not isinstance(self.fps, Real) or not np.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"fps must be a positive finite number, got {self.fps!r}")
        if not isinstance(self.motions, tuple):
            raise TypeError("motions must be a tuple")
        if not self.motions or any(not isinstance(pattern, str) or not pattern for pattern in self.motions):
            raise ValueError("motions must contain non-empty paths or regular expressions")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Parse a YAML file; relative paths are anchored at ``REPO_ROOT``."""
        config_path = Path(path).expanduser()
        if not config_path.is_absolute():
            config_path = REPO_ROOT / config_path
        config_path = config_path.resolve()
        with config_path.open(encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        if not isinstance(values, Mapping):
            raise TypeError(f"{config_path} must contain a YAML mapping")

        expected_fields = {"root", "robot", "joint_names", "fps", "motions"}
        missing = sorted(expected_fields - set(values))
        unknown = sorted(set(values) - expected_fields)
        if missing:
            raise ValueError(f"{config_path} is missing fields: {missing}")
        if unknown:
            raise ValueError(f"{config_path} has unknown fields: {unknown}")
        joint_names = values["joint_names"]
        motions = values["motions"]
        if not isinstance(joint_names, list):
            raise TypeError(f"joint_names in {config_path} must be a YAML sequence")
        if not isinstance(motions, list):
            raise TypeError(f"motions in {config_path} must be a YAML sequence of paths or regular expressions")
        return cls(
            root=values["root"],
            robot=values["robot"],
            joint_names=tuple(joint_names),
            fps=values["fps"],
            motions=tuple(motions),
        )


class MotionDecodeMotionSource(MotionSource):
    """Convert MotionDecode CSV motions to canonical MotionEpisode objects."""

    def __init__(self, config: MotionDecodeDatasetConfig):
        if not isinstance(config, MotionDecodeDatasetConfig):
            raise TypeError(f"config must be MotionDecodeDatasetConfig, got {type(config).__name__}")
        self._config = config

        root_path = Path(config.root).expanduser()
        if not root_path.is_absolute():
            root_path = DATASETS_DIR / root_path
        self._root = root_path.resolve()
        self._samples_root = self._root / "samples"
        if not self._root.is_dir():
            raise FileNotFoundError(f"MotionDecode dataset root does not exist: {self._root}")
        if not self._samples_root.is_dir():
            raise FileNotFoundError(f"MotionDecode samples directory does not exist: {self._samples_root}")
        sources = self._resolve_motion_sources(config.motions)
        records = tuple(
            MotionRecord(
                id=source.relative_to(self._root).with_suffix("").as_posix(),
                source=source,
            )
            for source in sources
        )
        super().__init__(config.robot, records)

    @property
    def config(self) -> MotionDecodeDatasetConfig:
        return self._config

    @property
    def root(self) -> Path:
        return self._root

    @property
    def source_joint_names(self) -> tuple[str, ...]:
        return self._config.joint_names

    @property
    def fps(self) -> float:
        return float(self._config.fps)

    @classmethod
    def from_parameters(
        cls,
        root: str | Path,
        *,
        robot_name: str,
        source_joint_names: tuple[str, ...],
        fps: float,
        motions: tuple[str, ...],
    ) -> Self:
        return cls(
            MotionDecodeDatasetConfig(
                root=root,
                robot=robot_name,
                joint_names=source_joint_names,
                fps=fps,
                motions=motions,
            )
        )

    def _load_motion(self, record: MotionRecord) -> MotionEpisode:
        source = record.source
        if isinstance(source, int):
            raise TypeError("MotionDecode motion source must be a CSV path, not an integer ID")
        source_path = self._resolve_source(source)
        expected_columns = _ROOT_COLUMNS + tuple(f"dof_{name}(rad)" for name in self.source_joint_names)
        with source_path.open(encoding="utf-8") as stream:
            header = tuple(item.strip() for item in stream.readline().strip().split(","))
        if header != expected_columns:
            raise ValueError(f"unexpected MotionDecode CSV header in {source_path}")

        values = np.loadtxt(source_path, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
        if values.shape[1] != len(expected_columns):
            raise ValueError(
                f"MotionDecode CSV must contain {len(expected_columns)} columns, got {values.shape[1]}: {source_path}"
            )

        return convert_motion_episode(
            motion_id=record.id,
            fps=self.fps,
            robot=self.robot,
            source_joint_names=self.source_joint_names,
            root_link_position_w=values[:, :3],
            root_link_quaternion=values[:, 3:7],
            joint_position=values[:, 7:],
            length_unit="m",
            angle_unit="rad",
            quaternion_order="wxyz",
        )

    def _resolve_motion_sources(self, patterns: tuple[str, ...]) -> tuple[Path, ...]:
        selected: list[Path] = []
        selected_set: set[Path] = set()
        regex_candidates: tuple[Path, ...] | None = None
        for expression in patterns:
            exact_path = (self._root / expression).resolve()
            if exact_path.is_file():
                matches = (self._resolve_source(exact_path),)
            else:
                try:
                    pattern = re.compile(expression)
                except re.error as error:
                    raise ValueError(
                        f"invalid MotionDecode motion regular expression {expression!r}: {error}"
                    ) from error
                if regex_candidates is None:
                    regex_candidates = tuple(
                        sorted(path.resolve() for path in self._samples_root.rglob("*.csv") if path.is_file())
                    )
                matches = tuple(
                    path for path in regex_candidates if pattern.fullmatch(path.relative_to(self._root).as_posix())
                )
                if not matches:
                    raise FileNotFoundError(
                        f"MotionDecode motion pattern {expression!r} did not match a CSV path relative to {self._root}"
                    )
            for path in matches:
                if path not in selected_set:
                    selected.append(path)
                    selected_set.add(path)
        return tuple(selected)

    def _resolve_source(self, source: str | Path) -> Path:
        source_path = Path(source).expanduser()
        if not source_path.is_absolute():
            source_path = self._root / source_path
        source_path = source_path.resolve()
        if not source_path.is_relative_to(self._samples_root):
            raise ValueError(f"MotionDecode source must be inside {self._samples_root}: {source_path}")
        if source_path.suffix.lower() != ".csv":
            raise ValueError(f"MotionDecode source must be a CSV file: {source_path}")
        if not source_path.is_file():
            raise FileNotFoundError(f"MotionDecode motion does not exist: {source_path}")
        return source_path
