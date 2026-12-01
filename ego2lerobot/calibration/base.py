"""Episode-level calibration interface, independent of container and writer."""
from abc import ABC, abstractmethod
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class CameraBinding:
    physical_camera: str
    shape: tuple[int, int, int]


@dataclass(frozen=True)
class EpisodeContext:
    input_path: Path
    metadata: Mapping[str, Any]
    cameras: Mapping[str, CameraBinding]
    episode_index: int = 0


@dataclass
class EpisodeCalibration:
    cameras: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.cameras, allow_nan=False))


class CalibrationAdapter(ABC):
    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any]) -> 'CalibrationAdapter':
        """Validate a calibration configuration without reading source data."""

    def validate_bindings(self, cameras: Mapping[str, CameraBinding]) -> None:
        """Optional configuration-time validation against exported images."""

    @abstractmethod
    def resolve(self, context: EpisodeContext) -> EpisodeCalibration:
        """Resolve static calibration once for an episode, before frame writing."""
