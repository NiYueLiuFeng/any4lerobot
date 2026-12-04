"""Pipeline configuration: one YAML file describes reading, mapping and output.

Example::

    version: 1
    repo_id: ego/ego_demo
    output_root: /data/lerobot/ego_demo
    fps: 30
    robot_type: ego

    task:
      source: attrs.instruction
      default: ego manipulation

    features:
      observation.state:
        dtype: float32
        shape: [7]
        source: proprio.qpos
      action:
        dtype: float32
        shape: [7]
        source: proprio.cmd

    reader:
      type: h5
      arrays:
        proprio.qpos: /observations/qpos
        proprio.cmd: /action

    writer:
      use_videos: true
      image_writer_threads: 4

The file is reloaded inside every worker, so it only needs to live on a
filesystem visible to all nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .mapping.config import MappingConfig
from .readers import EpisodeReader, make_reader

_PIPELINE_KEYS = {
    "version",
    "fps",
    "robot_type",
    "task",
    "features",
    "reader",
    "repo_id",
    "output_root",
    "writer",
    "aggregate",
    "calibration",
    "episode_metadata",
}

#: ``episode_metadata`` values are written as-is.  Camera intrinsics and
#: extrinsics must go through the ``calibration`` section instead, which owns
#: the standard ``calibration`` column layout.
_EPISODE_METADATA_FORMATS = {"raw"}

#: Episode metadata keys reserved for camera calibration.  Keeping these out of
#: ``episode_metadata`` prevents duplicate ``camera_intrinsics/*`` columns.
_CALIBRATION_KEY_PREFIXES = ("camera_intrinsics/", "camera_extrinsics/")

#: Columns LeRobot owns in ``meta/episodes/*.parquet``.  Writing them from a
#: config would corrupt the episode bookkeeping.
_EPISODE_METADATA_RESERVED = {
    "episode_index",
    "tasks",
    "length",
    "dataset_from_index",
    "dataset_to_index",
}


def _episode_metadata_section(value: Any) -> dict[str, dict[str, Any]]:
    """Validate the optional ``episode_metadata`` section."""

    section = _optional_mapping(value, "episode_metadata")
    allowed = {"source", "format", "value"}
    for key, spec in section.items():
        if not isinstance(key, str) or not key.strip():
            raise PipelineConfigError("episode_metadata keys must be non-empty strings")
        if key in _EPISODE_METADATA_RESERVED or key.startswith(
            ("meta/", "stats/", "data/", "videos/")
        ):
            raise PipelineConfigError(
                f"episode_metadata key {key!r} is reserved by LeRobot"
            )
        if key.startswith(_CALIBRATION_KEY_PREFIXES):
            raise PipelineConfigError(
                f"episode_metadata key {key!r} is not allowed; write camera "
                "calibration through the 'calibration' section"
            )
        if not isinstance(spec, dict):
            raise PipelineConfigError(f"episode_metadata.{key} must be a mapping")
        unknown = set(spec) - allowed
        if unknown:
            raise PipelineConfigError(
                f"unknown episode_metadata keys for {key}: {sorted(unknown)}"
            )
        source = spec.get("source")
        if source is not None and (not isinstance(source, str) or not source.strip()):
            raise PipelineConfigError(f"episode_metadata.{key}.source must be a path")
        if source is None and "value" not in spec:
            raise PipelineConfigError(
                f"episode_metadata.{key} needs 'source' or 'value'"
            )
        fmt = spec.get("format", "raw")
        if fmt not in _EPISODE_METADATA_FORMATS:
            raise PipelineConfigError(
                f"episode_metadata.{key}.format must be one of "
                f"{sorted(_EPISODE_METADATA_FORMATS)}"
            )
    return {str(key): dict(spec) for key, spec in section.items()}


class PipelineConfigError(ValueError):
    """Raised when a pipeline configuration file is invalid."""


def _optional_mapping(value: Any, name: str) -> dict[str, Any]:
    """Return a shallow copy of an optional config section."""

    value = value or {}
    if not isinstance(value, dict):
        raise PipelineConfigError(f"{name} must be a mapping")
    return dict(value)


@dataclass(frozen=True)
class PipelineConfig:
    mapping: MappingConfig
    reader: EpisodeReader
    repo_id: str
    output_root: Path
    writer: dict[str, Any] = field(default_factory=dict)
    aggregate: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    episode_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    source_path: Path | None = None

    # ------------------------------------------------------------------ load

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PipelineConfigError(f"cannot read config {path}: {exc}") from exc

        if path.suffix.lower() == ".json":
            import json

            payload = json.loads(text)
        else:
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover - depends on env
                raise PipelineConfigError("PyYAML is required for YAML configs") from exc
            payload = yaml.safe_load(text)

        if not isinstance(payload, dict):
            raise PipelineConfigError(f"config must contain a mapping at the top level: {path}")
        return cls.from_dict(payload, source_path=path)

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any], *, source_path: Path | None = None
    ) -> "PipelineConfig":
        unknown = set(payload) - _PIPELINE_KEYS
        if unknown:
            raise PipelineConfigError(f"unknown top-level keys: {sorted(unknown)}")

        repo_id = payload.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise PipelineConfigError("repo_id must be a non-empty string")

        output_root = payload.get("output_root", "./lerobot_output")
        if not isinstance(output_root, str) or not output_root.strip():
            raise PipelineConfigError("output_root must be a non-empty string")

        mapping_payload = {
            key: payload[key]
            for key in ("version", "fps", "robot_type", "task", "features")
            if key in payload
        }
        try:
            mapping = MappingConfig.from_dict(mapping_payload)
        except Exception as exc:
            raise PipelineConfigError(f"invalid mapping: {exc}") from exc

        try:
            reader = make_reader(payload.get("reader"))
        except Exception as exc:
            raise PipelineConfigError(f"invalid reader: {exc}") from exc

        writer = _optional_mapping(payload.get("writer"), "writer")
        aggregate = _optional_mapping(payload.get("aggregate"), "aggregate")
        episode_metadata = _episode_metadata_section(payload.get("episode_metadata"))
        calibration = _optional_mapping(payload.get("calibration"), "calibration")
        try:
            from .calibration import make_calibration, camera_bindings
            if payload.get('calibration') is not None and not isinstance(payload['calibration'], Mapping):
                raise ValueError('calibration must be a mapping')
            adapter = make_calibration(calibration)
            if adapter is not None:
                camera_bindings(mapping, reader, adapter)
        except (ValueError, TypeError, KeyError) as exc:
            raise PipelineConfigError(f'invalid calibration: {exc}') from exc
        unknown_aggregate = set(aggregate) - {"repo_id", "output_root"}
        if unknown_aggregate:
            raise PipelineConfigError(f"unknown aggregate keys: {sorted(unknown_aggregate)}")

        # LeRobot writes dtype "video" features as MP4 only in video mode.
        # Without this check the mismatch surfaces much later, inside
        # LeRobotDataset.create() after the reader is already running.
        video_features = sorted(
            name for name, spec in mapping.features.items() if spec.dtype == "video"
        )
        if video_features and not writer.get("use_videos", True):
            raise PipelineConfigError(
                "writer.use_videos is false but features use dtype 'video': "
                f"{video_features}; set writer.use_videos: true to store them as "
                "MP4 (LeRobot v3), or change them to dtype 'image' for PNG frames"
            )

        pipeline = cls(
            mapping=mapping,
            reader=reader,
            repo_id=repo_id.strip(),
            output_root=Path(output_root).expanduser(),
            writer=writer,
            aggregate=aggregate,
            calibration=calibration,
            episode_metadata=episode_metadata,
            source_path=source_path,
        )
        # Validate the writer section at load time rather than on the first
        # task, where a typo would only surface after discovery/queueing.
        pipeline.writer_kwargs()
        pipeline.encoder_options()
        return pipeline

    # ------------------------------------------------------------------- use

    @property
    def fps(self) -> int:
        return self.mapping.fps

    @property
    def aggregate_repo_id(self) -> str:
        return str(self.aggregate.get("repo_id") or f"{self.repo_id}-aggregated")

    @property
    def aggregate_output_root(self) -> Path:
        value = self.aggregate.get("output_root")
        return Path(value).expanduser() if value else self.output_root.parent / (
            self.output_root.name + "_aggregated"
        )

    #: Writer keys that tune the video encoder rather than being forwarded to
    #: ``LeRobotDataset.create``.  The worker applies them to the streaming
    #: encoder after the dataset is created.
    ENCODER_KEYS = ("crf", "preset", "gop")

    def writer_kwargs(self) -> dict[str, Any]:
        """Keyword arguments forwarded to ``LeRobotDataset.create``."""

        allowed = {
            "use_videos",
            "tolerance_s",
            "image_writer_processes",
            "image_writer_threads",
            "video_backend",
            "batch_encoding_size",
            "vcodec",
            "metadata_buffer_size",
            "streaming_encoding",
            "encoder_queue_maxsize",
            "encoder_threads",
        } | set(self.ENCODER_KEYS) | {"h264_stream_copy"}
        unknown = set(self.writer) - allowed
        if unknown:
            raise PipelineConfigError(f"unknown writer keys: {sorted(unknown)}")
        copy_h264 = self.writer.get("h264_stream_copy", False)
        if not isinstance(copy_h264, bool):
            raise PipelineConfigError("writer.h264_stream_copy must be a boolean")
        if copy_h264 and (
            self.reader.kind != "ego_humanego"
            or self.writer.get("vcodec") != "h264"
            or not self.writer.get("streaming_encoding", False)
        ):
            raise PipelineConfigError(
                "writer.h264_stream_copy requires the ego_humanego reader, "
                "writer.vcodec: h264 and writer.streaming_encoding: true"
            )
        return {
            key: value
            for key, value in self.writer.items()
            if key not in self.ENCODER_KEYS and key != "h264_stream_copy"
        }

    def encoder_options(self) -> dict[str, Any]:
        """Video-encoder tuning (``crf``/``preset``/``gop``) applied after create.

        LeRobot's ``LeRobotDataset.create`` does not expose these options in
        every release, so they travel separately.  ``crf`` is a integer quality
        level (lower is better/larger); ``preset`` is the codec's speed/quality
        preset name (``ultrafast`` .. ``placebo`` for libx264/libx265);
        ``gop`` is the keyframe interval in frames (LeRobot defaults to 2,
        which makes every other frame a keyframe and inflates the file).
        """

        options = {
            key: self.writer[key] for key in self.ENCODER_KEYS if key in self.writer
        }
        if "crf" in options:
            value = options["crf"]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 63:
                raise PipelineConfigError(
                    f"writer.crf must be an integer in [0, 63], got {value!r}"
                )
        if "preset" in options:
            value = options["preset"]
            if not isinstance(value, str) or not value:
                raise PipelineConfigError(
                    f"writer.preset must be a non-empty string, got {value!r}"
                )
            options["preset"] = value.strip().lower()
        if "gop" in options:
            value = options["gop"]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 1000:
                raise PipelineConfigError(
                    f"writer.gop must be an integer in [1, 1000], got {value!r}"
                )
        if options and not self.writer.get("streaming_encoding", False):
            raise PipelineConfigError(
                "writer.crf/writer.preset/writer.gop require "
                "writer.streaming_encoding: true"
            )
        return options

    def describe(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path) if self.source_path else None,
            "repo_id": self.repo_id,
            "output_root": str(self.output_root),
            "fps": self.mapping.fps,
            "robot_type": self.mapping.robot_type,
            "features": sorted(self.mapping.features),
            "reader": self.reader.describe(),
            "writer": self.writer_kwargs(),
            "encoder": self.encoder_options(),
            "calibration": dict(self.calibration),
            "episode_metadata": sorted(self.episode_metadata),
            "aggregate": {
                "repo_id": self.aggregate_repo_id,
                "output_root": str(self.aggregate_output_root),
            },
        }


__all__ = ["PipelineConfig", "PipelineConfigError"]
