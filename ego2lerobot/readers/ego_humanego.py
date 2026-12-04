"""Gen-HumanEgo MCAP reader (protobuf topics + H.264 video).

One ``.mcap`` file is one demonstration episode.  The container stores
Foxglove protobuf messages: six H.264 camera streams, camera calibration,
hand tracking, device pose, depth (PredZ + zstd) and 200 Hz IMU.

Config::

    reader:
      type: ego_humanego
      topic_prefix: /robot0
      cameras:                       # mapping-layer source -> physical camera
        cameras.head_left_3: camera0
        cameras.head_left_2: camera1
        cameras.head_left: camera2
        cameras.head_right: camera3
        cameras.head_right_2: camera4
        cameras.head_right_3: camera5
      reference_camera: camera2      # defines the output timeline
      hands: [left, right]
      include_keypoints: true
      include_device_pose: true
      include_depth: true
      include_imu: true
      trim_invalid: true
      invalid_source: frame_validity # frame_validity | time_range | hand | none
      drop_invalid_hands: true
      start: 0
      stop: null
      stride: 1
      max_gap_s: 0.05
      max_decode_failures: 30

Frames are emitted on the reference camera timeline.  Every other stream is
matched by nearest timestamp within ``max_gap_s``; a frame missing any required
stream is dropped and counted.  ``start``/``stop``/``stride`` are positional and
apply to reference frames that pass the time-range window, before per-frame
validity filtering.

``trim_invalid`` keeps only the longest ``time_range_validity`` valid range and
drops frames rejected by ``invalid_source`` (frame validity or hand validity).
With ``trim_invalid: false`` every frame is emitted and ``record["valid"]``
reports the combined flag.

Depth and IMU are not LeRobot features.  ``write_auxiliary`` (called by the
worker after ``finalize``) writes them to ``depth/`` and ``imu/`` directories at
the dataset root, alongside ``data/`` and ``videos/``.  Depth payloads are
stored as published (PredZ + zstd) and decoded on read with
``decode_depth_frame``; ``depth/_meta.json`` records ``"storage"``.
"""

from __future__ import annotations

import bisect
import re
import statistics
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from .base import EpisodeReader

_CAMERA_ID = re.compile(r"^camera\d+$")

#: Topic suffix for each per-episode stream.
_COMPRESSED = "sensor/{camera}/compressed"
_CAMERA_INFO = "sensor/{camera}/camera_info"
_DEPTH = "sensor/{camera}/depth"
_DEPTH_INFO = "sensor/{camera}/depth_info"
_HAND = "handtracking/{side}"
_DEVICE_POSE = "vio/eef_pose"
_ANNOTATION = "annotation_v2"
_TIME_RANGE = "time_range_validity"
_FRAME_VALIDITY = "frame_validity"
_IMU = "sensor/imu"

_INVALID_SOURCES = {"frame_validity", "time_range", "hand", "none"}


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class EgoHumanEgoReader(EpisodeReader):
    """Read one Gen-HumanEgo MCAP file as a stream of frames."""

    kind = "ego_humanego"

    def __init__(
        self,
        *,
        topic_prefix: str = "/robot0",
        cameras: Mapping[str, str],
        reference_camera: str = "camera2",
        hands: list[str] | tuple[str, ...] = ("left", "right"),
        include_keypoints: bool = True,
        include_device_pose: bool = True,
        include_depth: bool = True,
        include_imu: bool = True,
        trim_invalid: bool = True,
        invalid_source: str = "frame_validity",
        drop_invalid_hands: bool = True,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        max_gap_s: float = 0.05,
        max_decode_failures: int = 30,
        depth_camera: str | None = None,
    ):
        if not isinstance(topic_prefix, str) or not topic_prefix.startswith("/"):
            raise ValueError("reader.topic_prefix must start with '/'")
        self.topic_prefix = topic_prefix.rstrip("/")
        self.cameras = _parse_cameras(cameras)
        if reference_camera not in set(self.cameras.values()):
            raise ValueError(
                "reader.reference_camera must be one of the configured cameras: "
                f"{sorted(set(self.cameras.values()))}"
            )
        self.reference_camera = reference_camera
        self.hands = _parse_hands(hands)
        self.include_keypoints = bool(include_keypoints)
        self.include_device_pose = bool(include_device_pose)
        self.include_depth = bool(include_depth)
        self.include_imu = bool(include_imu)
        self.trim_invalid = bool(trim_invalid)
        if invalid_source not in _INVALID_SOURCES:
            raise ValueError(f"reader.invalid_source must be one of {sorted(_INVALID_SOURCES)}")
        self.invalid_source = invalid_source
        self.drop_invalid_hands = bool(drop_invalid_hands)
        if start < 0:
            raise ValueError("reader.start must be >= 0")
        if stop is not None and stop <= start:
            raise ValueError("reader.stop must be greater than reader.start")
        if stride < 1:
            raise ValueError("reader.stride must be >= 1")
        if not 0 < max_gap_s <= 1:
            raise ValueError("reader.max_gap_s must be in (0, 1]")
        if max_decode_failures < 1:
            raise ValueError("reader.max_decode_failures must be >= 1")
        self.start = int(start)
        self.stop = None if stop is None else int(stop)
        self.stride = int(stride)
        self.max_gap_s = float(max_gap_s)
        self.gap_ns = int(round(self.max_gap_s * 1e9))
        self.max_decode_failures = int(max_decode_failures)
        if depth_camera is None:
            # The reference camera carries depth in every export seen so far.
            depth_camera = reference_camera
        if not _CAMERA_ID.match(depth_camera):
            raise ValueError("reader.depth_camera must look like camera<N>")
        self.depth_camera = depth_camera

        # One-entry caches: worker calls metadata -> frames -> auxiliary for the
        # same path back to back, so a single slot is enough and memory stays flat.
        self._cached_path: str | None = None
        self._cached_context: dict[str, Any] | None = None
        self._last_emitted: tuple[str, list[int], list[int]] | None = None
        self._discovery_part_rejected = 0
        self._discovery_non_mcap = 0

    # --------------------------------------------------------------- contract

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EgoHumanEgoReader":
        allowed = {
            "type",
            "topic_prefix",
            "cameras",
            "reference_camera",
            "hands",
            "include_keypoints",
            "include_device_pose",
            "include_depth",
            "include_imu",
            "trim_invalid",
            "invalid_source",
            "drop_invalid_hands",
            "start",
            "stop",
            "stride",
            "max_gap_s",
            "max_decode_failures",
            "depth_camera",
        }
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"unknown ego_humanego reader keys: {sorted(unknown)}")
        return cls(
            topic_prefix=str(config.get("topic_prefix", "/robot0")),
            cameras=config.get("cameras") or {},
            reference_camera=str(config.get("reference_camera", "camera2")),
            hands=config.get("hands") or ("left", "right"),
            include_keypoints=bool(config.get("include_keypoints", True)),
            include_device_pose=bool(config.get("include_device_pose", True)),
            include_depth=bool(config.get("include_depth", True)),
            include_imu=bool(config.get("include_imu", True)),
            trim_invalid=bool(config.get("trim_invalid", True)),
            invalid_source=str(config.get("invalid_source", "frame_validity")),
            drop_invalid_hands=bool(config.get("drop_invalid_hands", True)),
            start=int(config.get("start", 0)),
            stop=None if config.get("stop") is None else int(config["stop"]),
            stride=int(config.get("stride", 1)),
            max_gap_s=float(config.get("max_gap_s", 0.05)),
            max_decode_failures=int(config.get("max_decode_failures", 30)),
            depth_camera=config.get("depth_camera"),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "topic_prefix": self.topic_prefix,
            "cameras": dict(self.cameras),
            "reference_camera": self.reference_camera,
            "hands": list(self.hands),
            "include_keypoints": self.include_keypoints,
            "include_device_pose": self.include_device_pose,
            "include_depth": self.include_depth,
            "include_imu": self.include_imu,
            "trim_invalid": self.trim_invalid,
            "invalid_source": self.invalid_source,
            "drop_invalid_hands": self.drop_invalid_hands,
            "start": self.start,
            "stop": self.stop,
            "stride": self.stride,
            "max_gap_s": self.max_gap_s,
            "max_decode_failures": self.max_decode_failures,
            "depth_camera": self.depth_camera,
        }

    def reset_discovery_stats(self) -> None:
        self._discovery_part_rejected = 0
        self._discovery_non_mcap = 0

    def discovery_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        if self._discovery_part_rejected:
            stats["part_files_rejected"] = self._discovery_part_rejected
        if self._discovery_non_mcap:
            stats["non_mcap_rejected"] = self._discovery_non_mcap
        return stats

    def accepts_input(self, path: str | Path) -> bool:
        """Accept real ``.mcap`` files; reject ``<uuid>.mcap_<start>_<end>`` shards."""
        path = Path(path)
        if path.suffix.lower() == ".mcap":
            return True
        if ".mcap_" in path.name.lower():
            self._discovery_part_rejected += 1
        else:
            self._discovery_non_mcap += 1
        return False

    def physical_camera(self, source: str) -> str:
        return self.cameras.get(source, source)

    # ------------------------------------------------------------- validation

    def validate(self, path: str | Path) -> None:
        """Check dependencies and required topics without decoding video."""
        _require_imports()
        path = Path(path)
        if path.suffix.lower() != ".mcap":
            raise ValueError(f"not an mcap file: {path}")
        topics = _channel_topics(path)
        missing = [topic for topic in self._required_topics() if topic not in topics]
        if missing:
            raise ValueError(
                f"{path}: missing required topic(s): {', '.join(missing)}"
            )
        if self.include_depth and not self._depth_camera_info_available(topics):
            raise ValueError(
                f"{path}: depth is enabled but {self._topic(_DEPTH_INFO)} is missing"
            )
        if self.include_imu and self._topic(_IMU) not in topics:
            # IMU is auxiliary and may legitimately be absent; keep it a warning.
            pass

    def _required_topics(self) -> list[str]:
        topics = [self._topic(_COMPRESSED.format(camera=camera))
                  for camera in self.cameras.values()]
        topics += [self._topic(_CAMERA_INFO.format(camera=camera))
                   for camera in self.cameras.values()]
        topics += [self._topic(_HAND.format(side=side)) for side in self.hands]
        if self.include_device_pose:
            topics.append(self._topic(_DEVICE_POSE))
        if self.trim_invalid and self.invalid_source == "frame_validity":
            topics.append(self._topic(_FRAME_VALIDITY))
        return topics

    def _depth_camera_info_available(self, topics: set[str]) -> bool:
        return self._topic(_DEPTH_INFO.format(camera=self.depth_camera)) in topics

    def _topic(self, suffix: str) -> str:
        return f"{self.topic_prefix}/{suffix}"

    # ---------------------------------------------------------------- context

    def read_episode_metadata(self, path: str | Path) -> dict[str, Any]:
        """Return calibration, annotation and validity metadata (JSON-safe)."""
        context = self._context(path)
        return {
            key: value
            for key, value in context.items()
            if key not in {"ref_times", "hand_validity_available"}
        }

    def _context(self, path: str | Path) -> dict[str, Any]:
        key = str(Path(path).expanduser().resolve())
        if self._cached_path == key and self._cached_context is not None:
            return self._cached_context
        context = self._read_context(path)
        self._cached_path = key
        self._cached_context = context
        return context

    def _read_context(self, path: str | Path) -> dict[str, Any]:
        topics = [self._topic(_CAMERA_INFO.format(camera=camera))
                  for camera in self.cameras.values()]
        topics += [self._topic(_ANNOTATION), self._topic(_TIME_RANGE)]
        if self.include_depth:
            topics.append(self._topic(_DEPTH_INFO.format(camera=self.depth_camera)))

        seen: dict[str, Any] = {}
        wanted = set(topics)
        scanned = 0
        for topic, _log_time, message in _iter_decoded(path, topics):
            if topic in wanted and topic not in seen:
                seen[topic] = message
            scanned += 1
            # All of these topics are metadata emitted at the start of the
            # recording; a bounded scan avoids walking a multi-GB file when a
            # topic is absent (the summary check in validate() names it).
            if len(seen) == len(wanted) or scanned >= 2000:
                break

        cameras = {}
        for camera in sorted(set(self.cameras.values())):
            topic = self._topic(_CAMERA_INFO.format(camera=camera))
            if topic not in seen:
                continue
            cameras[camera] = _camera_metadata(seen[topic])

        annotation = _annotation_metadata(seen.get(self._topic(_ANNOTATION)))
        ranges = _validity_metadata(seen.get(self._topic(_TIME_RANGE)))
        depth = None
        if self.include_depth:
            info_topic = self._topic(_DEPTH_INFO.format(camera=self.depth_camera))
            if info_topic in seen:
                depth = _depth_metadata(seen[info_topic], self._topic(
                    _DEPTH.format(camera=self.depth_camera)))

        ref_times = [t for t, _message in
                     _iter_raw(path, [self._topic(_COMPRESSED.format(
                         camera=self.reference_camera))])]
        fps = _estimate_fps(ref_times)

        valid_window = None
        if ranges["valid"]:
            longest = max(
                ranges["valid"],
                key=lambda item: item["end_timestamp_ns"] - item["start_timestamp_ns"],
            )
            valid_window = (longest["start_timestamp_ns"], longest["end_timestamp_ns"])

        attrs = {
            "task_description": annotation.get("description") or "",
            "task_name": annotation.get("task_name") or "",
            "task_path": annotation.get("task_path") or "",
            "video_id": annotation.get("video_id") or "",
            "annotations": annotation.get("segments") or [],
        }
        return {
            "fps": fps,
            "total_frames": len(ref_times),
            "valid_window": valid_window,
            "task_description": attrs["task_description"],
            "task_name": attrs["task_name"],
            "task_path": attrs["task_path"],
            "video_id": attrs["video_id"],
            "annotations": {
                "video_id": annotation.get("video_id"),
                "description": annotation.get("description"),
                "task_path": annotation.get("task_path"),
                "segments": annotation.get("segments") or [],
            },
            "time_ranges": ranges,
            "cameras": cameras,
            **({"depth": depth} if depth is not None else {}),
            "attrs": attrs,
            "ref_times": ref_times,
        }

    # ----------------------------------------------------------------- frames

    def iter_frames(
        self, path: str | Path, *, camera_decoder: Callable[[str], Any] | None = None
    ) -> Iterator[dict[str, Any]]:
        """Yield one record per reference-camera frame."""
        path = Path(path)
        context = self._context(path)
        attrs = dict(context["attrs"])

        ref_topic = self._topic(_COMPRESSED.format(camera=self.reference_camera))
        camera_topics = {
            self._topic(_COMPRESSED.format(camera=camera)): source
            for source, camera in self.cameras.items()
        }
        hand_topics = {
            self._topic(_HAND.format(side=side)): side for side in self.hands
        }
        pose_topic = self._topic(_DEVICE_POSE) if self.include_device_pose else None
        validity_topic = self._topic(_FRAME_VALIDITY)
        # Frame validity feeds the per-record ``valid`` flag even without
        # trimming; it only drops frames when ``trim_invalid`` is set.
        want_validity = self.invalid_source == "frame_validity"

        topics = list(camera_topics) + list(hand_topics)
        if pose_topic:
            topics.append(pose_topic)
        if want_validity:
            topics.append(validity_topic)

        decoders = {
            camera: camera_decoder(camera) if camera_decoder else _CameraDecoder()
            for camera in set(self.cameras.values())
        }
        reference_source = self._source_for_camera(self.reference_camera)
        buffers = {
            source: _NearestBuffer()
            for source in self.cameras if source != reference_source
        }
        hand_buffers = {side: _NearestBuffer() for side in self.hands}
        pose_buffer = _NearestBuffer() if pose_topic else None
        validity_buffer = _NearestBuffer() if want_validity else None

        window = context.get("valid_window")
        pending: deque[tuple[int, int, Any]] = deque()
        state = _EmitState()
        emitted_times: list[int] = []
        emitted_indices: list[int] = []
        decode_failures = 0
        max_failures = self.max_decode_failures

        for topic, timestamp_ns, message in _iter_decoded(path, topics):
            if topic == ref_topic:
                frame = decoders[self.reference_camera].decode(message.data)
                if frame is None:
                    decode_failures += 1
                    if decode_failures > max_failures:
                        raise ValueError(
                            f"{path}: reference camera {self.reference_camera} "
                            f"failed to decode {decode_failures} frames"
                        )
                    continue
                decode_failures = 0
                pending.append((timestamp_ns, state.next_raw(), frame))
            elif topic in camera_topics:
                source = camera_topics[topic]
                camera = self.cameras[source]
                frame = decoders[camera].decode(message.data)
                if frame is None:
                    continue
                buffers[source].add(timestamp_ns, frame)
            elif topic in hand_topics:
                hand_buffers[hand_topics[topic]].add(timestamp_ns, _hand_sample(message))
            elif pose_topic and topic == pose_topic:
                pose_buffer.add(timestamp_ns, _pose_sample(message))
            elif want_validity and topic == validity_topic:
                validity_buffer.add(
                    timestamp_ns,
                    bool(getattr(message, "is_valid", False)),
                )

            while pending and pending[0][0] + self.gap_ns <= timestamp_ns:
                record = self._emit(
                    pending.popleft(), context, attrs, buffers, hand_buffers,
                    pose_buffer, validity_buffer, ref_topic, state,
                )
                if record is not None:
                    emitted_times.append(record["timestamp_ns"])
                    emitted_indices.append(record["frame_index"])
                    yield record
                self._prune(pending, buffers, hand_buffers, pose_buffer, validity_buffer)
                if state.finished:
                    break
            if state.finished:
                break

        for decoder in decoders.values():
            decoder.flush()

        while pending and not state.finished:
            record = self._emit(
                pending.popleft(), context, attrs, buffers, hand_buffers,
                pose_buffer, validity_buffer, ref_topic, state,
            )
            if record is not None:
                emitted_times.append(record["timestamp_ns"])
                emitted_indices.append(record["frame_index"])
                yield record

        if state.emitted == 0:
            raise ValueError(
                f"no synchronised frames in {path} "
                f"(reference camera {self.reference_camera})"
            )
        self._last_emitted = (
            str(path.expanduser().resolve()),
            emitted_times,
            emitted_indices,
        )

    def _emit(
        self,
        pending: tuple[int, int, Any],
        context: Mapping[str, Any],
        attrs: Mapping[str, Any],
        buffers: Mapping[str, "_NearestBuffer"],
        hand_buffers: Mapping[str, "_NearestBuffer"],
        pose_buffer: "_NearestBuffer | None",
        validity_buffer: "_NearestBuffer | None",
        ref_topic: str,
        state: "_EmitState",
    ) -> dict[str, Any] | None:
        timestamp_ns, raw_index, frame = pending

        window = context.get("valid_window")
        if self.trim_invalid and window is not None:
            if not window[0] <= timestamp_ns <= window[1]:
                return None
        if self.trim_invalid and window is not None:
            position = state.next_selected()
            if position < self.start:
                return None
            if self.stop is not None and position >= self.stop:
                state.finished = True
                return None
            if (position - self.start) % self.stride:
                return None
        else:
            position = raw_index
            if position < self.start:
                return None
            if self.stop is not None and position >= self.stop:
                state.finished = True
                return None
            if (position - self.start) % self.stride:
                return None

        def sample(buffer: "_NearestBuffer | None", label: str) -> Any:
            if buffer is None:
                return None
            match = buffer.nearest(timestamp_ns, self.gap_ns)
            if match is None:
                state.missing[label] = state.missing.get(label, 0) + 1
                return _MISSING
            return match

        values: dict[str, Any] = {}
        for source, buffer in buffers.items():
            value = sample(buffer, source)
            if value is _MISSING:
                return None
            values[source] = value
        values[self._source_for_camera(self.reference_camera)] = frame

        hand_values: dict[str, Any] = {}
        hands_valid = True
        for side, buffer in hand_buffers.items():
            value = sample(buffer, side)
            if value is _MISSING:
                return None
            hand_values[side] = value
            hands_valid = hands_valid and bool(value["is_valid"])

        pose = sample(pose_buffer, "device_pose") if pose_buffer is not None else None
        if pose is _MISSING:
            return None
        validity = None
        if validity_buffer is not None and len(validity_buffer):
            validity = sample(validity_buffer, "frame_validity")
            if validity is _MISSING:
                return None

        valid_flags = [flag for flag in (validity, hands_valid if self.hands else None)
                       if flag is not None]
        valid = all(valid_flags) if valid_flags else None

        if self.trim_invalid:
            if hands_valid is False and self.drop_invalid_hands:
                return None
            if self.invalid_source == "frame_validity" and validity is False:
                return None
            if self.invalid_source == "hand" and hands_valid is False:
                return None

        record: dict[str, Any] = {
            "timestamp": timestamp_ns / 1e9,
            "timestamp_ns": int(timestamp_ns),
            "frame_index": state.emitted,
            "attrs": dict(attrs),
            "valid": valid,
        }
        record.update(values)
        for side, value in hand_values.items():
            record[f"obs.ee_pose_{side}"] = value["pose"]
            if self.include_keypoints:
                record[f"obs.keypoints_{side}"] = value["keypoints"]
            record[f"obs.hand_valid_{side}"] = value["is_valid"]
        if pose is not None:
            record["obs.device_pose"] = pose

        state.emitted += 1
        return record

    def _source_for_camera(self, camera: str) -> str:
        for source, value in self.cameras.items():
            if value == camera:
                return source
        raise KeyError(camera)

    def _prune(
        self,
        pending: deque,
        buffers: Mapping[str, "_NearestBuffer"],
        hand_buffers: Mapping[str, "_NearestBuffer"],
        pose_buffer: "_NearestBuffer | None",
        validity_buffer: "_NearestBuffer | None",
    ) -> None:
        if not pending:
            return
        cutoff = pending[0][0] - self.gap_ns
        for buffer in buffers.values():
            buffer.prune(cutoff)
        for buffer in hand_buffers.values():
            buffer.prune(cutoff)
        if pose_buffer is not None:
            pose_buffer.prune(cutoff)
        if validity_buffer is not None:
            validity_buffer.prune(cutoff)

    # -------------------------------------------------------------- auxiliary

    def write_auxiliary(self, input_path: str | Path, staging: str | Path) -> None:
        """Write depth and IMU sidecars under ``staging/depth`` and ``staging/imu``."""
        if not self.include_depth and not self.include_imu:
            return
        path = Path(input_path)
        staging = Path(staging)
        emitted = self._emitted_timeline(path)
        if not emitted or not emitted[0]:
            return
        times, indices = emitted

        depth_records: list[dict[str, Any]] = []
        imu_records: list[dict[str, Any]] = []
        depth_info = None
        wanted = []
        if self.include_depth:
            wanted.append(self._topic(_DEPTH.format(camera=self.depth_camera)))
            wanted.append(self._topic(_DEPTH_INFO.format(camera=self.depth_camera)))
        if self.include_imu:
            wanted.append(self._topic(_IMU))

        depth_topic = self._topic(_DEPTH.format(camera=self.depth_camera))
        info_topic = self._topic(_DEPTH_INFO.format(camera=self.depth_camera))
        imu_topic = self._topic(_IMU)
        start_ns, end_ns = times[0], times[-1]

        matched = _DepthMatcher(times, indices, self.gap_ns)
        for topic, timestamp_ns, message in _iter_decoded(path, wanted):
            if self.include_depth and topic == info_topic and depth_info is None:
                depth_info = _depth_metadata(message, depth_topic)
            elif self.include_depth and topic == depth_topic:
                slot = matched.match(timestamp_ns)
                if slot is None:
                    continue
                if depth_info is None:
                    raise ValueError(
                        f"{path}: depth frame arrived before {info_topic}"
                    )
                frame_index, target_ns = slot
                payload = bytes(message.data)
                _validate_predz_payload(payload)
                # Store the published PredZ+zstd bytes as-is.  Decoding here
                # to float16 and re-compressing cost ~30 ms/frame and produced
                # a *larger* payload (209 vs 131 KiB); readers decode on demand
                # with ``decode_depth_frame`` instead.
                depth_records.append({
                    "timestamp_ns": target_ns,
                    "frame_index": frame_index,
                    "data": payload,
                })
            elif self.include_imu and topic == imu_topic:
                if timestamp_ns < start_ns or timestamp_ns > end_ns:
                    continue
                imu_records.append(_imu_record(message, timestamp_ns))

        if self.include_depth and depth_info is None:
            raise ValueError(f"{path}: missing depth info {info_topic}")
        if self.include_depth:
            _write_depth(staging / "depth", depth_records, depth_info, depth_topic)
        if self.include_imu:
            _write_imu(staging / "imu", imu_records, imu_topic)

    def _emitted_timeline(self, path: Path) -> tuple[list[int], list[int]] | None:
        """Return (timestamps, frame indices) recorded by the last ``iter_frames``."""
        key = str(path.expanduser().resolve())
        if self._last_emitted is not None and self._last_emitted[0] == key:
            return self._last_emitted[1], self._last_emitted[2]
        # Resume/round-trip path: fall back to every reference message in the
        # file.  Exact alignment is then best effort but still deterministic.
        context = self._context(path)
        times = list(context.get("ref_times") or [])
        return (times, list(range(len(times)))) if times else None


class _EmitState:
    def __init__(self) -> None:
        self.raw = 0
        self.selected = 0
        self.emitted = 0
        self.finished = False
        self.missing: dict[str, int] = {}

    def next_raw(self) -> int:
        value = self.raw
        self.raw += 1
        return value

    def next_selected(self) -> int:
        value = self.selected
        self.selected += 1
        return value


# ---------------------------------------------------------------------------
# Stream primitives
# ---------------------------------------------------------------------------


class _NearestBuffer:
    """Timestamp-ordered small sample buffer with nearest-neighbour lookup."""

    def __init__(self) -> None:
        self._times: list[int] = []
        self._values: list[Any] = []

    def add(self, timestamp_ns: int, value: Any) -> None:
        if self._times and timestamp_ns < self._times[-1]:
            # Topics are read in log-time order, so this only happens on a
            # malformed file; keep the stream sorted rather than corrupting it.
            position = bisect.bisect_right(self._times, timestamp_ns)
            self._times.insert(position, timestamp_ns)
            self._values.insert(position, value)
        else:
            self._times.append(timestamp_ns)
            self._values.append(value)

    def nearest(self, timestamp_ns: int, gap_ns: int) -> Any | None:
        if not self._times:
            return None
        position = bisect.bisect_left(self._times, timestamp_ns)
        best = None
        best_distance = None
        for candidate in (position - 1, position):
            if 0 <= candidate < len(self._times):
                distance = abs(self._times[candidate] - timestamp_ns)
                if best_distance is None or distance < best_distance:
                    best = candidate
                    best_distance = distance
        if best is None or best_distance > gap_ns:
            return None
        return self._values[best]

    def prune(self, cutoff_ns: int) -> None:
        """Drop samples older than ``cutoff_ns``, keeping one predecessor."""
        if not self._times:
            return
        position = bisect.bisect_left(self._times, cutoff_ns)
        if position > 1:
            del self._times[: position - 1]
            del self._values[: position - 1]

    def __len__(self) -> int:
        return len(self._times)


class _CameraDecoder:
    """Persistent H.264 decoder for one camera stream."""

    def __init__(self) -> None:
        import av

        self._av = av
        self._context = av.CodecContext.create("h264", "r")

    def decode(self, payload: bytes) -> np.ndarray | None:
        packet = self._av.Packet(bytes(payload))
        try:
            frames = self._context.decode(packet)
        except self._av.error.InvalidDataError:
            # Streams start with a P frame that has no SPS/PPS; it cannot be
            # decoded, and the next packet carries the parameter sets.
            return None
        if not frames:
            return None
        return _to_rgb(frames[-1])

    def flush(self) -> None:
        try:
            self._context.decode(None)
        except Exception:  # noqa: BLE001 - optional decoder drain
            pass


def _to_rgb(frame: Any) -> np.ndarray:
    array = frame.to_ndarray(format="rgb24")
    return np.ascontiguousarray(array, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Message parsing
# ---------------------------------------------------------------------------


def _camera_metadata(message: Any) -> dict[str, Any]:
    k = [float(value) for value in message.K]
    if len(k) != 9:
        raise ValueError("camera_info.K must contain 9 values")
    width, height = int(message.width), int(message.height)
    d = [float(value) for value in message.D]
    distortion = None
    model = str(getattr(message, "distortion_model", "") or "")
    if model in {"ds", "double_sphere"} and len(d) >= 6:
        distortion = {"model": "double_sphere", "coefficients": [d[4], d[5]]}
    elif len(d) >= 5:
        distortion = {
            "model": "brown_conrady",
            "coefficients": d[:5],
        }
    t_b_c = [float(value) for value in getattr(message, "T_b_c", [])]
    extrinsics = None
    if len(t_b_c) == 7:
        extrinsics = {
            "reference_frame": "base",
            "translation_vector": t_b_c[:3],
            "quaternion": t_b_c[3:],
            "quaternion_order": "xyzw",
        }
    return {
        "width": width,
        "height": height,
        "frame_id": str(getattr(message, "frame_id", "") or ""),
        "intrinsics": {
            "K": k,
            "K34": [[k[0], k[1], k[2], 0.0],
                    [k[3], k[4], k[5], 0.0],
                    [k[6], k[7], k[8], 0.0]],
            "parameters": {
                "fx": k[0], "fy": k[4], "cx": k[2], "cy": k[5],
                "width": width, "height": height,
            },
        },
        **({"distortion": distortion} if distortion is not None else {}),
        **({"extrinsics": extrinsics} if extrinsics is not None else {}),
    }


def _annotation_metadata(message: Any | None) -> dict[str, Any]:
    if message is None:
        return {}
    sst = str(getattr(message, "sst", "") or "")
    segments = []
    for segment in getattr(message, "segments_info", []):
        info = {
            "segment_id": str(getattr(segment, "segment_id", "")),
            "start_time_s": float(getattr(segment, "start_time_s", 0.0)),
            "end_time_s": float(getattr(segment, "end_time_s", 0.0)),
            "fine_label": str(getattr(segment, "fine_label", "")),
            "start_frame": int(getattr(segment, "start_frame", 0)),
            "end_frame": int(getattr(segment, "end_frame", 0)),
            "sub_segments": [
                {
                    "segment_id": str(getattr(sub, "segment_id", "")),
                    "start_time_s": float(getattr(sub, "start_time_s", 0.0)),
                    "end_time_s": float(getattr(sub, "end_time_s", 0.0)),
                    "fine_label": str(getattr(sub, "fine_label", "")),
                    "fine_label_detail": str(getattr(sub, "fine_label_detail", "")),
                    "start_frame": int(getattr(sub, "start_frame", 0)),
                    "end_frame": int(getattr(sub, "end_frame", 0)),
                    "is_success": bool(getattr(sub, "is_success", False)),
                }
                for sub in getattr(segment, "sub_segments_info", [])
            ],
        }
        segments.append(info)
    return {
        "video_id": str(getattr(message, "video_id", "") or ""),
        "description": str(getattr(message, "bold_mark", "") or ""),
        "task_path": sst,
        "task_name": sst.rstrip("/").rsplit("/", 1)[-1] if sst else "",
        "segments": segments,
    }


def _validity_metadata(message: Any | None) -> dict[str, Any]:
    if message is None:
        return {"valid": [], "invalid": []}
    valid = []
    for item in getattr(message, "ranges", []):
        if bool(getattr(item, "is_valid", False)):
            valid.append({
                "start_time_s": float(item.start_time_s),
                "end_time_s": float(item.end_time_s),
                "start_timestamp_ns": int(item.start_timestamp_ns),
                "end_timestamp_ns": int(item.end_timestamp_ns),
            })
    invalid = [
        {
            "start_time_s": float(item.start_time_s),
            "end_time_s": float(item.end_time_s),
            "start_timestamp_ns": int(item.start_timestamp_ns),
            "end_timestamp_ns": int(item.end_timestamp_ns),
            "invalid_code": str(getattr(item, "invalid_code", "")),
            "invalid_message": str(getattr(item, "invalid_message", "")),
        }
        for item in getattr(message, "invalid_ranges", [])
    ]
    return {"valid": valid, "invalid": invalid}


def _depth_metadata(message: Any, source_topic: str) -> dict[str, Any]:
    k = [float(value) for value in getattr(message, "K", [])]
    return {
        "width": int(message.width),
        "height": int(message.height),
        "K": k,
        "xi": float(getattr(message, "xi", 0.0)),
        "alpha": float(getattr(message, "alpha", 0.0)),
        "codec": str(getattr(message, "codec", "") or ""),
        "dtype": str(getattr(message, "dtype", "") or ""),
        "source_topic": source_topic,
    }


def _hand_sample(message: Any) -> dict[str, Any]:
    bones = sorted(getattr(message, "bone_data", []), key=lambda bone: int(bone.id))
    keypoints = np.zeros((21, 3), dtype=np.float64)
    pose = np.zeros(7, dtype=np.float64)
    for bone in bones:
        bone_id = int(bone.id)
        if not 0 <= bone_id < 21:
            continue
        position = bone.to_global.position
        keypoints[bone_id] = [position.x, position.y, position.z]
        if bone_id == 0:
            orientation = bone.to_global.orientation
            pose = np.array(
                [position.x, position.y, position.z,
                 orientation.x, orientation.y, orientation.z, orientation.w],
                dtype=np.float64,
            )
    return {
        "pose": pose,
        "keypoints": keypoints,
        "is_valid": bool(getattr(message, "is_valid", False)) and len(bones) == 21,
    }


def _pose_sample(message: Any) -> np.ndarray:
    pose = message.pose
    return np.array(
        [pose.position.x, pose.position.y, pose.position.z,
         pose.orientation.x, pose.orientation.y, pose.orientation.z,
         pose.orientation.w],
        dtype=np.float64,
    )


def _imu_record(message: Any, timestamp_ns: int) -> dict[str, Any]:
    angular = message.angular_velocity
    linear = message.linear_acceleration
    return {
        "timestamp_ns": int(timestamp_ns),
        "angular_velocity_x": float(angular.x),
        "angular_velocity_y": float(angular.y),
        "angular_velocity_z": float(angular.z),
        "linear_acceleration_x": float(linear.x),
        "linear_acceleration_y": float(linear.y),
        "linear_acceleration_z": float(linear.z),
    }


def _estimate_fps(timestamps_ns: list[int]) -> float | None:
    if len(timestamps_ns) < 2:
        return None
    deltas = np.diff(np.asarray(timestamps_ns, dtype=np.int64))
    deltas = deltas[deltas > 0]
    if deltas.size == 0:
        return None
    return round(1e9 / statistics.median(deltas.tolist()), 3)


# ---------------------------------------------------------------------------
# Depth decoding (PredZ I-frame + zstd, float16 metres)
# ---------------------------------------------------------------------------


def decode_predz_i_frame(frame_payload_zst: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Decode one PredZ+zstd depth payload to a ``uint16`` buffer.

    The spatial recurrence ``recon[y, x] = left + up - up_left + delta`` is a
    2-D prefix sum, so both the varint parsing and the reconstruction are
    vectorised.  The stored ``uint16`` bits are a float16 depth in metres.
    """
    import zstandard

    # The frames do not carry a zstd content-size header, so decompress as a
    # stream instead of the one-shot API (which requires the declared size).
    import io

    with zstandard.ZstdDecompressor().stream_reader(
        io.BytesIO(bytes(frame_payload_zst))
    ) as stream:
        data = stream.read()
    height, width = int(shape[0]), int(shape[1])
    if len(data) < 8:
        raise ValueError("predz payload is too short")
    mode_bytes = int.from_bytes(data[0:4], "little")
    # ``size`` counts everything after the 8-byte header (mode bytes + varints).
    size = int.from_bytes(data[4:8], "little")
    if mode_bytes != (height * width + 7) // 8:
        raise ValueError("unexpected predz mode byte count")
    start = 8 + mode_bytes
    frame_end = 8 + size
    if frame_end > len(data) or start > frame_end:
        raise ValueError("predz payload is truncated")

    count = frame_end - start
    payload = np.frombuffer(data, dtype=np.uint8, count=count, offset=start)
    if payload.size == 0:
        raise ValueError("empty predz payload")
    ends = np.flatnonzero(payload < 0x80)
    if ends.size == 0 or int(ends[-1]) != count - 1:
        raise ValueError("truncated predz varint stream")
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    lengths = (ends - starts + 1).astype(np.int64)
    max_length = int(lengths.max())
    if max_length > 5:
        raise ValueError("predz varint is too long")

    offsets = starts[:, None] + np.arange(max_length)[None, :]
    valid = np.arange(max_length)[None, :] < lengths[:, None]
    octets = np.where(valid, payload[np.minimum(offsets, count - 1)], 0).astype(np.uint32)
    shifts = (7 * np.arange(max_length, dtype=np.uint32))[None, :]
    values = np.bitwise_or.reduce((octets & 0x7F) << shifts, axis=1)

    deltas = (values >> 1).astype(np.int64)
    odd = (values & 1).astype(bool)
    deltas[odd] = -(deltas[odd] + 1)
    if deltas.size != height * width:
        raise ValueError(
            f"predz payload has {deltas.size} values for shape {shape}"
        )
    recon = np.cumsum(
        np.cumsum(deltas.reshape(height, width), axis=0), axis=1
    ) & 0xFFFF
    return recon.astype(np.uint16)


def decode_depth_frame(payload: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Decode a depth payload to a ``float16`` ``(H, W)`` array in metres."""
    return decode_predz_i_frame(payload, shape).view(np.float16)


_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _validate_predz_payload(payload: bytes) -> None:
    """Cheap sanity check for a stored PredZ depth payload.

    The bytes are kept exactly as published (PredZ + zstd), so conversion no
    longer decodes every depth frame; only the zstd magic is checked here and
    the vectorised decoder validates the contents on read.
    """

    if not payload.startswith(_ZSTD_MAGIC):
        raise ValueError("depth payload is not a zstd-compressed PredZ frame")


class _DepthMatcher:
    """Match depth messages to emitted reference frames (one depth per frame)."""

    def __init__(self, times: list[int], indices: list[int], gap_ns: int) -> None:
        self._times = list(times)
        self._indices = list(indices)
        self._gap = int(gap_ns)
        self._used: set[int] = set()

    def match(self, timestamp_ns: int) -> tuple[int, int] | None:
        if not self._times:
            return None
        position = bisect.bisect_left(self._times, timestamp_ns)
        best = None
        best_distance = None
        for candidate in (position - 1, position):
            if 0 <= candidate < len(self._times) and candidate not in self._used:
                distance = abs(self._times[candidate] - timestamp_ns)
                if best_distance is None or distance < best_distance:
                    best = candidate
                    best_distance = distance
        if best is None or best_distance > self._gap:
            return None
        self._used.add(best)
        return self._indices[best], self._times[best]


# ---------------------------------------------------------------------------
# Auxiliary writers
# ---------------------------------------------------------------------------


def _write_depth(directory: Path, records: list[dict[str, Any]], info: dict[str, Any],
                 source_topic: str) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    if not records:
        raise ValueError("depth is enabled but no depth frame matched the output timeline")
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "timestamp_ns": pa.array([r["timestamp_ns"] for r in records], type=pa.int64()),
        "frame_index": pa.array([r["frame_index"] for r in records], type=pa.int32()),
        "data": pa.array([r["data"] for r in records], type=pa.binary()),
    })
    # ``data`` already holds a zstd frame (raw PredZ payload); compressing the
    # parquet column again costs CPU and barely changes the file size.
    pq.write_table(table, directory / "depth.parquet", compression="none")
    meta = {
        "codec": "predz_i_frame_zstd",
        # How ``data`` is stored.  "predz_i_frame_zstd" is the raw published
        # payload (decode with decode_depth_frame); older datasets without
        # this field hold zstd-compressed little-endian float16 arrays.
        "storage": "predz_i_frame_zstd",
        "unit": "m",
        "dtype": "float16",
        "shape": [info["height"], info["width"]],
        "source_topic": source_topic,
        "source_info": info,
        "frame_count": len(records),
    }
    (directory / "_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _write_imu(directory: Path, records: list[dict[str, Any]], source_topic: str) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    directory.mkdir(parents=True, exist_ok=True)
    columns = {
        "timestamp_ns": pa.array([r["timestamp_ns"] for r in records], type=pa.int64()),
    }
    for name in ("angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
                 "linear_acceleration_x", "linear_acceleration_y",
                 "linear_acceleration_z"):
        columns[name] = pa.array([r[name] for r in records], type=pa.float64())
    pq.write_table(pa.table(columns), directory / "imu.parquet", compression="zstd")
    meta = {
        "source_topic": source_topic,
        "unit": {"angular_velocity": "rad/s", "linear_acceleration": "m/s^2"},
        "count": len(records),
        "start_ns": records[0]["timestamp_ns"] if records else None,
        "end_ns": records[-1]["timestamp_ns"] if records else None,
        "frame_id": "",
    }
    (directory / "_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


# ---------------------------------------------------------------------------
# MCAP access (module-level so tests can substitute fake readers)
# ---------------------------------------------------------------------------


def _require_imports() -> None:
    import av  # noqa: F401
    import mcap  # noqa: F401
    import mcap_protobuf  # noqa: F401


def _iter_decoded(path: str | Path, topics: list[str]) -> Iterator[tuple[str, int, Any]]:
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    with open(path, "rb") as handle:
        reader = make_reader(handle, decoder_factories=[DecoderFactory()])
        for _schema, channel, message, decoded in reader.iter_decoded_messages(
            topics=list(topics), log_time_order=True
        ):
            yield channel.topic, int(message.log_time), decoded


def _iter_raw(path: str | Path, topics: list[str]) -> Iterator[tuple[int, Any]]:
    from mcap.reader import make_reader

    with open(path, "rb") as handle:
        reader = make_reader(handle)
        for _schema, channel, message in reader.iter_messages(
            topics=list(topics), log_time_order=True
        ):
            yield int(message.log_time), message


def _channel_topics(path: str | Path) -> set[str]:
    from mcap.reader import make_reader

    with open(path, "rb") as handle:
        summary = make_reader(handle).get_summary()
    return {channel.topic for channel in summary.channels.values()}


# ---------------------------------------------------------------------------
# Config parsing helpers
# ---------------------------------------------------------------------------


def _parse_cameras(raw: Any) -> dict[str, str]:
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("reader.cameras must be a non-empty mapping of source -> camera")
    cameras: dict[str, str] = {}
    for source, camera in raw.items():
        if not isinstance(source, str) or not source:
            raise ValueError("reader.cameras keys must be non-empty strings")
        if not isinstance(camera, str) or not _CAMERA_ID.match(camera):
            raise ValueError(f"reader.cameras[{source!r}] must look like camera<N>")
        cameras[source] = camera
    if len(set(cameras.values())) != len(cameras):
        raise ValueError("reader.cameras must not map two sources to the same camera")
    return cameras


def _parse_hands(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    hands = tuple(str(side) for side in raw)
    if not hands:
        return ()
    unknown = set(hands) - {"left", "right"}
    if unknown:
        raise ValueError(f"reader.hands must be left/right, got {sorted(unknown)}")
    if len(set(hands)) != len(hands):
        raise ValueError("reader.hands contains duplicates")
    return hands


_MISSING = object()


__all__ = ["EgoHumanEgoReader", "decode_depth_frame", "decode_predz_i_frame"]
