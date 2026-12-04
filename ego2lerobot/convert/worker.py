"""Ray worker: read one raw episode, map fields, write a LeRobot dataset.

The worker is deliberately small.  All format-specific code lives in
``ego2lerobot.readers`` and all field naming lives in the YAML config, so the
same worker handles h5 and mcap files.

Contract with :class:`ego2lerobot.common.RayExecutor`::

    process_batch(batch, {"config_path": ".../pipeline.yaml", "_executor": {...}})
"""

from __future__ import annotations

import inspect
import json
import os
import socket
import time
import traceback
from collections import deque
from contextlib import closing, nullcontext, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

from ego2lerobot.common.state import (
    commit_output,
    is_task_done,
    prepare_output,
    staging_path,
    write_failure,
    write_task_log,
)
from ego2lerobot.common.types import ConversionTask, TaskResult
from ego2lerobot.calibration import has_episode_calibration
from ego2lerobot.config import PipelineConfig
from ego2lerobot.mapping.config import resolve_path

_EPISODES_GLOB = "meta/episodes/*/*.parquet"

_CONFIG_CACHE: dict[str, tuple[float, PipelineConfig]] = {}


#: Codecs that accept libx264/libx265 preset names.
_PRESET_CODECS = ("h264", "hevc")
_X264_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)


#: Config option name -> ``StreamingVideoEncoder`` attribute.
_ENCODER_ATTRIBUTES = {"crf": "crf", "preset": "preset", "gop": "g"}


def _apply_encoder_options(dataset: Any, pipeline: PipelineConfig) -> None:
    """Tune the streaming video encoder (``writer.crf``/``preset``/``gop``).

    ``LeRobotDataset.create`` does not expose these options in every LeRobot
    release, but the streaming encoder keeps them as attributes that are read
    when the first frame starts the per-camera encoder threads.  Setting them
    here is therefore both version-tolerant and race-free: no frame has been
    submitted yet.
    """

    options = pipeline.encoder_options()
    if not options:
        return

    writer = getattr(dataset, "writer", None)
    encoder = getattr(writer, "_streaming_encoder", None) if writer is not None else None
    if encoder is None:
        raise ValueError(
            "writer.crf / writer.preset / writer.gop require streaming_encoding: "
            "true and at least one video feature"
        )

    preset = options.get("preset")
    if preset is not None:
        _enable_preset_passthrough(str(encoder.vcodec), preset)
    for key, value in options.items():
        attribute = _ENCODER_ATTRIBUTES[key]
        if not hasattr(encoder, attribute):
            raise ValueError(
                f"installed LeRobot does not expose the video encoder option {key!r}"
            )
        setattr(encoder, attribute, value)


def _enable_preset_passthrough(vcodec: str, preset: str) -> None:
    """Make the installed LeRobot forward ``preset`` to software encoders.

    Some LeRobot releases only pass ``preset`` to libsvtav1 and silently drop
    it for libx264/libx265, so ``writer.preset`` would have no effect.  When
    that is the case, wrap ``_get_codec_options`` (called by the per-camera
    encoder thread) to add the option.  A release that already forwards
    presets is left untouched.
    """

    from lerobot.datasets import video_utils

    original = video_utils._get_codec_options
    if getattr(original, "_ego2lerobot_preset_passthrough", False):
        return
    if "preset" in original(vcodec, None, None, preset):
        return
    if vcodec not in _PRESET_CODECS:
        raise ValueError(
            f"writer.preset is not supported for vcodec {vcodec!r}; "
            f"use one of {_PRESET_CODECS} or drop writer.preset"
        )
    if preset not in _X264_PRESETS:
        raise ValueError(
            f"writer.preset {preset!r} is not a libx264/libx265 preset; "
            f"choose one of {list(_X264_PRESETS)}"
        )

    def _patched(vcodec, g=2, crf=30, preset=None):
        options = original(vcodec, g, crf, preset)
        if preset is not None and "preset" not in options:
            options["preset"] = str(preset)
        return options

    _patched._ego2lerobot_preset_passthrough = True  # type: ignore[attr-defined]
    video_utils._get_codec_options = _patched


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    """Load and cache a config in the worker process.

    The cache key includes the file mtime, so editing the YAML while a long job
    is running is picked up by newly started workers.
    """

    resolved = str(Path(path).expanduser().resolve())
    try:
        mtime = os.path.getmtime(resolved)
    except OSError as exc:
        raise FileNotFoundError(f"pipeline config not visible on this node: {resolved}") from exc

    cached = _CONFIG_CACHE.get(resolved)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    config = PipelineConfig.load(resolved)
    _CONFIG_CACHE[resolved] = (mtime, config)
    return config


def process_batch(batch: list[ConversionTask], config: dict[str, Any]) -> list[TaskResult]:
    config_path = config.get("config_path")
    if not config_path:
        raise ValueError("worker config is missing 'config_path'")
    pipeline = load_pipeline_config(config_path)
    log_dir = (config.get("_executor") or {}).get("log_dir")
    return [process_task(task, pipeline, log_dir=log_dir) for task in batch]


def _writer_create_options(create, pipeline: PipelineConfig) -> dict[str, Any]:
    kwargs = pipeline.writer_kwargs()
    if "rgb_encoder" in inspect.signature(create).parameters:
        from lerobot.configs.video import RGBEncoderConfig

        options = pipeline.encoder_options()
        vcodec = kwargs.pop("vcodec", None)
        if vcodec is not None:
            options["vcodec"] = vcodec
        if options:
            kwargs["rgb_encoder"] = RGBEncoderConfig(
                **{_ENCODER_ATTRIBUTES.get(key, key): value for key, value in options.items()}
            )
    return kwargs


def _write_mapped_frames(dataset, pipeline, records):
    from tqdm import tqdm

    lookahead = pipeline.mapping.max_lookahead
    window = deque()
    first_attrs = {}
    frames = 0

    # Keep the trailing window so temporal features can clamp at the last frame.
    def emit(record, future):
        nonlocal frames
        frame = pipeline.mapping.resolve(record, future=future)
        task_text = frame.get("task")
        if not isinstance(task_text, str) or not task_text:
            raise ValueError("mapping produced an empty 'task' value")
        dataset.add_frame(frame)
        frames += 1

    record_context = closing(records) if hasattr(records, "close") else nullcontext(records)
    with record_context, tqdm() as progress:
        for record in records:
            progress.update(1)
            if not first_attrs and isinstance(record.get("attrs"), dict):
                first_attrs = record["attrs"]
            window.append(record)
            while len(window) > lookahead:
                emit(window.popleft(), tuple(window))
    while window:
        emit(window.popleft(), tuple(window))
    return frames, first_attrs


def _write_humanego_episode(dataset, pipeline, input_path, staging):
    import av

    from ego2lerobot.convert.humanego_video import (
        CopyCamera, EpisodeVideoEncoder, StreamCopyUnavailable, copy_records, copy_video_sources,
    )

    video_sources = copy_video_sources(pipeline)
    if not video_sources:
        frames, attrs = _write_mapped_frames(dataset, pipeline, pipeline.reader.iter_frames(input_path))
        dataset.save_episode()
        return frames, attrs, {}, "reencoded", "video features do not map directly to the cameras"

    writer = dataset.writer
    options = {"g": "2", "crf": "30"}
    options.update({
        _ENCODER_ATTRIBUTES[key]: str(value)
        for key, value in pipeline.encoder_options().items()
    })
    if pipeline.writer.get("encoder_threads") is not None:
        options["threads"] = str(pipeline.writer["encoder_threads"])
    queue_size = pipeline.writer.get("encoder_queue_maxsize", 30)

    with TemporaryDirectory(dir=staging, prefix="humanego-video-") as temporary:
        root = Path(temporary)
        cameras = {
            source: CopyCamera(root / "copy" / str(idx) / "video.mp4", pipeline.fps)
            for idx, source in enumerate(video_sources.values())
        }
        copy_encoder = EpisodeVideoEncoder(
            root, pipeline.fps, options, queue_size,
            copied_paths={key: cameras[source].path for key, source in video_sources.items()},
        )
        writer._streaming_encoder = copy_encoder
        try:
            frames, attrs = _write_mapped_frames(
                dataset, pipeline, copy_records(pipeline.reader, input_path, cameras),
            )
            offsets = {
                key: cameras[source].finish(frames, pipeline.mapping.features[key].shape)
                for key, source in video_sources.items()
            }
        except (StreamCopyUnavailable, av.FFmpegError) as exc:
            reason = str(exc)
            dataset.clear_episode_buffer()
        else:
            # The source stream has its own encoder settings. Avoid recording
            # the x264 fallback's CRF and preset as properties of copied MP4s.
            if hasattr(writer, "_rgb_encoder"):
                writer._rgb_encoder = None
            dataset.save_episode()
            return frames, attrs, offsets, "stream_copy", None
        finally:
            copy_encoder.close()
            for camera in cameras.values():
                with suppress(av.FFmpegError):
                    camera.close()

        encoder = EpisodeVideoEncoder(root / "encode", pipeline.fps, options, queue_size)
        writer._streaming_encoder = encoder
        try:
            frames, attrs = _write_mapped_frames(dataset, pipeline, pipeline.reader.iter_frames(input_path))
            dataset.save_episode()
        finally:
            encoder.close()
        return frames, attrs, {}, "reencoded", reason


def process_task(
    task: ConversionTask,
    pipeline: PipelineConfig,
    *,
    log_dir: str | Path | None = None,
) -> TaskResult:
    """Convert one task with an already-loaded pipeline.

    ``process_batch`` is the Ray entry point and reloads the config from disk.
    This variant takes the in-memory pipeline, so demos and notebooks can tweak
    the reader window or output root without writing a temporary config file.
    """
    started = time.perf_counter()
    host = socket.gethostname()

    if is_task_done(task):
        if pipeline.calibration and not has_episode_calibration(task.output_path):
            error = 'completed source lacks calibration; use a fresh conversion output directory'
            write_task_log(log_dir, task, "failed", error=error)
            return TaskResult(task_id=task.task_id, status="failed", output_path=str(task.output_path), error=error, host=host)
        write_task_log(log_dir, task, "skipped")
        return TaskResult(
            task_id=task.task_id,
            status="skipped",
            output_path=str(task.output_path),
            elapsed_s=round(time.perf_counter() - started, 3),
            host=host,
        )

    prepare_output(task)
    dataset = None
    frames = 0
    try:
        pipeline.reader.validate(task.input_path)
        source_attrs = pipeline.reader.read_episode_metadata(task.input_path)
        if not isinstance(source_attrs, Mapping):
            raise ValueError('reader episode metadata must be a mapping')
        source_attrs = dict(source_attrs)
        from ego2lerobot.calibration import resolve_episode_calibration
        calibration = resolve_episode_calibration(pipeline, task.input_path, source_attrs)

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        # <output>.partial normally; <output> itself on file systems where
        # rename(2) is rejected and the atomic swap is impossible.
        staging = staging_path(task)
        # LeRobotDataset.create() requires a non-existing root and creates it
        # itself, so do not pre-create the staging directory here.

        create_options = _writer_create_options(LeRobotDataset.create, pipeline)
        dataset = LeRobotDataset.create(
            repo_id=pipeline.repo_id,
            fps=pipeline.fps,
            features=pipeline.mapping.lerobot_features(),
            root=staging,
            robot_type=pipeline.mapping.robot_type,
            **create_options,
        )
        # Must run before the first add_frame starts the encoder threads.
        if "rgb_encoder" not in create_options:
            _apply_encoder_options(dataset, pipeline)

        offsets = {}
        video_mode = video_fallback_reason = None
        if pipeline.writer.get("h264_stream_copy"):
            frames, first_attrs, offsets, video_mode, video_fallback_reason = _write_humanego_episode(
                dataset, pipeline, task.input_path, staging,
            )
        else:
            frames, first_attrs = _write_mapped_frames(
                dataset, pipeline, pipeline.reader.iter_frames(task.input_path),
            )
            if frames == 0:
                raise ValueError(f"no frames decoded from {task.input_path}")
            dataset.save_episode()
        dataset.finalize()

        # Optional non-LeRobot sidecars (HumanEgo depth/IMU).  This runs while
        # the dataset is still staged, so a failure rejects the episode.
        write_auxiliary = getattr(pipeline.reader, "write_auxiliary", None)
        if callable(write_auxiliary):
            write_auxiliary(task.input_path, staging)

        # LeRobot's episode writer has no hook for extra columns, and its
        # from_pydict flush can only produce variable-size lists.  Rewrite the
        # episodes parquet here, while it is still in staging, so extra raw
        # per-episode metadata columns survive finalize().
        _write_episode_metadata(
            staging, _episode_metadata_values(pipeline, first_attrs), video_offsets=offsets,
        )

        if calibration is not None:
            from ego2lerobot.calibration import write_calibration_records
            write_calibration_records(staging, {0: calibration})
        _write_conversion_meta(
            task, pipeline, staging, frames, source_attrs=source_attrs,
            video_mode=video_mode, video_fallback_reason=video_fallback_reason,
        )

        # Atomic commit: <output>.partial -> <output>, then write _SUCCESS.
        commit_output(task)

        elapsed = round(time.perf_counter() - started, 3)
        write_task_log(log_dir, task, "ok", frames=frames, episodes=1)
        return TaskResult(
            task_id=task.task_id,
            status="ok",
            episodes=1,
            frames=frames,
            elapsed_s=elapsed,
            output_path=str(task.output_path),
            host=host,
        )
    except Exception as exc:
        error = traceback.format_exc()
        # Release file handles and async image writers.  The staged directory
        # is not committed and is removed on the next attempt.
        if dataset is not None:
            episode_buffer = getattr(getattr(dataset, "writer", None), "episode_buffer", None)
            if isinstance(episode_buffer, Mapping):
                frames = max(frames, episode_buffer.get("size", 0))
            try:
                dataset.finalize()
            except Exception:
                pass
        try:
            write_failure(task, error)
        except OSError:
            # A filesystem that cannot even record failures must not hide the
            # conversion error returned below.
            pass
        write_task_log(log_dir, task, "failed", error=f"{type(exc).__name__}: {exc}")
        return TaskResult(
            task_id=task.task_id,
            status="failed",
            episodes=0,
            frames=frames,
            elapsed_s=round(time.perf_counter() - started, 3),
            output_path=str(task.output_path),
            error=f"{type(exc).__name__}: {exc}",
            host=host,
        )


def _as_list(value: Any) -> list[Any] | None:
    """Normalise a config/attrs value (list, tuple, ndarray) to a list."""

    if isinstance(value, (list, tuple)):
        return list(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        converted = tolist()
        return list(converted) if isinstance(converted, list) else None
    return None


def _episode_metadata_values(
    pipeline: PipelineConfig, attrs: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Resolve configured episode metadata against the first frame's attrs.

    An entry with only ``source`` is skipped when the source is absent, so a
    config can describe optional metadata without forcing every dataset to
    carry it.  ``value`` is the literal fallback.  Camera calibration is stored
    through the ``calibration`` columns, not here.
    """

    entries: list[tuple[str, Any]] = []
    for key, spec in pipeline.episode_metadata.items():
        raw = None
        source = spec.get("source")
        if source:
            raw = resolve_path({"attrs": attrs}, str(source))
        if raw is None:
            raw = spec.get("value")
        if raw is None:
            continue
        entries.append((key, raw))
    return entries


def _episode_metadata_column(raw: Any):
    """Build a one-row Arrow column for a raw metadata value."""

    import pyarrow as pa

    values = _as_list(raw)
    if values is None:
        return pa.array([raw])
    return pa.array([values])


def _write_episode_metadata(
    staging: Path, entries: list[tuple[str, Any]], *, video_offsets: Mapping[str, float] | None = None
) -> None:
    """Append per-episode columns to ``meta/episodes/*/*.parquet``.

    Called after ``LeRobotDataset.finalize()`` (which flushes and closes the
    parquet writer) and before the staging directory is committed, so the
    rewrite is never visible as a half-written dataset.
    """

    if not entries and not video_offsets:
        return

    import pyarrow as pa
    import pyarrow.parquet as pq

    for path in sorted(staging.glob(_EPISODES_GLOB)):
        table = pq.read_table(path)
        if table.num_rows != 1:
            raise ValueError(
                f"episode metadata expects one episode per dataset, but {path} "
                f"has {table.num_rows} rows"
            )

        fields = list(table.schema)
        arrays = [table.column(name) for name in table.schema.names]
        names = set(table.schema.names)
        for key, offset in (video_offsets or {}).items():
            name = f"videos/{key}/from_timestamp"
            index = table.schema.get_field_index(name)
            if index == -1:
                raise ValueError(f"missing video timestamp metadata for {key}")
            arrays[index] = pa.array([offset], type=fields[index].type)
        for key, raw in entries:
            if key in names:
                continue
            column = _episode_metadata_column(raw)
            fields.append(pa.field(key, column.type))
            arrays.append(column)
            names.add(key)

        if len(fields) == len(table.schema) and not video_offsets:
            continue

        rewritten = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(rewritten, tmp, compression="snappy", use_dictionary=True)
        tmp.replace(path)


def _write_conversion_meta(
    task: ConversionTask, pipeline: PipelineConfig, staging: Path, frames: int,
    *, source_attrs: dict[str, Any] | None = None,
    video_mode: str | None = None, video_fallback_reason: str | None = None,
) -> None:
    """Record how this dataset was produced; harmless extra file in the root."""

    source_attrs = source_attrs or {}
    timestamp_sources = {
        name: [source.name for source in spec.sources]
        for name, spec in pipeline.mapping.features.items()
        if name == "timestamp" or spec.dtype.startswith(("int", "uint"))
        and ("timestamp" in name.lower() or any("timestamp" in source.name.lower() for source in spec.sources))
    }
    payload = {
        "task_id": task.task_id,
        "input_path": str(task.input_path),
        "frames": frames,
        "config_path": str(pipeline.source_path) if pipeline.source_path else None,
        "repo_id": pipeline.repo_id,
        "fps": pipeline.fps,
        "source_fps": source_attrs.get("fps"),
        "target_fps": pipeline.fps,
        "time_axis": {
            "mode": "provided_timestamp" if "timestamp" in pipeline.mapping.features else "frame_index_over_target_fps",
            "resampled": False,
            "source_declared_frames": source_attrs.get("total_frames"),
            "timestamp_sources": timestamp_sources,
        },
        "features": sorted(pipeline.mapping.features),
        "episode_metadata": sorted(pipeline.episode_metadata),
        "reader": pipeline.reader.describe(),
        "host": socket.gethostname(),
    }
    if video_mode is not None:
        payload["video_mode"] = video_mode
    if video_fallback_reason is not None:
        payload["video_fallback_reason"] = video_fallback_reason
    (staging / "_conversion.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


__all__ = ["load_pipeline_config", "process_batch", "process_task"]
