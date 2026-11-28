"""Ray worker: read one raw episode, map fields, write a LeRobot dataset.

The worker is deliberately small.  All format-specific code lives in
``ego2lerobot.readers`` and all field naming lives in the YAML config, so the
same worker handles h5 and mcap files.

Contract with :class:`ego2lerobot.common.RayExecutor`::

    process_batch(batch, {"config_path": ".../pipeline.yaml", "_executor": {...}})
"""

from __future__ import annotations

import json
import os
import socket
import time
import traceback
from pathlib import Path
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
from ego2lerobot.config import PipelineConfig
from ego2lerobot.calibration import has_episode_calibration

_CONFIG_CACHE: dict[str, tuple[float, PipelineConfig]] = {}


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

        dataset = LeRobotDataset.create(
            repo_id=pipeline.repo_id,
            fps=pipeline.fps,
            features=pipeline.mapping.lerobot_features(),
            root=staging,
            robot_type=pipeline.mapping.robot_type,
            **pipeline.writer_kwargs(),
        )

        from collections import deque

        from tqdm import tqdm

        # A feature may read a later frame (e.g. action[t] = state[t+1]), so
        # buffer up to `lookahead` frames before resolving the oldest one.
        lookahead = pipeline.mapping.max_lookahead
        window: deque[dict[str, Any]] = deque()

        def emit(record: dict[str, Any], future: tuple[dict[str, Any], ...]) -> None:
            nonlocal frames
            frame = pipeline.mapping.resolve(record, future=future)
            task_text = frame.get("task")
            if not isinstance(task_text, str) or not task_text:
                raise ValueError("mapping produced an empty 'task' value")
            dataset.add_frame(frame)
            frames += 1

        for record in tqdm(pipeline.reader.iter_frames(task.input_path)):
            window.append(record)
            while len(window) > lookahead:
                emit(window.popleft(), tuple(window))

        # The tail has no future records; lookahead features clamp to the last.
        while window:
            emit(window.popleft(), tuple(window))

        if frames == 0:
            raise ValueError(f"no frames decoded from {task.input_path}")

        dataset.save_episode()
        dataset.finalize()

        if calibration is not None:
            from ego2lerobot.calibration import write_calibration_records
            write_calibration_records(staging, {0: calibration})
        _write_conversion_meta(task, pipeline, staging, frames, source_attrs=source_attrs)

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


def _write_conversion_meta(
    task: ConversionTask, pipeline: PipelineConfig, staging: Path, frames: int,
    *, source_attrs: dict[str, Any] | None = None,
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
        "reader": pipeline.reader.describe(),
        "host": socket.gethostname(),
    }
    (staging / "_conversion.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


__all__ = ["load_pipeline_config", "process_batch", "process_task"]
