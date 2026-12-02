#!/usr/bin/env python
"""Add derived features to an existing LeRobot v3 dataset.

Reads one YAML/JSON config, combines the input columns (``concat`` / ``stack``
/ ``first``), runs the conversion pipeline's transform registry (``astype``,
``reshape``, ``scale``, ``clip``, ...) plus the temporal ``state_to_action``,
and writes the result back as a new feature -- updating ``data/*.parquet``,
``meta/info.json``, ``meta/stats.json`` and the per-episode stats columns in
``meta/episodes``.

Example config::

    paths:
      source_root: /mnt/cloudrobo/sfs_turbo_wam/h00672373/data
      curated_root: /tmp/ego_curated        # output goes to curated_root/name

    dataset:
      name: ego
      repo_id: lerobot_2025-09-20-17-42-51-000000-e541b2f603
      subdir: ego-data-example
      adapter: lerobot_v3
      robot_type: ego_egoverse

    transforms:
      # ``obs.ee_pose_left`` resolves to ``observation.state.ee_pose_left``.
      - input: [obs.ee_pose_left, obs.ee_pose_right]
        output: action
        combine: concat
        key_name: [left_x, ..., right_qw]
        transforms:
          - op: state_to_action
          - op: astype
            dtype: float32
          - op: reshape
            shape: [14]

An input may carry its own transforms (applied before ``combine``, temporal
ops not allowed there)::

    - input:
        - field: observation.state.hand_left_world
          transforms: [{op: reshape, shape: [63]}]
        - field: observation.state.hand_right_world
          transforms: [{op: reshape, shape: [63]}]
      output: observation.state.hand_keypoints
      combine: concat

Optional ``episode_metadata`` contributes per-episode camera extrinsics to the
standard ``calibration`` columns in ``meta/episodes`` (e.g. from a per-frame
pose feature). The pose ``[x, y, z, qw, qx, qy, qz]`` is ``camera_to_world``
(``T_wc``) and the first frame of each episode is used::

    episode_metadata:
      camera_extrinsics/head_left:
        input: observation.state.head_left_camera   # produced above, or existing
        format: extrinsics                          # 4x4 T_wc
        frame: first
        reference_frame: world

Existing source ``camera_intrinsics/<camera>`` columns (the EgoDemo
``[fx, fy, cx, cy, k1, k2, p1, p2]`` layout) are migrated into the same
``calibration`` JSON object and removed from the output.  The written layout is
``camera_intrinsics: [fx, fy, cx, cy, k1, k2, p1, p2, k3]`` plus its ``name``
list and ``image_width`` / ``image_height``; missing distortion is zero-filled.

``combine: concat`` / ``stack`` join along ``axis`` (default ``0``), so a
per-keypoint pose column can be built without transposing::

    - input: [observation.state.hand_left_world,          # [21, 3]
              observation.state.hand_left_world_rotation]  # [21, 4]
      output: observation.state.hand_left_world           # [21, 7]
      combine: concat
      axis: -1

Usage (from the repository root)::

    python lerobot_transform/lerobot_transform_feature.py \
        lerobot_transform/config.yaml --dry-run      # validate only
    python lerobot_transform/lerobot_transform_feature.py \
        lerobot_transform/config.yaml                # copy + transform
    python lerobot_transform/lerobot_transform_feature.py \
        lerobot_transform/config.yaml --in-place     # edit the source

Notes: every transform reads the dataset as it was before the run (two
transforms cannot see each other's output); parquet writes are atomic
(temp file + rename); copies are hard links when possible. Episodes must not
span two data files -- LeRobot never writes them that way and the script
refuses to guess.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import datasets as hf_datasets
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.feature_utils import get_hf_features_from_features

# The script lives one level below the repo root; running it directly puts
# only this directory on sys.path, so add the root before importing the package.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ego2lerobot.mapping import TEMPORAL_TRANSFORM_OPS, TRANSFORM_OPS, apply_transform

LOGGER = logging.getLogger("lerobot_transform_feature")

_STAT_ORDER = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
_RESERVED_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
_NON_NUMERIC_DTYPES = {"image", "video", "string"}
_COMBINE_MODES = {"concat", "stack", "first"}

_TOP_KEYS = {"paths", "dataset", "transforms", "output", "episode_metadata"}
_PATHS_KEYS = {"source_root", "curated_root"}
_DATASET_KEYS = {"name", "repo_id", "subdir", "adapter", "robot_type", "root", "aliases"}
_OUTPUT_KEYS = {"root", "mode"}
_TRANSFORM_KEYS = {
    "input", "inputs", "source", "sources", "output",
    "combine", "axis", "key_name", "names", "transforms", "dtype", "shape",
}
#: The only supported episode metadata source is a pose -> extrinsic.
_EPISODE_METADATA_KEYS = {"input", "source", "format", "frame", "reference_frame"}
_EPISODE_METADATA_FORMATS = {"extrinsics"}
_INTRINSICS_PREFIX = "camera_intrinsics/"
_EXTRINSICS_PREFIX = "camera_extrinsics/"
#: Flat intrinsics layout written to ``calibration``; missing distortion is 0.
_INTRINSICS_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
#: LeRobot owns these ``meta/episodes`` columns.
_EPISODE_METADATA_RESERVED = {
    "episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index",
}

#: One transform op: ``("astype", {"dtype": "float32"})``.
OpSpec = tuple[str, dict[str, Any]]


class ConfigError(ValueError):
    """Raised for an invalid config or an unresolvable input field."""


# --------------------------------------------------------------------- config


@dataclass(frozen=True)
class InputSpec:
    field: str
    transforms: tuple[OpSpec, ...] = ()


@dataclass(frozen=True)
class FeatureTransform:
    output: str
    inputs: tuple[InputSpec, ...]
    combine: str = "concat"
    transforms: tuple[OpSpec, ...] = ()
    key_name: tuple[str, ...] | None = None
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    #: Axis used by ``combine: concat`` / ``stack``; ``-1`` joins the last axis.
    axis: int = 0


@dataclass(frozen=True)
class EpisodeMetadataSpec:
    """One camera extrinsic contributed to the ``calibration`` columns."""

    column: str
    #: Pose feature ``[x, y, z, qw, qx, qy, qz]`` in ``camera_to_world`` (T_wc).
    input: str
    format: str = "extrinsics"
    frame: str = "first"
    reference_frame: str = "world"


def _episode_metadata(raw: Any) -> dict[str, EpisodeMetadataSpec]:
    section = _mapping(raw, "episode_metadata")
    specs: dict[str, EpisodeMetadataSpec] = {}
    for column, value in section.items():
        where = f"episode_metadata.{column}"
        if column in _EPISODE_METADATA_RESERVED or column.startswith(
            ("meta/", "stats/", "data/", "videos/")
        ):
            raise ConfigError(f"{where}: column name is reserved by LeRobot")
        if not column.startswith(_EXTRINSICS_PREFIX) or column == _EXTRINSICS_PREFIX:
            raise ConfigError(
                f"{where}: episode_metadata only supports "
                f"{_EXTRINSICS_PREFIX}<camera>; calibration is written to the "
                "'calibration' column"
            )
        entry = _mapping(value, where, _EPISODE_METADATA_KEYS)
        field = entry.get("input") or entry.get("source")
        if not isinstance(field, str) or not field.strip():
            raise ConfigError(f"{where}: 'input' must name a pose feature")
        fmt = str(entry.get("format") or "extrinsics").lower()
        if fmt not in _EPISODE_METADATA_FORMATS:
            raise ConfigError(
                f"{where}.format must be one of {sorted(_EPISODE_METADATA_FORMATS)}, got {fmt!r}"
            )
        frame = str(entry.get("frame") or "first").lower()
        if frame != "first":
            raise ConfigError(
                f"{where}.frame must be 'first' (one matrix per episode), got {frame!r}"
            )
        reference_frame = str(entry.get("reference_frame") or "world").strip()
        if not reference_frame:
            raise ConfigError(f"{where}.reference_frame must be a non-empty frame name")
        specs[column] = EpisodeMetadataSpec(
            column=column, input=field.strip(), format=fmt, frame=frame,
            reference_frame=reference_frame,
        )
    return specs


def _mapping(raw: Any, where: str, allowed: set[str] | None = None) -> dict[str, Any]:
    """Normalise keys (``-input`` / ``Input`` -> ``input``) and reject typos."""

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where} must be a mapping, got {type(raw).__name__}")
    out = {str(key).lstrip("-").strip().lower(): value for key, value in raw.items()}
    if allowed is not None:
        unknown = sorted(set(out) - allowed)
        if unknown:
            raise ConfigError(f"{where}: unknown keys {unknown}; allowed: {sorted(allowed)}")
    return out


def _ops(raw: Any, where: str, *, allow_temporal: bool) -> tuple[OpSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError(f"{where}.transforms must be a list")
    ops: list[OpSpec] = []
    for i, item in enumerate(raw):
        params = _mapping(item, f"{where}.transforms[{i}]")
        op = params.pop("op", None)
        if not isinstance(op, str) or not op:
            raise ConfigError(f"{where}.transforms[{i}]: missing 'op'")
        if op in TEMPORAL_TRANSFORM_OPS:
            if not allow_temporal:
                raise ConfigError(
                    f"{where}.transforms[{i}]: {op!r} is temporal and only allowed on "
                    "the feature, not on one of its inputs"
                )
        elif op not in TRANSFORM_OPS:
            available = sorted(TRANSFORM_OPS | TEMPORAL_TRANSFORM_OPS)
            raise ConfigError(f"{where}.transforms[{i}]: unknown op {op!r}; available: {available}")
        ops.append((op, params))
    return tuple(ops)


def _inputs(raw: Any, where: str) -> tuple[InputSpec, ...]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        raise ConfigError(f"{where}.input must be a field name or a non-empty list")
    inputs: list[InputSpec] = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            inputs.append(InputSpec(item.strip()))
            continue
        entry = _mapping(item, f"{where}.input[{i}]", {"field", "input", "source", "transforms"})
        field = entry.get("field") or entry.get("input") or entry.get("source")
        if not isinstance(field, str) or not field.strip():
            raise ConfigError(f"{where}.input[{i}]: missing 'field'")
        ops = _ops(entry.get("transforms"), f"{where}.input[{i}]", allow_temporal=False)
        inputs.append(InputSpec(field.strip(), ops))
    return tuple(inputs)


def _names(value: Any, where: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(name for item in value for name in _names(item, where))
    raise ConfigError(f"{where}.key_name must contain strings, got {type(value).__name__}")


def _shape(raw: Any, where: str) -> tuple[int, ...] | None:
    if raw is None:
        return None
    dims = [raw] if isinstance(raw, int) else raw
    if not isinstance(dims, (list, tuple)) or not dims or not all(
        isinstance(dim, int) and dim > 0 for dim in dims
    ):
        raise ConfigError(f"{where}.shape must be a non-empty list of positive ints, got {raw!r}")
    return tuple(dims)


def _feature_transform(raw: Any, where: str) -> FeatureTransform:
    entry = _mapping(raw, where, _TRANSFORM_KEYS)

    output = entry.get("output")
    if not isinstance(output, str) or not output.strip():
        raise ConfigError(f"{where}: 'output' must be a non-empty feature name")
    output = output.strip()
    if output in _RESERVED_FEATURES:
        raise ConfigError(f"{where}: {output!r} is a reserved LeRobot column")

    inputs_raw = [entry[key] for key in ("input", "inputs", "source", "sources") if key in entry]
    if not inputs_raw:
        raise ConfigError(f"{where}: 'input' is required")
    if len(inputs_raw) > 1:
        raise ConfigError(f"{where}: use only one of input/inputs/source/sources")
    inputs = _inputs(inputs_raw[0], where)

    combine = str(entry.get("combine") or ("concat" if len(inputs) > 1 else "first")).lower()
    if combine not in _COMBINE_MODES:
        raise ConfigError(f"{where}.combine must be one of {sorted(_COMBINE_MODES)}, got {combine!r}")

    axis = entry.get("axis", 0)
    if not isinstance(axis, int) or isinstance(axis, bool):
        raise ConfigError(f"{where}.axis must be an integer, got {axis!r}")
    if axis != 0 and combine == "first":
        raise ConfigError(f"{where}.axis is only used by combine concat/stack, not first")

    key_name = entry.get("key_name", entry.get("names"))

    dtype = entry.get("dtype")
    if dtype is not None:
        dtype = str(dtype)
        if dtype in _NON_NUMERIC_DTYPES:
            raise ConfigError(f"{where}.dtype {dtype!r} is not a numeric feature")
        try:
            np.dtype(dtype)
        except TypeError as exc:
            raise ConfigError(f"{where}.dtype {dtype!r} is not a numpy dtype") from exc

    return FeatureTransform(
        output=output,
        inputs=inputs,
        combine=combine,
        transforms=_ops(entry.get("transforms"), where, allow_temporal=True),
        key_name=_names(key_name, where) if key_name is not None else None,
        dtype=dtype,
        shape=_shape(entry.get("shape"), where),
        axis=axis,
    )


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc

    if path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ConfigError("PyYAML is required for YAML configs") from exc
        payload = yaml.safe_load(text)

    payload = _mapping(payload, "config", _TOP_KEYS)
    paths = _mapping(payload.get("paths"), "paths", _PATHS_KEYS)
    if not paths.get("source_root"):
        raise ConfigError("paths.source_root is required")

    dataset = _mapping(payload.get("dataset"), "dataset", _DATASET_KEYS)
    if not dataset.get("repo_id"):
        raise ConfigError("dataset.repo_id is required")
    adapter = str(dataset.get("adapter") or "lerobot_v3")
    if adapter != "lerobot_v3":
        raise ConfigError(f"dataset.adapter must be 'lerobot_v3', got {adapter!r}")

    output = _mapping(payload.get("output"), "output", _OUTPUT_KEYS)
    output["mode"] = str(output.get("mode") or "copy")
    if output["mode"] not in {"copy", "inplace"}:
        raise ConfigError(f"output.mode must be 'copy' or 'inplace', got {output['mode']!r}")

    raw_transforms = payload.get("transforms")
    if not isinstance(raw_transforms, list) or not raw_transforms:
        raise ConfigError("transforms must be a non-empty list")
    transforms = [_feature_transform(item, f"transforms[{i}]") for i, item in enumerate(raw_transforms)]

    outputs = [spec.output for spec in transforms]
    if len(set(outputs)) != len(outputs):
        raise ConfigError(f"duplicate output feature in {outputs}")

    return {
        "paths": paths,
        "dataset": dataset,
        "output": output,
        "transforms": transforms,
        "episode_metadata": _episode_metadata(payload.get("episode_metadata")),
    }


# ---------------------------------------------------------------- dataset paths


def resolve_dataset_root(paths: Mapping[str, Any], dataset: Mapping[str, Any]) -> Path:
    """Locate the LeRobot dataset directory described by ``dataset``."""

    if dataset.get("root"):
        root = Path(str(dataset["root"])).expanduser()
        if not (root / "meta" / "info.json").is_file():
            raise ConfigError(f"dataset.root {root} has no meta/info.json")
        return root

    base = Path(str(paths["source_root"])).expanduser()
    if dataset.get("subdir"):
        base = base / str(dataset["subdir"])
    if not base.is_dir():
        raise ConfigError(f"dataset directory does not exist: {base}")

    repo_id = str(dataset["repo_id"])
    names = [repo_id, repo_id.removeprefix("lerobot_")]
    if dataset.get("name"):
        names.append(str(dataset["name"]))

    searched: list[str] = []
    for name in dict.fromkeys(names):
        candidate = base / name
        searched.append(str(candidate))
        if (candidate / "meta" / "info.json").is_file():
            return candidate

    # Fall back to a unique substring match: repo ids often carry a prefix
    # ("lerobot_") that the on-disk directory does not.
    available = sorted(
        path for path in base.iterdir()
        if path.is_dir() and (path / "meta" / "info.json").is_file()
    )
    hits = [path for path in available if any(name in path.name or path.name in name for name in names)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise ConfigError(f"dataset {repo_id!r} is ambiguous under {base}: {[p.name for p in hits]}")
    raise ConfigError(
        f"dataset {repo_id!r} not found under {base}; searched {searched}; "
        f"available: {[p.name for p in available]}"
    )


def resolve_output_root(
    paths: Mapping[str, Any], dataset: Mapping[str, Any], output: Mapping[str, Any],
    *, source: Path, in_place: bool, override: str | None,
) -> Path:
    if in_place or output.get("mode") == "inplace":
        return source
    if override:
        return Path(override).expanduser()
    if output.get("root"):
        return Path(str(output["root"])).expanduser()
    if not paths.get("curated_root"):
        raise ConfigError("paths.curated_root is required unless --in-place is used")
    return Path(str(paths["curated_root"])).expanduser() / str(dataset.get("name") or dataset["repo_id"])


# ------------------------------------------------------------------ dataset IO


def read_info(root: Path) -> dict[str, Any]:
    info_path = root / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {info_path}: {exc}") from exc
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v3"):
        raise ConfigError(f"{root} is {version or 'unknown version'}, expected v3.0")
    return info


def copy_dataset(source: Path, target: Path) -> None:
    """Hard link when possible, copy otherwise.

    Rewrites go through a temporary file + rename, so the links never leak
    changes back into the source dataset.
    """

    LOGGER.info("copying dataset %s -> %s", source, target)
    for path in sorted(source.rglob("*")):
        destination = target / path.relative_to(source)
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, destination)
        except OSError:
            shutil.copy2(path, destination)


def _write_parquet(table: pa.Table, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="snappy", use_dictionary=True)
    os.replace(tmp, path)


def _write_json(data: Mapping[str, Any], path: Path) -> None:
    """Write JSON via rename.

    ``copy_dataset`` hard-links files, so writing ``meta/info.json`` in place
    would also edit the source dataset's inode. Replacing the file breaks the
    link and leaves the source untouched.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------- transforms


def resolve_field(name: str, features: Mapping[str, Any], aliases: Mapping[str, str]) -> str:
    """Map a config field name to a dataset feature key.

    ``obs.ee_pose_left`` (EgoVerse source name) becomes
    ``observation.state.ee_pose_left``; exact names win, a unique suffix match
    is accepted, anything else is an error.
    """

    name = aliases.get(name, name)
    if name in features:
        return name

    candidates: list[str] = []

    def add(candidate: str) -> None:
        if candidate in features and candidate not in candidates:
            candidates.append(candidate)

    if name.startswith("obs."):
        rest = name[len("obs.") :]
        add("observation.state." + rest)
        add("observation." + rest)
    if name.startswith("state."):
        add("observation.state." + name[len("state.") :])
    add("observation.state." + name)
    add("observation." + name)
    candidates.extend(feature for feature in features if feature.endswith("." + name))

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ConfigError(f"unknown input field {name!r}; available features: {sorted(features)}")
    raise ConfigError(f"ambiguous input field {name!r}; matches {sorted(set(candidates))}")


def _column_values(table: pa.Table, name: str, feature: Mapping[str, Any]) -> np.ndarray:
    dtype = feature.get("dtype")
    if dtype in _NON_NUMERIC_DTYPES:
        raise ConfigError(f"input {name!r} is {dtype!r}; only numeric features can be transformed")
    shape = tuple(feature.get("shape") or (1,))
    array = np.asarray(table.column(name).combine_chunks().to_pylist(), dtype=np.dtype(dtype))
    return array.reshape((len(array),) + shape)


def _episode_runs(episode_index: Sequence[int]) -> list[tuple[int, int, int]]:
    """Return ``(episode, start, stop)`` runs of one data file."""

    values = np.asarray(list(episode_index), dtype=np.int64)
    if values.size == 0:
        return []
    boundaries = np.r_[0, np.flatnonzero(np.diff(values)) + 1, values.size]
    runs = [(int(values[a]), int(a), int(b)) for a, b in zip(boundaries[:-1], boundaries[1:])]
    if len({episode for episode, _, _ in runs}) != len(runs):
        raise ConfigError("an episode is split into several runs inside one data file")
    return runs


def _lookahead_targets(episode_index: Sequence[int], lookahead: int) -> np.ndarray:
    targets = np.arange(len(episode_index))
    if lookahead <= 0:
        return targets
    for _, start, stop in _episode_runs(episode_index):
        rows = np.arange(start, stop)
        targets[start:stop] = np.minimum(rows + lookahead, stop - 1)
    return targets


def compute_feature(
    table: pa.Table,
    spec: FeatureTransform,
    features: Mapping[str, Any],
    aliases: Mapping[str, str],
    *,
    limit: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute one output column and its ``info.json`` feature entry."""

    resolved = [(resolve_field(item.field, features, aliases), item) for item in spec.inputs]
    arrays = [_column_values(table, name, features[name]) for name, _ in resolved]

    temporal = [(op, params) for op, params in spec.transforms if op in TEMPORAL_TRANSFORM_OPS]
    lookahead = max((int(params.get("lookahead", 1)) for _, params in temporal), default=0)
    if lookahead < 0:
        raise ConfigError(f"{spec.output!r}: lookahead must be >= 0")
    targets = _lookahead_targets(table.column("episode_index").to_pylist(), lookahead)
    value_ops = [(op, params) for op, params in spec.transforms if op not in TEMPORAL_TRANSFORM_OPS]

    rows = table.num_rows if limit is None else min(limit, table.num_rows)
    values: list[np.ndarray] = []
    try:
        for row in range(rows):
            target = int(targets[row])
            items = []
            for (_, input_spec), array in zip(resolved, arrays):
                value = array[target]
                for op, params in input_spec.transforms:
                    value = apply_transform(op, value, params)
                items.append(np.atleast_1d(value))

            combined = (
                np.concatenate(items, axis=spec.axis) if spec.combine == "concat"
                else np.stack(items, axis=spec.axis) if spec.combine == "stack"
                else items[0]
            )
            for op, params in value_ops:
                combined = apply_transform(op, combined, params)
            values.append(np.asarray(combined))
    except Exception as exc:
        raise ConfigError(f"{spec.output!r}: transform failed: {type(exc).__name__}: {exc}") from exc

    shapes = {value.shape for value in values}
    if len(shapes) > 1:
        raise ConfigError(f"{spec.output!r}: rows produce inconsistent shapes {sorted(shapes)}")
    array = np.stack(values) if values else np.zeros((0, 1))
    if array.ndim == 1:
        array = array.reshape(-1, 1)

    shape = tuple(int(dim) for dim in array.shape[1:])
    if spec.shape is not None and tuple(spec.shape) != shape:
        raise ConfigError(
            f"{spec.output!r}: transforms produce shape {list(shape)}, "
            f"config declares {list(spec.shape)}"
        )

    dtype = spec.dtype or np.dtype(array.dtype).name
    array = array.astype(np.dtype(dtype), copy=False)

    names = spec.key_name
    existing = features.get(spec.output)
    if names is None and existing and tuple(existing.get("shape") or ()) == shape:
        names = tuple(existing["names"]) if existing.get("names") else None

    expected = int(np.prod(shape))
    if names is not None and len(names) != expected:
        raise ConfigError(
            f"{spec.output!r}: key_name has {len(names)} entries for shape {list(shape)} "
            f"({expected} values)"
        )

    feature: dict[str, Any] = {"dtype": np.dtype(dtype).name, "shape": list(shape)}
    if names is not None:
        feature["names"] = list(names)
    return array, feature


def _hf_column(
    name: str, feature: Mapping[str, Any], array: np.ndarray
) -> tuple[pa.Field, pa.ChunkedArray, Mapping[bytes, bytes] | None]:
    """Build the Arrow column/field exactly like ``datasets`` would."""

    hf_features = get_hf_features_from_features(
        {name: {"dtype": feature["dtype"], "shape": tuple(feature["shape"])}}
    )
    payload = array.reshape(-1).tolist() if tuple(feature["shape"]) == (1,) else array.tolist()
    built = hf_datasets.Dataset.from_dict({name: payload}, features=hf_features).with_format("arrow")[:]
    return built.schema.field(name), built.column(name), built.schema.metadata


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _pose_to_matrix(pose: np.ndarray) -> np.ndarray:
    """``[x, y, z, qw, qx, qy, qz]`` (camera_to_world) -> 4x4 homogeneous T_wc."""

    pose = np.asarray(pose, dtype=np.float64).reshape(-1)
    if pose.size != 7:
        raise ConfigError(f"episode metadata input must be a [7] pose, got shape {pose.shape}")
    w, x, y, z = pose[3:7]
    norm = math.sqrt(float(w * w + x * x + y * y + z * z))
    if norm == 0.0:
        raise ConfigError("episode metadata input has a zero quaternion")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    matrix[:3, 3] = pose[:3]
    return matrix


def _resolve_metadata_input(
    field: str,
    transforms: Sequence[FeatureTransform],
    features: Mapping[str, Any],
    aliases: Mapping[str, str],
) -> str:
    """An episode-metadata input may be produced by this run or already exist."""

    if field in {spec.output for spec in transforms}:
        return field
    return resolve_field(field, features, aliases)


def _table_array(table: pa.Table, field: str) -> np.ndarray:
    values = table.column(field).to_pylist()
    try:
        return np.asarray(values, dtype=np.float64)
    except ValueError as exc:
        raise ConfigError(f"{field!r} is not a rectangular numeric column: {exc}") from exc


# ----------------------------------------------------------------------- main


def _rewrite_data_files(
    root: Path,
    transforms: Sequence[FeatureTransform],
    info: dict[str, Any],
    aliases: Mapping[str, str],
    episode_metadata: Mapping[str, EpisodeMetadataSpec] = {},
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[int, dict[str, np.ndarray]]],
    dict[str, dict[int, list[float]]],
]:
    data_files = sorted((root / "data").rglob("*.parquet"))
    if not data_files:
        raise ConfigError(f"no data parquet files under {root / 'data'}")

    features = info["features"]
    new_features: dict[str, dict[str, Any]] = {}
    per_episode: dict[str, dict[int, dict[str, np.ndarray]]] = {
        spec.output: {} for spec in transforms
    }
    metadata_values: dict[str, dict[int, list[float]]] = {
        column: {} for column in episode_metadata
    }

    previous_last: int | None = None
    for path in data_files:
        table = pq.read_table(path)
        episodes = table.column("episode_index").to_pylist()
        first, last = int(episodes[0]), int(episodes[-1])
        if previous_last is not None and first <= previous_last:
            raise ConfigError(
                f"data files are not in episode order ({path} starts with episode {first}); "
                "episodes spanning files are not supported"
            )
        previous_last = last

        # Compute everything from the file as it was before this run.
        columns = [(spec, *compute_feature(table, spec, features, aliases)) for spec in transforms]
        runs = _episode_runs(episodes)
        for spec, array, feature in columns:
            new_features[spec.output] = feature
            for episode, start, stop in runs:
                per_episode[spec.output][episode] = compute_episode_stats(
                    {"value": array[start:stop]},
                    {"value": {"dtype": feature["dtype"], "shape": tuple(feature["shape"])}},
                )["value"]

        if episode_metadata:
            produced = {spec.output: array for spec, array, _ in columns}
            for column, spec in episode_metadata.items():
                resolved = _resolve_metadata_input(spec.input, transforms, features, aliases)
                pose = produced[resolved] if resolved in produced else _table_array(table, resolved)
                for episode, start, _ in runs:
                    if episode in metadata_values[column]:
                        continue  # first frame of the first file carrying the episode
                    metadata_values[column][episode] = _pose_to_matrix(pose[start]).reshape(-1).tolist()

        original = table
        hf_info = json.loads((table.schema.metadata or {}).get(b"huggingface", b"{}"))
        for spec, array, feature in columns:
            field, column, metadata = _hf_column(spec.output, feature, array)
            if spec.output in table.column_names:
                table = table.set_column(table.column_names.index(spec.output), field, column)
            else:
                table = table.append_column(field, column)
            hf_new = json.loads((metadata or {}).get(b"huggingface", b"{}"))
            hf_info.setdefault("info", {}).setdefault("features", {})[spec.output] = (
                hf_new["info"]["features"][spec.output]
            )

        # Only the configured outputs may change; any other column (e.g. extra
        # metadata added by the producer) must survive byte-for-byte.
        _assert_untouched(original, table, {spec.output for spec in transforms}, path)

        schema_metadata = dict(table.schema.metadata or {})
        schema_metadata[b"huggingface"] = json.dumps(hf_info).encode("utf-8")
        _write_parquet(table.replace_schema_metadata(schema_metadata), path)
        LOGGER.info("rewrote %s (%d rows, %d features)", path, table.num_rows, len(columns))

    return new_features, per_episode, metadata_values


def _assert_untouched(
    before: pa.Table, after: pa.Table, allowed: set[str], path: Path
) -> None:
    """Fail if a column outside ``allowed`` is missing or altered.

    ``info.json`` / ``meta/episodes`` may carry producer-specific columns
    (quality flags, video timestamps, …). The rewrite must only replace the
    configured outputs, ``stats/<output>/*`` and the calibration columns;
    everything else is carried over unchanged.  ``camera_intrinsics/*`` columns
    are listed in ``allowed`` because they are intentionally migrated into
    ``calibration``.
    """

    lost = (set(before.column_names) - set(after.column_names)) - allowed
    if lost:
        raise ConfigError(f"{path}: rewrite would drop columns {sorted(lost)}")

    keep = [name for name in before.column_names if name not in allowed]
    if not after.select(keep).equals(before.select(keep)):
        raise ConfigError(
            f"{path}: rewrite altered columns outside {sorted(allowed)}: "
            f"{[name for name in keep if not after.column(name).equals(before.column(name))]}"
        )


def _camera_features(info: Mapping[str, Any]) -> dict[str, tuple[int, int, int]]:
    shapes: dict[str, tuple[int, int, int]] = {}
    for name, feature in (info.get("features") or {}).items():
        if isinstance(feature, Mapping) and feature.get("dtype") in {"image", "video"}:
            shape = feature.get("shape")
            if isinstance(shape, (list, tuple)) and len(shape) == 3:
                shapes[name] = tuple(int(value) for value in shape)
    return shapes


def _calibration_camera(
    column: str, prefix: str, cameras: Mapping[str, tuple[int, int, int]], where: str
) -> tuple[str, int, int]:
    """Resolve ``camera_intrinsics/<cam>`` to the image feature and its size."""

    suffix = column[len(prefix):]
    feature = f"observation.images.{suffix}"
    if feature not in cameras:
        raise ConfigError(
            f"{where}: {column!r} has no matching image feature {feature!r} in info.json"
        )
    height, width = cameras[feature][:2]
    return feature, width, height


def _intrinsics_entry(values: Any, width: int, height: int, where: str) -> dict[str, Any]:
    if (
        not isinstance(values, list)
        or len(values) != 8
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in values
        )
    ):
        raise ConfigError(
            f"{where}: camera_intrinsics must be 8 finite numbers "
            "[fx, fy, cx, cy, k1, k2, p1, p2]"
        )
    return {
        "camera_intrinsics": [float(value) for value in values] + [0.0],
        "name": list(_INTRINSICS_NAMES),
        "image_width": width,
        "image_height": height,
    }


def _extrinsics_entry(
    values: Any, reference_frame: str, where: str
) -> dict[str, Any]:
    matrix = np.asarray(values, dtype=float)
    if matrix.shape != (16,) or not np.isfinite(matrix).all():
        raise ConfigError(f"{where}: extrinsics must be 16 finite floats")
    matrix = matrix.reshape(4, 4)
    return {
        "reference_frame": reference_frame,
        "transform_direction": "camera_to_reference",
        "translation_unit": "m",
        "rotation_matrix": matrix[:3, :3].tolist(),
        "translation_vector": matrix[:3, 3].tolist(),
    }


def _sync_hf_calibration(table: pa.Table, dropped: Sequence[str]) -> pa.Table:
    """Keep an optional Hugging Face schema description in sync."""

    metadata = dict(table.schema.metadata or {})
    raw = metadata.get(b"huggingface")
    if not raw:
        return table
    hf = json.loads(raw)
    features = hf.setdefault("info", {}).setdefault("features", {})
    for name in dropped:
        features.pop(name, None)
    features["calibration"] = {"dtype": "string", "_type": "Value"}
    features["calibration_version"] = {"dtype": "int32", "_type": "Value"}
    metadata[b"huggingface"] = json.dumps(hf).encode("utf-8")
    return table.replace_schema_metadata(metadata)


def _update_episode_stats(
    root: Path,
    per_episode: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    info: Mapping[str, Any],
    metadata_values: Mapping[str, Mapping[int, list[float]]] = {},
    episode_metadata: Mapping[str, EpisodeMetadataSpec] = {},
) -> None:
    from ego2lerobot.calibration import CameraBinding, validate_calibration

    targets = set(per_episode)
    shapes = _camera_features(info)
    bindings = {name: CameraBinding(name, shape) for name, shape in shapes.items()}
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        original = pq.read_table(path)
        table = original
        episode_ids = [int(index) for index in table.column("episode_index").to_pylist()]

        for name, by_episode in per_episode.items():
            missing = [index for index in episode_ids if index not in by_episode]
            if missing:
                raise ConfigError(f"episodes {missing} have no stats for feature {name!r}")

            stale = [column for column in table.column_names if column.startswith(f"stats/{name}/")]
            table = table.drop_columns(stale)

            sample = by_episode[episode_ids[0]]
            keys = [key for key in _STAT_ORDER if key in sample]
            keys += [key for key in sorted(sample) if key not in keys]

            for key in keys:
                values = [np.ravel(by_episode[index][key]).tolist() for index in episode_ids]
                arrow_type = pa.list_(pa.int64()) if key == "count" else pa.list_(pa.float64())
                table = table.append_column(f"stats/{name}/{key}", pa.array(values, type=arrow_type))

        intrinsics_columns = [
            column for column in table.column_names if column.startswith(_INTRINSICS_PREFIX)
        ]
        has_calibration = "calibration" in table.column_names
        if intrinsics_columns or metadata_values or has_calibration:
            rows = []
            for row_index, episode in enumerate(episode_ids):
                if has_calibration:
                    text = table.column("calibration")[row_index].as_py()
                    row = {} if not text else json.loads(text)
                    if not isinstance(row, dict):
                        raise ConfigError(f"{path}: calibration must be a JSON object")
                else:
                    row = {}
                for column in intrinsics_columns:
                    camera, width, height = _calibration_camera(
                        column, _INTRINSICS_PREFIX, shapes, path
                    )
                    row.setdefault(camera, {})
                    row[camera].update(
                        _intrinsics_entry(
                            table.column(column)[row_index].as_py(), width, height,
                            f"{path}:{column}",
                        )
                    )
                for column, by_episode in metadata_values.items():
                    spec = episode_metadata.get(column)
                    if spec is None:
                        raise ConfigError(f"missing episode_metadata spec for {column!r}")
                    values = by_episode.get(episode)
                    if values is None:
                        raise ConfigError(f"episodes {episode} have no {column!r} value")
                    camera, _, _ = _calibration_camera(
                        column, _EXTRINSICS_PREFIX, shapes, path
                    )
                    entry = _extrinsics_entry(values, spec.reference_frame, f"{path}:{column}")
                    item = row.setdefault(camera, {})
                    extrinsics = item.setdefault("camera_extrinsics", [])
                    extrinsics[:] = [
                        pose for pose in extrinsics
                        if pose.get("reference_frame") != entry["reference_frame"]
                    ]
                    extrinsics.append(entry)
                validate_calibration(row, bindings)
                rows.append(row)

            dropped = intrinsics_columns + [
                column for column in metadata_values if column in table.column_names
            ]
            table = table.drop_columns(dropped)
            encoded = [
                json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                for row in rows
            ]
            for name, array in (
                ("calibration", pa.array(encoded, type=pa.string())),
                ("calibration_version", pa.array([1] * len(rows), type=pa.int32())),
            ):
                if name in table.column_names:
                    table = table.set_column(table.column_names.index(name), name, array)
                else:
                    table = table.append_column(name, array)
            table = _sync_hf_calibration(table, dropped)

        # Only stats/<output>/* and the calibration columns may change; the
        # migrated camera_intrinsics/* columns are intentionally dropped.
        allowed = {
            column
            for column in original.column_names
            if any(column.startswith(f"stats/{name}/") for name in targets)
        }
        allowed |= set(intrinsics_columns)
        allowed |= set(metadata_values)
        allowed |= {"calibration", "calibration_version"}
        _assert_untouched(original, table, allowed, path)
        _write_parquet(table, path)


def _assert_tree_preserved(source: Path, destination: Path) -> None:
    """Every file of the source dataset must still exist in the destination.

    Guards against metadata the adapter does not model (producer-specific
    ``meta`` files, videos, annotations, …) being dropped by the copy step.
    """

    def files(root: Path) -> set[str]:
        return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}

    missing = sorted(files(source) - files(destination))
    if missing:
        raise ConfigError(f"{destination}: copy is missing source files {missing}")


def run(
    config_path: str | Path,
    *,
    in_place: bool = False,
    output_root: str | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)
    transforms: Sequence[FeatureTransform] = config["transforms"]
    episode_metadata: Mapping[str, EpisodeMetadataSpec] = config["episode_metadata"]
    dataset = config["dataset"]

    source = resolve_dataset_root(config["paths"], dataset)
    info = read_info(source)
    aliases = {str(key): str(value) for key, value in (dataset.get("aliases") or {}).items()}

    robot_type = dataset.get("robot_type")
    if robot_type and info.get("robot_type") and robot_type != info["robot_type"]:
        LOGGER.warning(
            "dataset.robot_type %r differs from info.json %r; info.json is kept",
            robot_type, info["robot_type"],
        )

    for spec in transforms:
        resolved = [resolve_field(item.field, info["features"], aliases) for item in spec.inputs]
        LOGGER.info("plan: %s = %s(%s)", spec.output, spec.combine, ", ".join(resolved))
    for column, spec in episode_metadata.items():
        LOGGER.info(
            "plan: calibration %s = %s pose of %s frame (4x4 T_wc -> %s)",
            column, spec.frame,
            _resolve_metadata_input(spec.input, transforms, info["features"], aliases),
            spec.reference_frame,
        )

    if dry_run:
        data_files = sorted((source / "data").rglob("*.parquet"))
        if not data_files:
            raise ConfigError(f"no data parquet files under {source / 'data'}")
        table = pq.read_table(data_files[0])
        for spec in transforms:
            array, feature = compute_feature(
                table, spec, info["features"], aliases, limit=8
            )
            LOGGER.info(
                "%s: dtype=%s shape=%s names=%s first row=%s",
                spec.output, feature["dtype"], feature["shape"],
                "yes" if "names" in feature else "no",
                np.array2string(array[0], precision=4) if len(array) else "-",
            )
        return {"source": str(source), "dry_run": True}

    destination = resolve_output_root(
        config["paths"], dataset, config["output"],
        source=source, in_place=in_place, override=output_root,
    )
    if destination != source:
        if destination.exists() and any(destination.iterdir()):
            if not force:
                raise ConfigError(f"output {destination} already exists; pass --force to replace it")
            LOGGER.info("removing existing output %s", destination)
            shutil.rmtree(destination)
        copy_dataset(source, destination)

    new_features, per_episode, metadata_values = _rewrite_data_files(
        destination, transforms, info, aliases, episode_metadata
    )

    info["features"].update(new_features)
    _write_json(info, destination / "meta" / "info.json")

    stats_path = destination / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    for name, by_episode in per_episode.items():
        if not by_episode:
            LOGGER.warning("feature %r has no episodes; skipping dataset stats", name)
            continue
        merged = aggregate_stats([{"value": by_episode[i]} for i in sorted(by_episode)])["value"]
        stats[name] = _jsonable(merged)
        LOGGER.info(
            "%s: %d episode(s), min=%s max=%s count=%s",
            name, len(by_episode),
            np.array2string(np.asarray(merged["min"]), precision=4, threshold=8),
            np.array2string(np.asarray(merged["max"]), precision=4, threshold=8),
            merged["count"],
        )
    _write_json(stats, stats_path)

    _update_episode_stats(destination, per_episode, info, metadata_values, episode_metadata)
    if destination != source:
        _assert_tree_preserved(source, destination)

    return {
        "source": str(source),
        "output": str(destination),
        "features": {
            name: {"dtype": feature["dtype"], "shape": feature["shape"]}
            for name, feature in new_features.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lerobot_transform_feature",
        description="Add concat/reshape-derived features to a LeRobot v3 dataset.",
    )
    parser.add_argument("config", help="YAML or JSON config file")
    parser.add_argument("--in-place", action="store_true",
                        help="edit the source dataset instead of copying it")
    parser.add_argument("--output-root", help="explicit output dataset directory")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing output dataset directory")
    parser.add_argument("--dry-run", action="store_true",
                        help="resolve fields and preview the first rows without writing")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level), format="[transform] %(message)s")

    try:
        summary = run(
            args.config,
            in_place=args.in_place,
            output_root=args.output_root,
            force=args.force,
            dry_run=args.dry_run,
        )
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return 2

    LOGGER.info("done: %s", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
