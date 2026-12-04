"""Non-LeRobot sidecar directories: ``depth/`` and ``imu/``.

Some readers produce data that LeRobot v3 cannot represent as a feature (for
example float16 depth maps, or high-rate IMU samples).  Those streams are
written next to ``data/`` and ``videos/`` at the dataset root:

``depth/``
    ``depth.parquet`` with ``timestamp_ns`` (int64), ``frame_index`` (int32)
    and ``data`` (binary).  New datasets store the published PredZ+zstd
    payload unchanged (``_meta.json``: ``"storage": "predz_i_frame_zstd"``)
    and decode on read; datasets written before this change store a
    zstd-compressed little-endian float16 ``[H, W]`` array instead (no
    ``storage`` field, treated as ``"zstd_float16"``).  ``_meta.json`` also
    records shape, codec and calibration.
``imu/``
    ``imu.parquet`` with ``timestamp_ns`` and the six IMU channels;
    ``_meta.json`` records units and the covered time window.

LeRobot's ``aggregate_datasets`` only copies ``data``, ``videos`` and ``meta``,
so :func:`aggregate_auxiliary` merges these directories explicitly.  They stay
out of ``meta/info.json`` so the dataset remains readable by LeRobot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Sequence

AUXILIARY_DIRS = ("depth", "imu")

_DEPTH_META = "depth.parquet"
_DEPTH_INFO = "_meta.json"

#: ``data`` holds the published PredZ+zstd payload (decoded on read).
DEPTH_STORAGE_PREDZ = "predz_i_frame_zstd"
#: ``data`` holds a zstd-compressed little-endian float16 array (legacy).
DEPTH_STORAGE_LEGACY = "zstd_float16"


def _depth_storage(meta: dict[str, Any]) -> str:
    value = meta.get("storage")
    return str(value) if value else DEPTH_STORAGE_LEGACY


def read_depth_frames(root: str | Path) -> Iterator[dict[str, Any]]:
    """Yield ``{"episode_index", "frame_index", "timestamp_ns", "depth"}``.

    ``depth`` is a float16 ``(H, W)`` array in metres.  Both storage formats
    written by the converter are supported: raw PredZ+zstd payloads (decoded
    with the reader's vectorised decoder) and legacy zstd-compressed float16
    arrays.
    """
    import numpy as np
    import pyarrow.parquet as pq

    root = Path(root)
    directory = root / "depth"
    meta = _read_json(directory / _DEPTH_INFO)
    shape = tuple(int(value) for value in meta["shape"])
    storage = _depth_storage(meta)
    if storage == DEPTH_STORAGE_PREDZ:
        from ego2lerobot.readers.ego_humanego import decode_depth_frame
    elif storage == DEPTH_STORAGE_LEGACY:
        import zstandard

        decompressor = zstandard.ZstdDecompressor()
    else:
        raise ValueError(f"unsupported depth storage {storage!r} in {directory}")

    table = pq.read_table(directory / _DEPTH_META)
    names = set(table.schema.names)
    for row in table.to_pylist():
        if storage == DEPTH_STORAGE_PREDZ:
            depth = decode_depth_frame(row["data"], shape)
        else:
            raw = decompressor.decompress(row["data"])
            depth = np.frombuffer(raw, dtype="<f2").reshape(shape)
        yield {
            "episode_index": row.get("episode_index"),
            "frame_index": row["frame_index"],
            "timestamp_ns": row["timestamp_ns"],
            "depth": depth,
        }


def read_imu(root: str | Path) -> dict[str, Any]:
    """Return the IMU table as numpy columns plus its metadata."""
    import pyarrow.parquet as pq

    root = Path(root)
    directory = root / "imu"
    table = pq.read_table(directory / "imu.parquet")
    columns = {
        name: table[name].to_numpy(zero_copy_only=False)
        for name in table.schema.names
    }
    return {
        "meta": _read_json(directory / "_meta.json"),
        "columns": columns,
        "num_rows": table.num_rows,
    }


def aggregate_auxiliary(roots: Sequence[str | Path], staging: str | Path) -> None:
    """Merge ``depth/`` and ``imu/`` from per-task roots into an aggregate.

    Each source row gains an ``episode_index`` column offset by the number of
    episodes in the preceding roots, matching LeRobot's episode renumbering.
    A directory is only merged when at least one source has it; if some sources
    do, all of them must, so a partially written run is reported loudly.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    roots = [Path(root) for root in roots]
    staging = Path(staging)
    for name in AUXILIARY_DIRS:
        present = [name in _children(root) for root in roots]
        if not any(present):
            continue
        missing = [str(root) for root, has in zip(roots, present) if not has]
        if missing:
            raise ValueError(
                f"auxiliary '{name}' is missing from some datasets; "
                f"cannot aggregate partial sidecars: {missing}"
            )
        if name == "depth":
            storages = {
                _depth_storage(_read_json(root / name / _DEPTH_INFO))
                for root in roots
            }
            if len(storages) > 1:
                raise ValueError(
                    "depth sidecars mix storage formats, so one _meta.json "
                    f"cannot describe them all: {sorted(storages)}; "
                    "re-convert the older datasets"
                )
        tables = []
        offset = 0
        frame_count = 0
        first_meta = None
        for root in roots:
            table = pq.read_table(root / name / f"{name}.parquet")
            total = _episode_count(root)
            if "episode_index" in table.schema.names:
                episodes = table["episode_index"].cast(pa.int32()) + pa.scalar(
                    offset, type=pa.int32()
                )
            else:
                episodes = pa.array([offset] * table.num_rows, type=pa.int32())
            table = table.append_column("episode_index", episodes)
            tables.append(table)
            frame_count += table.num_rows
            offset += total
            if first_meta is None:
                first_meta = _read_json(root / name / "_meta.json")

        merged = pa.concat_tables(tables)
        directory = staging / name
        directory.mkdir(parents=True, exist_ok=True)
        pq.write_table(merged, directory / f"{name}.parquet", compression="zstd")

        meta = dict(first_meta or {})
        meta["episode_count"] = offset
        meta["frame_count"] = frame_count
        (directory / "_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


# --------------------------------------------------------------------- helpers


def _children(root: Path) -> set[str]:
    try:
        return {path.name for path in root.iterdir() if path.is_dir()}
    except OSError:
        return set()


def _episode_count(root: Path) -> int:
    try:
        info = _read_json(root / "meta/info.json")
        value = int(info.get("total_episodes", 0))
    except (OSError, ValueError, TypeError):
        return 0
    return max(value, 0)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = ["AUXILIARY_DIRS", "aggregate_auxiliary", "read_depth_frames", "read_imu"]
