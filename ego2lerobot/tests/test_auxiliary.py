"""Tests for the depth/ and imu/ sidecar directories.

Run with::

    python -m unittest ego2lerobot.tests.test_auxiliary -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ego2lerobot.auxiliary import (
    AUXILIARY_DIRS,
    aggregate_auxiliary,
    read_depth_frames,
    read_imu,
)

SHAPE = (2, 3)


def _write_depth(
    root: Path,
    rows: list[tuple[int, int, np.ndarray]],
    *,
    storage: str = "legacy",
) -> None:
    """Write a depth sidecar; ``storage="legacy"`` omits the storage field."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    from ego2lerobot.tests.test_ego_humanego_reader import _encode_predz

    directory = root / "depth"
    directory.mkdir(parents=True, exist_ok=True)
    if storage == "predz":
        payloads = [
            _encode_predz(row[2].astype(np.float16).view(np.uint16)) for row in rows
        ]
        extra = {"storage": "predz_i_frame_zstd"}
    else:
        import zstandard

        compressor = zstandard.ZstdCompressor(level=3)
        payloads = [
            compressor.compress(row[2].astype("<f2").tobytes()) for row in rows
        ]
        extra = {}
    table = pa.table({
        "timestamp_ns": pa.array([row[0] for row in rows], type=pa.int64()),
        "frame_index": pa.array([row[1] for row in rows], type=pa.int32()),
        "data": pa.array(payloads, type=pa.binary()),
    })
    pq.write_table(table, directory / "depth.parquet")
    (directory / "_meta.json").write_text(json.dumps({
        "codec": "predz_i_frame_zstd",
        "dtype": "float16",
        "unit": "m",
        "shape": list(SHAPE),
        "frame_count": len(rows),
        **extra,
    }))


def _write_imu(root: Path, rows: list[tuple[int, float]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = root / "imu"
    directory.mkdir(parents=True, exist_ok=True)
    timestamps = [row[0] for row in rows]
    values = [row[1] for row in rows]
    table = pa.table({
        "timestamp_ns": pa.array(timestamps, type=pa.int64()),
        "angular_velocity_x": pa.array(values, type=pa.float64()),
        "angular_velocity_y": pa.array(values, type=pa.float64()),
        "angular_velocity_z": pa.array(values, type=pa.float64()),
        "linear_acceleration_x": pa.array(values, type=pa.float64()),
        "linear_acceleration_y": pa.array(values, type=pa.float64()),
        "linear_acceleration_z": pa.array(values, type=pa.float64()),
    })
    pq.write_table(table, directory / "imu.parquet")
    (directory / "_meta.json").write_text(json.dumps({
        "source_topic": "/robot0/sensor/imu",
        "unit": "rad/s, m/s^2",
        "count": len(rows),
    }))


def _write_info(root: Path, episodes: int) -> None:
    import json

    directory = root / "meta"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "info.json").write_text(json.dumps({"total_episodes": episodes}))


def _depth(value: float) -> np.ndarray:
    return np.full(SHAPE, value, dtype=np.float16)


class AuxiliaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_read_depth_and_imu_round_trip(self):
        first = self.root / "first"
        _write_depth(first, [(10, 0, _depth(0.5)), (20, 1, _depth(1.5))])
        _write_imu(first, [(10, 1.0), (20, 2.0), (30, 3.0)])

        frames = list(read_depth_frames(first))
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0]["timestamp_ns"], 10)
        self.assertEqual(frames[0]["frame_index"], 0)
        self.assertEqual(frames[0]["depth"].dtype, np.float16)
        self.assertEqual(frames[0]["depth"].shape, SHAPE)
        np.testing.assert_array_equal(frames[1]["depth"], _depth(1.5))

        imu = read_imu(first)
        self.assertEqual(imu["num_rows"], 3)
        np.testing.assert_array_equal(imu["columns"]["timestamp_ns"], [10, 20, 30])
        np.testing.assert_array_equal(imu["columns"]["linear_acceleration_z"], [1.0, 2.0, 3.0])
        self.assertEqual(imu["meta"]["source_topic"], "/robot0/sensor/imu")

    def test_read_depth_predz_storage(self):
        root = self.root / "predz"
        _write_depth(
            root, [(10, 0, _depth(0.5)), (20, 1, _depth(1.5))], storage="predz"
        )
        frames = list(read_depth_frames(root))
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0]["depth"].dtype, np.float16)
        np.testing.assert_array_equal(frames[0]["depth"], _depth(0.5))
        np.testing.assert_array_equal(frames[1]["depth"], _depth(1.5))

    def test_aggregate_refuses_mixed_depth_storage(self):
        first = self.root / "first"
        second = self.root / "second"
        _write_info(first, 1)
        _write_info(second, 1)
        _write_depth(first, [(10, 0, _depth(1.0))], storage="legacy")
        _write_depth(second, [(20, 0, _depth(2.0))], storage="predz")

        staging = self.root / "aggregate"
        staging.mkdir()
        with self.assertRaisesRegex(ValueError, "storage formats"):
            aggregate_auxiliary([first, second], staging)

    def test_aggregate_offsets_episode_index(self):
        first = self.root / "first"
        second = self.root / "second"
        _write_info(first, 2)
        _write_info(second, 1)
        _write_depth(first, [(10, 0, _depth(1.0)), (20, 1, _depth(1.0))])
        _write_depth(second, [(30, 0, _depth(2.0))])
        _write_imu(first, [(10, 1.0)])
        _write_imu(second, [(20, 2.0)])

        staging = self.root / "aggregate"
        staging.mkdir()
        aggregate_auxiliary([first, second], staging)

        depth = list(read_depth_frames(staging))
        self.assertEqual([row["episode_index"] for row in depth], [0, 0, 2])
        self.assertEqual([row["frame_index"] for row in depth], [0, 1, 0])
        np.testing.assert_array_equal(depth[2]["depth"], _depth(2.0))

        imu = read_imu(staging)
        self.assertEqual(imu["num_rows"], 2)
        np.testing.assert_array_equal(
            imu["columns"]["episode_index"], [0, 2]
        )
        self.assertEqual(imu["meta"]["episode_count"], 3)
        self.assertEqual(imu["meta"]["frame_count"], 2)

        self.assertEqual(sorted(p.name for p in staging.iterdir()), sorted(AUXILIARY_DIRS))

    def test_aggregate_refuses_partial_sidecars(self):
        first = self.root / "first"
        second = self.root / "second"
        _write_info(first, 1)
        _write_info(second, 1)
        _write_depth(first, [(10, 0, _depth(1.0))])

        staging = self.root / "aggregate"
        staging.mkdir()
        with self.assertRaisesRegex(ValueError, "missing from some datasets"):
            aggregate_auxiliary([first, second], staging)
        # A failed depth merge must not leave a half-written imu directory.
        self.assertFalse((staging / "depth").exists())
        self.assertFalse((staging / "imu").exists())

    def test_no_sidecars_is_a_no_op(self):
        first = self.root / "first"
        second = self.root / "second"
        _write_info(first, 1)
        _write_info(second, 1)

        staging = self.root / "aggregate"
        staging.mkdir()
        aggregate_auxiliary([first, second], staging)
        self.assertEqual(list(staging.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
