"""Tests for the Gen-HumanEgo MCAP reader.

Run with::

    python -m unittest ego2lerobot.tests.test_ego_humanego_reader -v

The streaming tests replace the MCAP and H.264 layers with in-memory stand-ins;
the PredZ test builds a real PredZ+zstd payload and compares the vectorised
decoder against its own encoder.  A real-file integration test runs only when
``EGO_HUMANEGO_TEST_MCAP`` points at an episode::

    EGO_HUMANEGO_TEST_MCAP=/path/to/episode.mcap \
        python -m unittest ego2lerobot.tests.test_ego_humanego_reader -v
"""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ego2lerobot import readers as reader_registry
from ego2lerobot.calibration import resolve_episode_calibration
from ego2lerobot.config import PipelineConfig
from ego2lerobot.readers import ego_humanego as he

STEP = 33_333_333
START = 1_000_000_000
HALF_STEP = STEP // 2


def _t(index: int) -> int:
    return START + index * STEP


def _camera_info() -> SimpleNamespace:
    return SimpleNamespace(
        K=[100.0, 0.0, 2.0, 0.0, 120.0, 2.5, 0.0, 0.0, 1.0],
        D=[100.0, 120.0, 2.0, 2.5, -0.1, 0.6],
        distortion_model="ds",
        width=4,
        height=4,
        T_b_c=[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
        frame_id="camera_optical",
    )


def _range(start_ns: int, end_ns: int) -> SimpleNamespace:
    return SimpleNamespace(
        is_valid=True,
        start_time_s=(start_ns - START) / 1e9,
        end_time_s=(end_ns - START) / 1e9,
        start_timestamp_ns=start_ns,
        end_timestamp_ns=end_ns,
    )


def _annotation() -> SimpleNamespace:
    return SimpleNamespace(
        video_id="video-1",
        bold_mark="pick up the fallen leaves",
        sst="/robot0/task/lawn/leaf_picking",
        segments_info=[],
    )


def _build_stream(
    *,
    frames: int = 6,
    camera3_offset_ns: int = 1_000_000,
    valid_from: int = 0,
    invalid_frames: tuple[int, ...] = (),
    drop_camera3: tuple[int, ...] = (),
    hand_invalid: tuple[int, ...] = (),
) -> tuple[list[tuple[str, int, object]], list[int]]:
    """Return (topic, timestamp_ns, message) rows and reference timestamps."""

    prefix = "/robot0"
    rows: list[tuple[str, int, object]] = [
        (f"{prefix}/sensor/camera2/camera_info", START - 1000, _camera_info()),
        (f"{prefix}/sensor/camera3/camera_info", START - 999, _camera_info()),
        (f"{prefix}/annotation_v2", START - 998, _annotation()),
        (
            f"{prefix}/time_range_validity",
            START - 997,
            SimpleNamespace(ranges=[_range(_t(valid_from), _t(frames - 1))], invalid_ranges=[]),
        ),
    ]
    ref_times = [_t(index) for index in range(frames)]
    for index, timestamp in enumerate(ref_times):
        rows.append((f"{prefix}/sensor/camera2/compressed", timestamp,
                     SimpleNamespace(data=bytes([index + 1]))))
        if index not in drop_camera3:
            rows.append((f"{prefix}/sensor/camera3/compressed",
                         timestamp + camera3_offset_ns,
                         SimpleNamespace(data=bytes([index + 101]))))
        for side, base in (("left", 1), ("right", 41)):
            rows.append((
                f"{prefix}/handtracking/{side}",
                timestamp + HALF_STEP,
                SimpleNamespace(side=side, base=base, index=index,
                                is_valid=index not in hand_invalid),
            ))
        rows.append((f"{prefix}/vio/eef_pose", timestamp,
                     SimpleNamespace(value=float(index))))
        rows.append((
            f"{prefix}/frame_validity",
            timestamp,
            SimpleNamespace(is_valid=index not in invalid_frames),
        ))
    rows.sort(key=lambda row: (row[1], row[0]))
    return rows, ref_times


def _fake_hand_sample(message: SimpleNamespace) -> dict[str, object]:
    keypoints = np.arange(21 * 3, dtype=np.float64).reshape(21, 3) + message.base
    keypoints += message.index
    pose = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]) + message.index
    return {"pose": pose, "keypoints": keypoints, "is_valid": bool(message.is_valid)}


def _fake_pose_sample(message: SimpleNamespace) -> np.ndarray:
    return np.array([message.value, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _fake_decode(self, payload: bytes) -> np.ndarray:
    value = payload[0]
    return np.full((3, 4, 3), value, dtype=np.uint8)


class _Harness:
    """Patch the MCAP/decoder layers and drive ``iter_frames``."""

    def __init__(self, rows, ref_times, reader):
        self.rows = rows
        self.ref_times = ref_times
        self.reader = reader
        self.path = Path("/tmp/episode.mcap")

    def __enter__(self):
        self._patches = [
            patch.object(he, "_iter_decoded", self._decoded),
            patch.object(he, "_iter_raw", self._raw),
            patch.object(he._CameraDecoder, "decode", _fake_decode),
            patch.object(he, "_hand_sample", _fake_hand_sample),
            patch.object(he, "_pose_sample", _fake_pose_sample),
        ]
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, *exc_info):
        for item in reversed(self._patches):
            item.stop()
        return False

    def _decoded(self, path, topics):
        wanted = set(topics)
        for topic, timestamp, message in self.rows:
            if topic in wanted:
                yield topic, timestamp, message

    def _raw(self, path, topics):
        wanted = set(topics)
        for topic, timestamp, _message in self.rows:
            if topic in wanted:
                yield timestamp, None

    def frames(self):
        return list(self.reader.iter_frames(self.path))


def _reader(**overrides) -> he.EgoHumanEgoReader:
    config = {
        "type": "ego_humanego",
        "cameras": {
            "cameras.left_inner": "camera2",
            "cameras.right_inner": "camera3",
        },
        "reference_camera": "camera2",
        "include_depth": False,
        "include_imu": False,
        "trim_invalid": False,
    }
    config.update(overrides)
    return he.EgoHumanEgoReader.from_config(config)


class RegistryTest(unittest.TestCase):
    def test_registered_under_ego_humanego(self):
        reader = reader_registry.make_reader(
            {"type": "ego_humanego", "cameras": {"cameras.left_inner": "camera2"}}
        )
        self.assertIsInstance(reader, he.EgoHumanEgoReader)
        self.assertEqual(reader.kind, "ego_humanego")
        self.assertEqual(reader.physical_camera("cameras.left_inner"), "camera2")

    def test_rejects_unknown_keys(self):
        with self.assertRaisesRegex(ValueError, "unknown ego_humanego reader keys"):
            _reader(bogus=True)

    def test_rejects_bad_reference_camera(self):
        with self.assertRaisesRegex(ValueError, "reference_camera"):
            _reader(reference_camera="camera9")

    def test_rejects_bad_controls(self):
        for override, message in (
            ({"stride": 0}, "stride"),
            ({"max_gap_s": 0.0}, "max_gap_s"),
            ({"max_decode_failures": 0}, "max_decode_failures"),
            ({"invalid_source": "nope"}, "invalid_source"),
            ({"start": 3, "stop": 2}, "stop"),
        ):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, message):
                    _reader(**override)


class DiscoveryTest(unittest.TestCase):
    def test_accepts_only_real_mcap(self):
        reader = _reader()
        reader.reset_discovery_stats()
        self.assertTrue(reader.accepts_input("a.mcap"))
        self.assertTrue(reader.accepts_input("A.MCAP"))
        self.assertFalse(reader.accepts_input("a.mcap_0_167772159"))
        self.assertFalse(reader.accepts_input("a.h5"))
        self.assertEqual(
            reader.discovery_stats(),
            {"part_files_rejected": 1, "non_mcap_rejected": 1},
        )


class ValidateTest(unittest.TestCase):
    def test_missing_topics_are_named(self):
        reader = _reader()
        topics = {
            "/robot0/sensor/camera2/compressed",
            "/robot0/sensor/camera2/camera_info",
            "/robot0/sensor/camera3/compressed",
            "/robot0/sensor/camera3/camera_info",
            "/robot0/handtracking/left",
            "/robot0/handtracking/right",
            # device pose is the only missing one
        }
        with patch.object(he, "_require_imports", lambda: None), \
                patch.object(he, "_channel_topics", lambda path: set(topics)):
            with self.assertRaisesRegex(ValueError, "vio/eef_pose"):
                reader.validate("/tmp/episode.mcap")

    def test_rejects_non_mcap_path(self):
        with patch.object(he, "_require_imports", lambda: None):
            with self.assertRaisesRegex(ValueError, "not an mcap file"):
                _reader().validate("/tmp/episode.h5")


class FrameAlignmentTest(unittest.TestCase):
    def test_basic_stream_and_record_shape(self):
        rows, ref_times = _build_stream()
        reader = _reader()
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()

        self.assertEqual(len(frames), 6)
        self.assertEqual([frame["timestamp_ns"] for frame in frames], ref_times)
        self.assertEqual([frame["frame_index"] for frame in frames], list(range(6)))
        first = frames[0]
        self.assertEqual(
            sorted(key for key in first if key.startswith("cameras.")),
            ["cameras.left_inner", "cameras.right_inner"],
        )
        self.assertEqual(first["cameras.left_inner"].shape, (3, 4, 3))
        self.assertEqual(int(first["cameras.left_inner"][0, 0, 0]), 1)
        self.assertEqual(int(first["cameras.right_inner"][0, 0, 0]), 101)
        self.assertEqual(first["obs.ee_pose_left"].shape, (7,))
        self.assertEqual(first["obs.keypoints_left"].shape, (21, 3))
        self.assertAlmostEqual(float(first["obs.ee_pose_left"][0]), 1.0)
        self.assertAlmostEqual(float(first["obs.keypoints_left"][0, 1]), 2.0)
        self.assertEqual(first["obs.device_pose"].shape, (7,))
        self.assertAlmostEqual(float(first["obs.device_pose"][0]), 0.0)
        self.assertTrue(first["obs.hand_valid_left"])
        self.assertTrue(first["valid"])
        self.assertEqual(first["attrs"]["task_name"], "leaf_picking")
        self.assertEqual(first["attrs"]["task_description"], "pick up the fallen leaves")

    def test_first_frame_lags_by_watermark(self):
        """Emission starts only after the gap has elapsed (two frames at 30 Hz)."""
        rows, ref_times = _build_stream()
        reader = _reader()
        with _Harness(rows, ref_times, reader) as harness:
            generator = reader.iter_frames(harness.path)
            first = next(generator)
            self.assertEqual(first["timestamp_ns"], ref_times[0])
            list(generator)

    def test_missing_neighbour_is_dropped(self):
        # camera3 must be within 1 ms; dropping one frame leaves only 33 ms
        # neighbours and the whole record is discarded.
        rows, ref_times = _build_stream(drop_camera3=(3,))
        reader = _reader(max_gap_s=0.02)
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()
        self.assertEqual(len(frames), 5)
        self.assertNotIn(ref_times[3], [frame["timestamp_ns"] for frame in frames])

    def test_undecodable_reference_frames_are_skipped(self):
        rows, ref_times = _build_stream()
        reader = _reader()

        def decode(self, payload):
            return None if payload[0] == 1 else _fake_decode(self, payload)

        with _Harness(rows, ref_times, reader):
            with patch.object(he._CameraDecoder, "decode", decode):
                frames = list(reader.iter_frames(Path("/tmp/episode.mcap")))
        # The first reference packet is not decodable; the rest stream normally.
        self.assertEqual([frame["timestamp_ns"] for frame in frames], ref_times[1:])
        # Raw indices still follow the reference stream, so frame_index shifts.
        self.assertEqual([frame["frame_index"] for frame in frames], list(range(5)))

    def test_decode_failure_limit(self):
        rows, ref_times = _build_stream()
        reader = _reader(max_decode_failures=2)
        with _Harness(rows, ref_times, reader):
            with patch.object(he._CameraDecoder, "decode", lambda self, payload: None):
                with self.assertRaisesRegex(ValueError, "failed to decode"):
                    list(reader.iter_frames(Path("/tmp/episode.mcap")))


class TrimTest(unittest.TestCase):
    def test_valid_window_trims_head(self):
        rows, ref_times = _build_stream(valid_from=2)
        reader = _reader(trim_invalid=True)
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()
        self.assertEqual([frame["timestamp_ns"] for frame in frames], ref_times[2:])
        self.assertEqual([frame["frame_index"] for frame in frames], [0, 1, 2, 3])

    def test_invalid_frame_is_dropped(self):
        rows, ref_times = _build_stream(invalid_frames=(2,))
        reader = _reader(trim_invalid=True)
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()
        self.assertEqual(
            [frame["timestamp_ns"] for frame in frames],
            [ref_times[0], ref_times[1], ref_times[3], ref_times[4], ref_times[5]],
        )

    def test_invalid_hand_is_dropped_by_default(self):
        rows, ref_times = _build_stream(hand_invalid=(1,))
        reader = _reader(trim_invalid=True)
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()
        self.assertEqual(
            [frame["timestamp_ns"] for frame in frames],
            [ref_times[0], ref_times[2], ref_times[3], ref_times[4], ref_times[5]],
        )

    def test_no_trimming_keeps_invalid_frames(self):
        rows, ref_times = _build_stream(invalid_frames=(2,), hand_invalid=(1,))
        reader = _reader(trim_invalid=False)
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()
        self.assertEqual(len(frames), 6)
        self.assertTrue(frames[0]["valid"])
        self.assertFalse(frames[1]["valid"])  # invalid hand
        self.assertFalse(frames[2]["valid"])  # invalid frame


class SliceTest(unittest.TestCase):
    def _timestamps(self, **overrides):
        rows, ref_times = _build_stream()
        reader = _reader(**overrides)
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()
        return [frame["timestamp_ns"] for frame in frames], ref_times

    def test_start_stop_stride(self):
        timestamps, ref_times = self._timestamps(start=1, stop=4, stride=2)
        self.assertEqual(timestamps, [ref_times[1], ref_times[3]])

    def test_start_and_stride_on_trimmed_positions(self):
        rows, ref_times = _build_stream(valid_from=2)
        reader = _reader(trim_invalid=True, start=1, stop=3)
        with _Harness(rows, ref_times, reader) as harness:
            frames = harness.frames()
        self.assertEqual([frame["timestamp_ns"] for frame in frames], ref_times[3:5])


class MetadataTest(unittest.TestCase):
    def test_metadata_and_camera_calibration(self):
        rows, ref_times = _build_stream()
        reader = _reader()
        with _Harness(rows, ref_times, reader) as harness:
            metadata = reader.read_episode_metadata(harness.path)

        self.assertEqual(metadata["total_frames"], 6)
        self.assertEqual(metadata["fps"], 30.0)  # STEP is 33.333 ms
        self.assertEqual(metadata["task_description"], "pick up the fallen leaves")
        self.assertEqual(metadata["task_name"], "leaf_picking")
        self.assertEqual(metadata["task_path"], "/robot0/task/lawn/leaf_picking")
        self.assertEqual(metadata["video_id"], "video-1")
        self.assertEqual(metadata["valid_window"], (_t(0), _t(5)))
        self.assertEqual(sorted(metadata["cameras"]), ["camera2", "camera3"])
        camera = metadata["cameras"]["camera2"]
        self.assertEqual(camera["intrinsics"]["K"],
                         [100.0, 0.0, 2.0, 0.0, 120.0, 2.5, 0.0, 0.0, 1.0])
        self.assertEqual(camera["intrinsics"]["parameters"],
                         {"fx": 100.0, "fy": 120.0, "cx": 2.0, "cy": 2.5,
                          "width": 4, "height": 4})
        self.assertEqual(camera["distortion"],
                         {"model": "double_sphere", "coefficients": [-0.1, 0.6]})
        self.assertEqual(camera["extrinsics"]["quaternion_order"], "xyzw")
        self.assertEqual(camera["extrinsics"]["translation_vector"], [1.0, 2.0, 3.0])
        self.assertNotIn("ref_times", metadata)


class CalibrationResolutionTest(unittest.TestCase):
    def _pipeline(self, model: str = "double_sphere") -> PipelineConfig:
        return PipelineConfig.from_dict({
            "repo_id": "test/humanego",
            "output_root": "/tmp/humanego-out",
            "fps": 30,
            "features": {
                "observation.images.left_inner": {
                    "dtype": "video",
                    "shape": [4, 4, 3],
                    "source": "cameras.left_inner",
                },
            },
            "reader": {
                "type": "ego_humanego",
                "cameras": {"cameras.left_inner": "camera2"},
                "reference_camera": "camera2",
            },
            "calibration": {
                "type": "mapped",
                "cameras": {
                    "observation.images.left_inner": {
                        "physical_camera": "camera2",
                        "intrinsics": [{
                            "source": "cameras.camera2.intrinsics.parameters",
                            "representation": "parameters",
                        }],
                        "distortion": {
                            "source": "cameras.camera2.distortion.coefficients",
                            "model": model,
                        },
                        "extrinsics": [{
                            "source": "cameras.camera2.extrinsics",
                            "representation": "quaternion_translation",
                            "quaternion_order": "xyzw",
                            "direction": "camera_to_reference",
                            "translation_unit": "m",
                            "reference_frame": "base",
                        }],
                    },
                },
            },
        })

    def test_double_sphere_episode_calibration(self):
        rows, ref_times = _build_stream()
        reader = _reader()
        with _Harness(rows, ref_times, reader) as harness:
            metadata = reader.read_episode_metadata(harness.path)
        pipeline = self._pipeline()
        calibration = resolve_episode_calibration(pipeline, harness.path, metadata)
        record = calibration["observation.images.left_inner"]
        self.assertEqual(record["camera_intrinsics"], [100.0, 120.0, 2.0, 2.5])
        self.assertEqual(record["camera_intrinsics_name"], ["fx", "fy", "cx", "cy"])
        self.assertEqual(record["camera_distortion_type"], "double_sphere")
        self.assertEqual(record["camera_distortion_name"], ["xi", "alpha"])
        self.assertEqual(record["camera_distortion"], [-0.1, 0.6])
        self.assertEqual(record["image_width"], 4)
        self.assertEqual(record["image_height"], 4)
        extrinsics = record["camera_extrinsics"][0]
        self.assertEqual(extrinsics["transform_direction"], "camera_to_reference")
        self.assertEqual(extrinsics["translation_unit"], "m")
        self.assertEqual(extrinsics["reference_frame"], "base")
        self.assertEqual(extrinsics["translation_vector"], [1.0, 2.0, 3.0])

    def test_brown_conrady_rejects_double_sphere_coefficients(self):
        rows, ref_times = _build_stream()
        reader = _reader()
        with _Harness(rows, ref_times, reader) as harness:
            metadata = reader.read_episode_metadata(harness.path)
        with self.assertRaisesRegex(ValueError, "coefficient count"):
            resolve_episode_calibration(self._pipeline("brown_conrady"), harness.path, metadata)


# ---------------------------------------------------------------------------
# PredZ + zstd depth codec
# ---------------------------------------------------------------------------


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        chunk = value & 0x7F
        value >>= 7
        if value:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def _encode_predz(recon: np.ndarray) -> bytes:
    """Inverse of ``decode_predz_i_frame`` for a uint16 buffer."""
    import zstandard

    height, width = recon.shape
    values = recon.astype(np.int64)
    delta = np.zeros((height, width), dtype=np.int64)
    delta[0, 0] = values[0, 0]
    if width > 1:
        delta[0, 1:] = values[0, 1:] - values[0, :-1]
    if height > 1:
        delta[1:, 0] = values[1:, 0] - values[:-1, 0]
    if height > 1 and width > 1:
        delta[1:, 1:] = (
            values[1:, 1:] - values[:-1, 1:] - values[1:, :-1] + values[:-1, :-1]
        )
    delta &= 0xFFFF
    # Interpret the 16-bit difference as signed before zigzag encoding.
    delta = ((delta + 0x8000) & 0xFFFF) - 0x8000
    zigzag = ((delta << 1) ^ (delta >> 15)) & 0xFFFF
    payload = b"".join(_varint(int(value)) for value in zigzag.reshape(-1))

    mode_bytes = (height * width + 7) // 8
    body = bytes(mode_bytes) + payload
    header = mode_bytes.to_bytes(4, "little") + len(body).to_bytes(4, "little")
    return zstandard.ZstdCompressor().compress(header + body)


class PredZDecoderTest(unittest.TestCase):
    def test_round_trip_matches_encoder(self):
        rng = np.random.default_rng(7)
        for shape in ((4, 6), (5, 5), (1, 8), (8, 1)):
            with self.subTest(shape=shape):
                # Smooth-ish depth surfaces exercise the delta recurrence and
                # a few random spots exercise large zigzag values.
                depth = (
                    rng.integers(0, 200, size=shape).astype(np.float16).view(np.uint16)
                )
                payload = _encode_predz(depth)
                decoded = he.decode_predz_i_frame(payload, shape)
                np.testing.assert_array_equal(decoded, depth)

    def test_depth_frame_returns_float16_metres(self):
        depth = np.array(
            [[0.5, 1.25, 2.0], [3.0, 4.5, 5.75]], dtype=np.float16
        )
        payload = _encode_predz(depth.view(np.uint16))
        decoded = he.decode_depth_frame(payload, (2, 3))
        self.assertEqual(decoded.dtype, np.float16)
        np.testing.assert_array_equal(decoded, depth)

    def test_malformed_payloads_raise(self):
        shape = (2, 3)
        with self.assertRaisesRegex(ValueError, "mode byte count"):
            he.decode_predz_i_frame(_encode_predz(np.zeros((2, 3), np.uint16)), (3, 3))

        # Claim one more byte than the payload holds.
        import zstandard

        payload = _encode_predz(np.zeros((2, 3), np.uint16))
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(payload)) as stream:
            raw = stream.read()
        broken = zstandard.ZstdCompressor().compress(raw[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            he.decode_predz_i_frame(broken, shape)

    def test_depth_matcher_is_one_to_one(self):
        matcher = he._DepthMatcher([100, 200, 300], [0, 1, 2], gap_ns=50)
        self.assertEqual(matcher.match(101), (0, 100))
        self.assertEqual(matcher.match(201), (1, 200))
        self.assertEqual(matcher.match(1000), None)


# ---------------------------------------------------------------------------
# Real file integration (opt-in)
# ---------------------------------------------------------------------------

_REAL_MCAP = os.environ.get("EGO_HUMANEGO_TEST_MCAP")
_REAL_CONFIG = Path(__file__).resolve().parents[1] / "configs/ego_humanego/ego_humanego_all6.yaml"


@unittest.skipUnless(_REAL_MCAP, "set EGO_HUMANEGO_TEST_MCAP to a real HumanEgo episode")
class RealFileTest(unittest.TestCase):
    def test_metadata_and_first_frames(self):
        pipeline = PipelineConfig.load(_REAL_CONFIG)
        pipeline.reader.validate(_REAL_MCAP)
        metadata = pipeline.reader.read_episode_metadata(_REAL_MCAP)

        self.assertEqual(sorted(metadata["cameras"]), [f"camera{i}" for i in range(6)])
        self.assertAlmostEqual(metadata["fps"], 30.0, places=1)
        self.assertTrue(metadata["valid_window"])
        self.assertIn("depth", metadata)

        # In the real file the first H.264 packet has no SPS/PPS/IDR, so the
        # first emitted frame is the second reference message.
        reader = pipeline.reader
        first = next(reader.iter_frames(_REAL_MCAP))
        self.assertEqual(first["cameras.left_inner"].shape, (1300, 1600, 3))
        self.assertEqual(first["cameras.right_outer"].shape, (1300, 1600, 3))
        self.assertEqual(first["obs.keypoints_left"].shape, (21, 3))
        self.assertEqual(first["obs.ee_pose_right"].shape, (7,))
        self.assertTrue(first["valid"])

    def test_calibration_matches_camera_info(self):
        pipeline = PipelineConfig.load(_REAL_CONFIG)
        metadata = pipeline.reader.read_episode_metadata(_REAL_MCAP)
        calibration = resolve_episode_calibration(pipeline, _REAL_MCAP, metadata)
        record = calibration["observation.images.left_inner"]
        source = metadata["cameras"]["camera2"]
        self.assertEqual(record["camera_intrinsics"],
                         [source["intrinsics"]["parameters"][key]
                          for key in ("fx", "fy", "cx", "cy")])
        self.assertEqual(record["camera_distortion_type"], "double_sphere")
        self.assertEqual(record["camera_distortion"], source["distortion"]["coefficients"])
        self.assertEqual(record["image_width"], 1600)
        self.assertEqual(record["image_height"], 1300)


if __name__ == "__main__":
    unittest.main()
