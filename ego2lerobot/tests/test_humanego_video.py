from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import av
except ImportError:
    av = None


@unittest.skipIf(av is None, "PyAV is required")
class HumanEgoVideoTest(unittest.TestCase):
    def make_packets(self, *, cabac="1"):
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height = 64, 48
        encoder.pix_fmt = "yuv420p"
        encoder.time_base = Fraction(1, 30)
        encoder.options = {
            "tune": "zerolatency", "g": "30", "threads": "1", "x264-params": f"cabac={cabac}"
        }
        packets = []
        for index in range(5):
            rgb = np.full((48, 64, 3), 20 + 30 * index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            packets.extend(bytes(packet) for packet in encoder.encode(frame))
        packets.extend(bytes(packet) for packet in encoder.encode())
        self.assertEqual(len(packets), 5)
        return packets

    def test_copy_preserves_pre_roll_and_selected_pixels(self):
        from ego2lerobot.convert.humanego_video import CopyCamera

        with TemporaryDirectory() as root:
            track = CopyCamera(Path(root) / "video.mp4", fps=30)
            self.addCleanup(track.close)
            expected = []
            for index, data in enumerate(self.make_packets()):
                sample = track.decode(data)
                if 1 <= index <= 3:
                    track.select(sample)
                    expected.append(sample.decoded.to_ndarray(format="rgb24"))
            track.flush()
            self.assertEqual(track.finish(3, (48, 64, 3)), 1 / 30)

            with av.open(str(track.path)) as container:
                frames = list(container.decode(video=0))
            self.assertEqual(len(frames), 4)
            self.assertTrue(frames[0].key_frame)
            for index, (frame, rgb) in enumerate(zip(frames[1:], expected, strict=True), start=1):
                self.assertEqual(frame.pts * frame.time_base, Fraction(index, 30))
                np.testing.assert_array_equal(frame.to_ndarray(format="rgb24"), rgb)

    def test_copy_rejects_gaps_repeated_frames_and_missing_pre_roll(self):
        from ego2lerobot.convert.humanego_video import CopyCamera, StreamCopyUnavailable

        packets = self.make_packets()
        with TemporaryDirectory() as root:
            for next_index in (0, 2):
                track = CopyCamera(Path(root) / str(next_index) / "video.mp4", fps=30)
                try:
                    samples = [track.decode(data) for data in packets]
                    track.select(samples[0])
                    with self.assertRaisesRegex(StreamCopyUnavailable, "skips or repeats"):
                        track.select(samples[next_index])
                finally:
                    track.close()
            track = CopyCamera(Path(root) / "missing.mp4", fps=30)
            with self.assertRaisesRegex(StreamCopyUnavailable, "lacks an IDR"):
                track.decode(packets[1])

    def test_copy_can_seek_across_parameter_sets_updated_at_an_idr(self):
        from ego2lerobot.convert.humanego_video import CopyCamera, _NAL_START

        first, second = self.make_packets(), self.make_packets(cabac="0")
        self.assertNotEqual(_NAL_START.split(first[0])[2], _NAL_START.split(second[0])[2])
        with TemporaryDirectory() as root:
            track = CopyCamera(Path(root) / "video.mp4", fps=30)
            try:
                for data in first + second:
                    sample = track.decode(data)
                    track.select(sample)
                expected = sample.decoded.to_ndarray(format="rgb24")
                track.flush()
                self.assertEqual(track.finish(10, (48, 64, 3)), 0)
            finally:
                track.close()
            with av.open(str(track.path)) as container:
                stream = container.streams.video[0]
                self.assertEqual(stream.codec_context.codec_tag, "avc3")
                container.seek(int(Fraction(9, 30) / stream.time_base), stream=stream)
                decoded = list(container.decode(video=0))
            self.assertEqual(len(decoded), 5)
            np.testing.assert_array_equal(decoded[-1].to_ndarray(format="rgb24"), expected)

    def test_rgb_fallback_writes_every_frame_with_a_small_queue(self):
        from ego2lerobot.convert.humanego_video import EpisodeVideoEncoder

        with TemporaryDirectory() as root:
            writer = EpisodeVideoEncoder(Path(root), 30, {"g": "30", "threads": "1"}, queue_size=1)
            try:
                writer.start_episode(["camera"], Path(root))
                for offset in (0, 70, 140):
                    writer.feed_frame("camera", np.full((48, 64, 3), offset, dtype=np.uint8))
                path, stats = writer.finish_episode()["camera"]
            finally:
                writer.close()
            self.assertIsNotNone(stats)
            with av.open(str(path)) as container:
                frames = list(container.decode(video=0))
            self.assertEqual(len(frames), 3)
            for index, frame in enumerate(frames):
                self.assertEqual(frame.pts * frame.time_base, Fraction(index, 30))
