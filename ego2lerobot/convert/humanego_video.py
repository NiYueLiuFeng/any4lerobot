"""Packet-copy and RGB streaming writers for HumanEgo conversion."""

import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import av

from ego2lerobot.readers.ego_humanego import _to_rgb


_NAL_START = re.compile(rb"\x00\x00(?:\x00)?\x01")


class StreamCopyUnavailable(ValueError):
    """The normal reader and encoder are needed for this episode."""


def copy_video_sources(pipeline):
    """Bind each video feature to one unmodified camera on the current frame."""
    sources = {}
    for key, spec in pipeline.mapping.features.items():
        if spec.dtype != "video":
            continue
        if (
            len(spec.sources) != 1
            or spec.sources[0].name not in pipeline.reader.cameras
            or spec.sources[0].transforms
            or spec.lookahead_frames
            or spec.combine != "first"
            or len(spec.shape or ()) != 3
            or spec.shape[2] != 3
            or any(
                t.op != "as_image"
                or t.params.get("dtype", "uint8") != "uint8"
                or t.params.get("channel_order", "HWC") != "HWC"
                for t in spec.transforms
            )
        ):
            return {}
        sources[key] = spec.sources[0].name
    if len(sources) != len(pipeline.reader.cameras) or set(sources.values()) != set(pipeline.reader.cameras):
        return {}
    return sources


@dataclass
class _CameraFrame:
    index: int
    data: bytes
    idr: bool
    decoded: av.VideoFrame


class CopyCamera:
    """Validate access units with the decoder and mux only the selected run."""

    def __init__(self, path: Path, fps: int):
        self.path = path
        self.time_base = Fraction(1, fps)
        self.decoder = av.CodecContext.create("h264", "r")
        self.index = 0
        self.first_selected = None
        self.last_selected = None
        self.written = 0
        self.parameter_sets = {}
        self.format = None
        self.prefix = []
        self.prefix_bytes = 0
        # Bound startup buffering. Long trims can use the normal streaming path.
        self.prefix_limit = 2 * fps
        self.container = None
        self.stream = None

    def decode(self, data: bytes) -> _CameraFrame:
        data = bytes(data)
        nal_units = _NAL_START.split(data)
        if nal_units[0] or len(nal_units) == 1:
            raise StreamCopyUnavailable("camera packets are not Annex B H.264")
        idr = False
        parameter_sets = {}
        for unit in nal_units[1:]:
            if not unit:
                raise StreamCopyUnavailable("empty H.264 NAL unit")
            kind = unit[0] & 31
            idr |= kind == 5
            if kind in (7, 8):
                if parameter_sets.setdefault(kind, unit) != unit:
                    raise StreamCopyUnavailable("a packet contains multiple H.264 parameter sets of one type")
        if self.index == 0 and (not idr or parameter_sets.keys() != {7, 8}):
            raise StreamCopyUnavailable("the initial packet lacks an IDR with SPS and PPS")
        if any(self.parameter_sets.get(kind) != unit for kind, unit in parameter_sets.items()):
            if not idr or parameter_sets.keys() != {7, 8}:
                raise StreamCopyUnavailable("H.264 parameter sets changed outside a complete IDR")
            self.parameter_sets = parameter_sets

        packet = av.Packet(data)
        packet.pts = self.index
        try:
            frames = self.decoder.decode(packet)
        except av.FFmpegError as exc:
            raise StreamCopyUnavailable("a camera packet failed to decode") from exc
        if len(frames) != 1 or frames[0].pts != self.index or frames[0].is_corrupt:
            raise StreamCopyUnavailable("a camera packet failed, was delayed, or returned multiple frames")
        decoded = frames[0]
        signature = (decoded.width, decoded.height, decoded.format.name, decoded.color_range, decoded.colorspace)
        if self.format is None:
            self.format = signature
        if (
            signature != self.format
            or decoded.format.name not in {"yuv420p", "yuvj420p"}
            or idr != decoded.key_frame
            or decoded.pict_type == av.video.frame.PictureType.B
        ):
            raise StreamCopyUnavailable("unsupported H.264 frame format or picture order")

        sample = _CameraFrame(self.index, data, idr, decoded)
        self.index += 1
        if self.first_selected is None:
            self.prefix.append((sample.index, sample.data, sample.idr))
            self.prefix_bytes += len(data)
            if len(self.prefix) > self.prefix_limit or self.prefix_bytes > 16 * 1024 * 1024:
                raise StreamCopyUnavailable("the selected start exceeds the packet-copy pre-roll limit")
        return sample

    def select(self, sample: _CameraFrame) -> None:
        if self.first_selected is None:
            self.first_selected = sample.index
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with av.open(
                BytesIO(self.prefix[0][1]), format="h264",
                options={"framerate": str(self.time_base.denominator)},
            ) as source:
                self.container = av.open(
                    str(self.path), "w",
                    options={"movie_timescale": str(self.time_base.denominator * 1000)},
                )
                self.stream = self.container.add_stream_from_template(source.streams.video[0], opaque=True)
                # avc3 allows a new SPS/PPS to be signaled in-band at an IDR.
                self.stream.codec_context.codec_tag = "avc3"
                self.stream.time_base = self.time_base
            for index, data, idr in self.prefix[:sample.index]:
                self._mux(index, data, idr)
            self.prefix.clear()
        elif sample.index != self.last_selected + 1:
            raise StreamCopyUnavailable("camera selection skips or repeats a packet")
        self._mux(sample.index, sample.data, sample.idr)
        self.last_selected = sample.index

    def _mux(self, index: int, data: bytes, idr: bool) -> None:
        packet = av.Packet(data)
        packet.stream = self.stream
        packet.pts = packet.dts = index
        packet.time_base = self.time_base
        packet.duration = 1
        packet.is_keyframe = idr
        self.container.mux(packet)
        self.written += 1

    def flush(self) -> None:
        try:
            delayed = self.decoder.decode(None)
        except av.FFmpegError as exc:
            raise StreamCopyUnavailable("camera decoder failed to flush") from exc
        if delayed:
            raise StreamCopyUnavailable("the camera decoder has delayed frames")

    def finish(self, frames: int, shape: tuple[int, ...]) -> float:
        self.close()
        if self.first_selected is None or self.written != frames + self.first_selected:
            raise StreamCopyUnavailable("camera packet count differs from the episode length")
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            if (
                stream.codec_context.name != "h264"
                or stream.codec_context.codec_tag != "avc3"
                or (stream.height, stream.width, 3) != shape
                or stream.frames != self.written
                or stream.start_time != 0
                or stream.base_rate != self.time_base.denominator
                or stream.average_rate != self.time_base.denominator
                or stream.duration is None
                or stream.duration * stream.time_base != self.written * self.time_base
            ):
                raise StreamCopyUnavailable("muxed track does not match the episode timeline")
        return float(self.first_selected * self.time_base)

    def close(self) -> None:
        if self.container is not None:
            container = self.container
            self.container = None
            container.close()


def copy_records(reader, path, cameras):
    by_physical_camera = {reader.cameras[source]: camera for source, camera in cameras.items()}
    with closing(reader.iter_frames(path, camera_decoder=by_physical_camera.__getitem__)) as records:
        for record in records:
            for source, camera in cameras.items():
                sample = record[source]
                camera.select(sample)
                record[source] = _to_rgb(sample.decoded)
            yield record


class _RGBTrack:
    def __init__(self, path, fps, codec_options, *, copied):
        from lerobot.datasets.compute_stats import RunningQuantileStats

        self.path = path
        self.fps = fps
        self.codec_options = codec_options
        self.copied = copied
        self.stats = RunningQuantileStats()
        self.frames = 0
        self.container = None
        self.stream = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()

    def write(self, rgb):
        from lerobot.datasets.compute_stats import auto_downsample_height_width

        if not self.copied:
            if self.container is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.container = av.open(str(self.path), "w")
                self.stream = self.container.add_stream("h264", self.fps, options=self.codec_options)
                self.stream.height, self.stream.width = rgb.shape[:2]
                self.stream.pix_fmt = "yuv420p"
                self.stream.time_base = Fraction(1, self.fps)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = self.frames
            frame.time_base = Fraction(1, self.fps)
            self.container.mux(self.stream.encode(frame))

        sampled = auto_downsample_height_width(rgb.transpose(2, 0, 1))
        self.stats.update(sampled.transpose(1, 2, 0).reshape(-1, 3))
        self.frames += 1

    def finish(self):
        for future in self.pending:
            future.result()
        self.pool.shutdown()
        if self.container is not None:
            self.container.mux(self.stream.encode())
            self.container.close()
            self.container = None
        return self.path, self.stats.get_statistics() if self.frames >= 2 else None

    def close(self):
        self.pool.shutdown(cancel_futures=True)
        if self.container is not None:
            with suppress(av.FFmpegError):
                self.container.close()
            self.container = None


class EpisodeVideoEncoder:
    """Implement LeRobot's streaming contract for copied MP4s and RGB x264."""

    def __init__(self, root, fps, codec_options, queue_size, *, copied_paths=None):
        self.root = root
        self.fps = fps
        self.codec_options = codec_options
        self.queue_size = max(1, queue_size)
        self.copied_paths = copied_paths or {}
        self.tracks = {}

    def start_episode(self, video_keys, temp_dir, depth_video_keys=None):
        if set(video_keys).intersection(depth_video_keys or ()):
            raise ValueError("the HumanEgo H.264 encoder expects RGB-only video features")
        for idx, key in enumerate(video_keys):
            path = self.copied_paths.get(key, self.root / str(idx) / "encoded.mp4")
            self.tracks[key] = _RGBTrack(path, self.fps, self.codec_options, copied=key in self.copied_paths)

    def feed_frame(self, video_key, image):
        track = self.tracks[video_key]
        if len(track.pending) >= self.queue_size:
            track.pending.popleft().result()
        # HumanEgo produces a fresh RGB array for each camera frame.
        track.pending.append(track.pool.submit(track.write, image))

    def finish_episode(self):
        results = {key: track.finish() for key, track in self.tracks.items()}
        self.tracks.clear()
        return results

    def cancel_episode(self):
        for track in self.tracks.values():
            track.close()
        self.tracks.clear()

    close = cancel_episode
