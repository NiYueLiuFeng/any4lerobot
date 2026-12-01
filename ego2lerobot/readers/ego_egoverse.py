"""EgoVerse (Zarr v3) episode reader.

An EgoVerse *sub-dataset* is one Zarr v3 group directory::

    2025-09-20-17-42-51-000000/
      zarr.json                  # group attrs: embodiment/fps/task_name/features
      left.obs_ee_pose/          # (T, 7) float64
      right.obs_ee_pose/         # (T, 7) float64
      obs_rgb_timestamps_ns/     # (T,) int64
      images.front_1/            # (T,) variable-length JPEG bytes
      annotations/               # (N,) JSON strings (may be empty)

One sub-dataset is one episode, so discovery matches its unique anchor::

    python -m ego2lerobot convert -c ego2lerobot/configs/ego_egoverse.yaml \\
        --root /data/egoverse --include '**/zarr.json'

Config::

    reader:
      type: ego_egoverse
      arrays:                    # optional; null means auto-detect every numeric member
        obs.ee_pose: right.obs_ee_pose
        obs.timestamps_ns: obs_rgb_timestamps_ns
      images:                    # optional; null means auto-detect image members
        cameras.front: images.front_1
      annotations: false         # attach the "annotations" member to attrs
      start: 0
      stop: null
      stride: 1
      cache_rows: 0              # optional bounded read-ahead for large Zarr chunks
      feature_schemas: null      # optional exact declared feature schemas (generated release configs)
      decode_images: true        # false hands back raw encoded bytes
      filter:                    # optional JSON metadata predicate
        metadata_file: zarr.json  # relative to the episode directory
        conditions:              # AND; lists mean any of the listed values
          attributes.embodiment: aria_bimanual

Both mappings are ``source -> zarr member name``.  A source is the key used by
the YAML mapping (``features.*.source``), so renaming a source here never
renames the stored member.

Numeric members keep their stored dtype; add an ``astype`` transform in the
mapping when LeRobot expects something else.  Images are decoded one frame at
a time, so a long episode is never held in memory.  Group attributes are
attached to every record as ``record["attrs"]``.

The frame count comes from the selected arrays, but a smaller
``attrs.total_frames`` wins when the extra rows are padding.  EgoVerse writers
preallocate the arrays beyond the episode and fill the tail with zero poses,
zero timestamps and a repeat of the last image; those frames are cut so
downstream validation never sees them.  Any other disagreement keeps the array
length and only emits a warning.
"""

from __future__ import annotations

import io
import json
import warnings
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from .base import EpisodeReader
from .metadata_filter import MetadataFilter
from .feature_schema import FeatureSchemas

# Feature dtypes declared in the group's ``features`` attribute.
_IMAGE_DTYPES = {"jpeg", "jpg", "png", "image", "video", "webp"}
_JSON_DTYPES = {"json", "annotation_v1", "annotations"}

# Internal stream kinds returned by ``_classify``.
_NUMERIC = "numeric"
_IMAGE = "image"
_ANNOTATION = "annotation"


class EgoEgoverseReader(EpisodeReader):
    """Read one EgoVerse Zarr v3 sub-dataset as a stream of frames.

    The group is opened read-only and every member is read lazily by row, so
    memory use is bounded by one frame regardless of episode length.
    """

    kind = "ego_egoverse"

    def __init__(
        self,
        *,
        arrays: Mapping[str, str] | None = None,
        images: Mapping[str, str] | None = None,
        annotations: bool = False,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        decode_images: bool = True,
        filter: Mapping[str, Any] | None = None,
        cache_rows: int = 0,
        feature_schemas: list[dict[str, Any]] | None = None,
    ):
        """Validate and store the reader settings.

        ``arrays`` and ``images`` map mapping-layer source names to zarr
        member names.  ``None`` means "auto-detect from the group members";
        an empty mapping means "use none".
        """
        if start < 0:
            raise ValueError("reader.start must be >= 0")
        if stop is not None and stop <= start:
            raise ValueError("reader.stop must be greater than reader.start")
        if stride < 1:
            raise ValueError("reader.stride must be >= 1")
        if cache_rows < 0:
            raise ValueError("reader.cache_rows must be >= 0")

        self.arrays = _parse_mapping("arrays", arrays)
        self.images = _parse_mapping("images", images)
        self.annotations = bool(annotations)
        self.start = int(start)
        self.stop = stop if stop is None else int(stop)
        self.stride = int(stride)
        self.decode_images = bool(decode_images)
        self.metadata_filter = None if filter is None else MetadataFilter(filter)
        self.cache_rows = int(cache_rows)
        self.feature_schemas = None if feature_schemas is None else FeatureSchemas(feature_schemas)

        if self.arrays is not None and self.images is not None:
            overlap = set(self.arrays) & set(self.images)
            if overlap:
                raise ValueError(f"reader source names used twice: {sorted(overlap)}")

    # --------------------------------------------------------------- contract

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EgoEgoverseReader":
        """Build a reader from the ``reader:`` section of a pipeline config."""
        allowed = {
            "type",
            "arrays",
            "images",
            "annotations",
            "start",
            "stop",
            "stride",
            "decode_images",
            "filter",
            "cache_rows",
            "feature_schemas",
        }
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"unknown ego_egoverse reader keys: {sorted(unknown)}")
        return cls(
            arrays=config.get("arrays"),
            images=config.get("images"),
            annotations=bool(config.get("annotations", False)),
            start=int(config.get("start", 0)),
            stop=None if config.get("stop") is None else int(config["stop"]),
            stride=int(config.get("stride", 1)),
            decode_images=bool(config.get("decode_images", True)),
            filter=config.get("filter"),
            cache_rows=int(config.get("cache_rows", 0)),
            feature_schemas=config.get("feature_schemas"),
        )

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serialisable snapshot of the reader settings."""
        return {
            "type": self.kind,
            # None means "auto-detect"; {} means "use none".
            "arrays": None if self.arrays is None else dict(self.arrays),
            "images": None if self.images is None else dict(self.images),
            "annotations": self.annotations,
            "start": self.start,
            "stop": self.stop,
            "stride": self.stride,
            "decode_images": self.decode_images,
            **({"filter": self.metadata_filter.describe()} if self.metadata_filter else {}),
            **({"cache_rows": self.cache_rows} if self.cache_rows else {}),
            **({"feature_schemas": self.feature_schemas.describe()} if self.feature_schemas else {}),
        }

    def reset_discovery_stats(self) -> None:
        if self.metadata_filter:
            self.metadata_filter.reset_stats()

    def discovery_stats(self) -> dict[str, Any]:
        return self.metadata_filter.stats() if self.metadata_filter else {}

    def accepts_input(self, path: str | Path) -> bool:
        """Only accept group roots, not Zarr array nodes.

        Every Zarr v3 array directory also contains a ``zarr.json``, so a
        ``**/zarr.json`` glob matches member nodes too.  Only the group root
        has ``"node_type": "group"``.
        """
        path = Path(path)
        if path.name != "zarr.json":
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            if self.metadata_filter:
                self.metadata_filter.record_error(path, exc)
            return False
        if not isinstance(payload, Mapping):
            if self.metadata_filter:
                self.metadata_filter.record_error(path, ValueError("metadata JSON must be an object"))
            return False
        if payload.get("node_type") != "group":
            return False
        if not self.metadata_filter:
            return True
        cached = payload if self.metadata_filter.metadata_file == Path("zarr.json") else None
        return self.metadata_filter.matches(path.parent, payload=cached)

    def validate(self, path: str | Path) -> None:
        """Raise if the episode cannot be read with these settings."""
        self._prepare(path)

    def read_episode_metadata(self, path: str | Path) -> dict[str, Any]:
        return _to_jsonable(_open_group(_episode_dir(path)).attrs)

    def physical_camera(self, source: str) -> str:
        return (self.images or {}).get(source, source)

    def iter_frames(self, path: str | Path) -> Iterator[dict[str, Any]]:
        """Yield ``{"frame_index", "attrs", <source>: value}`` once per frame."""
        group, streams, total = self._prepare(path)

        attrs = _to_jsonable(group.attrs)
        if self.annotations:
            loaded = _load_annotations(group)
            if loaded is not None:
                attrs["annotations"] = loaded

        stop = total if self.stop is None else min(self.stop, total)
        if self.start >= stop:
            raise ValueError(
                f"empty frame range: start={self.start} stop={stop} total={total}"
            )

        cache: dict[str, tuple[int, int, Any]] = {}
        for index in range(self.start, stop, self.stride):
            record: dict[str, Any] = {"frame_index": index, "attrs": attrs}
            for source, (node, kind) in streams.items():
                if self.cache_rows and getattr(node, "ndim", 0) > 0:
                    cached = cache.get(source)
                    if cached is None or not cached[0] <= index < cached[1]:
                        # Never read beyond the selected valid frame window.
                        end = min(index + self.cache_rows, stop)
                        cached = (index, end, node[index:end])
                        cache[source] = cached
                    value = cached[2][index - cached[0]]
                else:
                    value = node[()] if getattr(node, "ndim", None) == 0 else node[index]
                if kind == _IMAGE:
                    record[source] = (
                        _decode_image(value, source)
                        if self.decode_images
                        else _unwrap(value)
                    )
                else:
                    record[source] = np.array(value, copy=True)
            yield record

    # ---------------------------------------------------------------- helpers

    def _prepare(self, path: str | Path) -> tuple[Any, dict[str, tuple[Any, str]], int]:
        """Open the episode and return ``(group, streams, frame_count)``.

        Both ``validate()`` and ``iter_frames()`` go through here, so they
        always apply exactly the same checks.
        """
        base = _episode_dir(path)
        if self.metadata_filter and not self.metadata_filter.matches(base, track=False):
            raise ValueError(f"episode does not match reader.filter: {base}")
        group = _open_group(base)
        if self.feature_schemas:
            self.feature_schemas.validate(group.attrs.get("features"))
        streams = self._resolve(group)
        total = _frame_count(streams, base, group.attrs.get("total_frames"))
        return group, streams, total

    def _resolve(self, group: Any) -> dict[str, tuple[Any, str]]:
        """Return ``{source: (array_node, kind)}`` for this episode.

        Explicit ``arrays``/``images`` win; a ``None`` section is filled by
        scanning the group: encoded/object members become images, every other
        array becomes a numeric stream, and ``annotations`` is skipped because
        it is not a per-frame stream.
        """
        raw_specs = group.attrs.get("features")
        specs = dict(raw_specs) if isinstance(raw_specs, Mapping) else {}

        detected: dict[str, dict[str, str]] = {_NUMERIC: {}, _IMAGE: {}}
        for name, node in group.members():
            if getattr(node, "shape", None) is None:
                continue  # nested group, not a feature
            kind = _classify(name, node, specs.get(name))
            if kind in detected:
                detected[kind][name] = name

        arrays = detected[_NUMERIC] if self.arrays is None else self.arrays
        images = detected[_IMAGE] if self.images is None else self.images

        streams = {
            source: (_member_node(group, member, source), _NUMERIC)
            for source, member in arrays.items()
        }
        for source, member in images.items():
            if source in streams:
                raise ValueError(f"reader source {source!r} is defined twice")
            streams[source] = (_member_node(group, member, source), _IMAGE)

        if not streams:
            raise ValueError(
                "no streams selected; add reader.arrays/reader.images or check the group members"
            )
        return streams


# --------------------------------------------------------------------- helpers


def _parse_mapping(name: str, raw: Any) -> dict[str, str] | None:
    """Validate a ``source -> member`` mapping from the config."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"reader.{name} must be a mapping or null")
    for source, member in raw.items():
        if not isinstance(source, str) or not source:
            raise ValueError(f"reader.{name} keys must be non-empty strings")
        if not isinstance(member, str) or not member:
            raise ValueError(f"reader.{name}[{source!r}] must be a non-empty string")
    return dict(raw)


def _episode_dir(path: str | Path) -> Path:
    """Return the episode directory for a group dir or its ``zarr.json``."""
    path = Path(path).expanduser()
    if path.is_file():
        if path.name != "zarr.json":
            raise ValueError(f"expected a zarr.json anchor or group directory: {path}")
        return path.parent
    return path


def _open_group(base: Path) -> Any:
    """Open ``base`` as a read-only Zarr group.

    The anchor is checked first so a wrong path fails with a clear message,
    and zarr is imported lazily to keep this module importable without it.
    """
    if not (base / "zarr.json").is_file():
        raise FileNotFoundError(f"not an EgoVerse Zarr group (missing zarr.json): {base}")
    try:
        import zarr
    except ImportError as exc:  # pragma: no cover - depends on env
        raise ImportError("zarr is required for the ego_egoverse reader") from exc
    return zarr.open_group(base, mode="r")


def _classify(name: str, node: Any, spec: Any) -> str:
    """Decide whether a member is an annotation, an image or numeric data."""
    dtype = ""
    if isinstance(spec, Mapping):
        dtype = str(spec.get("dtype") or "").lower()
    if name == "annotations" or dtype in _JSON_DTYPES:
        return _ANNOTATION
    if dtype in _IMAGE_DTYPES or name.startswith("images.") or ".images." in name:
        return _IMAGE
    if getattr(node, "dtype", None) is not None and node.dtype.kind == "O":
        # Unknown variable-length bytes: treat them as a lazy image stream.
        return _IMAGE
    return _NUMERIC


def _member_node(group: Any, member: str, source: str) -> Any:
    """Fetch a member array, failing with a readable error on a wrong name."""
    try:
        node = group[member]
    except KeyError as exc:
        raise KeyError(
            f"reader source {source!r}: zarr member {member!r} not found"
        ) from exc
    if getattr(node, "shape", None) is None:
        raise TypeError(f"reader source {source!r}: {member!r} is a group, not an array")
    return node


def _frame_count(
    streams: Mapping[str, tuple[Any, str]],
    base: Path,
    declared: Any = None,
) -> int:
    """Return the episode length, requiring all time-indexed streams to agree.

    EgoVerse writers can preallocate the arrays beyond the episode and leave
    the tail zero-filled, so the raw array length may include fake frames
    (zero poses, empty images) that break downstream validation.  A smaller
    ``attrs.total_frames`` is therefore used as the length *only* when the
    rows after it are verifiably padding.  Otherwise (no declaration, a larger
    one, or real data in the tail) the array length wins and a warning records
    the disagreement.
    """
    lengths = {}
    for source, (node, _) in streams.items():
        shape = getattr(node, "shape", None) or ()
        if shape:
            lengths[source] = int(shape[0])

    if not lengths:
        raise ValueError(f"no time-indexed streams in {base}")
    distinct = set(lengths.values())
    if len(distinct) > 1:
        detail = ", ".join(f"{source}:{length}" for source, length in lengths.items())
        raise ValueError(f"streams disagree on frame count in {base} ({detail})")

    total = next(iter(distinct))
    if total <= 0:
        raise ValueError(f"empty episode: {base}")
    return _trim_padding(streams, base, total, declared)


def _trim_padding(
    streams: Mapping[str, tuple[Any, str]],
    base: Path,
    total: int,
    declared: Any,
) -> int:
    """Drop trailing zero-filled padding frames declared by ``total_frames``."""
    try:
        declared_total = int(declared)
    except (TypeError, ValueError):
        return total
    if declared_total <= 0 or declared_total == total:
        return total

    if declared_total > total:
        warnings.warn(
            f"{base}: attrs.total_frames={declared_total} exceeds the arrays "
            f"({total} frames); using the array length",
            stacklevel=3,
        )
        return total

    if not _tail_is_padding(streams, declared_total, total):
        # Some exports preallocate the image slots with raw bytes that are not
        # an encoded frame while the numeric streams keep plausible values, so
        # the tail looks like data but can never be decoded.  There the
        # declaration is the only usable length.
        if _image_tail_is_broken(streams, declared_total, total):
            warnings.warn(
                f"{base}: attrs.total_frames={declared_total} is shorter than the "
                f"arrays ({total} frames) and the extra image rows are not "
                "decodable; using attrs.total_frames",
                stacklevel=3,
            )
            return declared_total
        warnings.warn(
            f"{base}: attrs.total_frames={declared_total} is shorter than the "
            f"arrays ({total} frames) but the extra rows hold data; using the "
            "array length",
            stacklevel=3,
        )
        return total

    warnings.warn(
        f"{base}: trimmed {total - declared_total} zero-filled padding "
        f"frame(s) after attrs.total_frames={declared_total}",
        stacklevel=3,
    )
    return declared_total


#: Rows checked per slice while testing whether a tail is padding.
_PADDING_CHUNK = 1024


def _tail_is_padding(
    streams: Mapping[str, tuple[Any, str]], start: int, stop: int
) -> bool:
    """Return True when every stream row in ``[start, stop)`` is padding.

    Numeric rows must be zero/NaN.  Image rows must be empty or an exact
    repeat of the last real frame (EgoVerse preallocation copies that frame).
    """
    for node, kind in streams.values():
        if getattr(node, "ndim", None) == 0:
            continue  # scalar member: constant per frame, not time-indexed
        check = _image_tail_is_padding if kind == _IMAGE else _numeric_tail_is_zero
        if not check(node, start, stop):
            return False
    return True


#: Rows probed when deciding whether an image tail is decodable at all.
_BROKEN_PROBE_ROWS = 4


def _image_tail_is_broken(
    streams: Mapping[str, tuple[Any, str]], start: int, stop: int
) -> bool:
    """Return True when encoded-image rows after ``start`` cannot be decoded.

    A few EgoVerse exports leave the preallocated image slots holding raw bytes
    that are neither empty nor an encoded frame.  Such rows can never be
    converted, so the declared length is the real one even though the numeric
    streams look like they hold data.
    """
    for node, kind in streams.values():
        if kind != _IMAGE or getattr(node, "ndim", None) == 0:
            continue  # not a time-indexed image stream
        probe_stop = min(start + _BROKEN_PROBE_ROWS, stop)
        try:
            rows = node[start:probe_stop]
        except Exception:
            return False  # cannot inspect -> keep the earlier decision
        for value in rows:
            value = _unwrap(value)
            if _is_empty_value(value):
                continue  # empty slots are padding, not broken frames
            try:
                _decode_image(value, "tail")
            except Exception:
                return True
    return False


def _numeric_tail_is_zero(node: Any, start: int, stop: int) -> bool:
    """Return True when the rows ``[start, stop)`` are zero-filled."""
    for chunk_start in range(start, stop, _PADDING_CHUNK):
        chunk_stop = min(chunk_start + _PADDING_CHUNK, stop)
        try:
            rows = node[chunk_start:chunk_stop]
        except Exception:
            # Cannot inspect the tail -> keep the conservative array length.
            return False
        if not all(_is_empty_value(value) for value in rows):
            return False
    return True


def _image_tail_is_padding(node: Any, start: int, stop: int) -> bool:
    """Return True when the encoded frames ``[start, stop)`` are padding.

    EgoVerse repeats the last real image into the preallocated tail, so a
    repeat of frame ``start - 1`` counts as padding alongside empty bytes.
    """
    try:
        anchor = _payload_key(_unwrap(node[start - 1]))
    except Exception:
        return False
    for chunk_start in range(start, stop, _PADDING_CHUNK):
        chunk_stop = min(chunk_start + _PADDING_CHUNK, stop)
        try:
            rows = node[chunk_start:chunk_stop]
        except Exception:
            return False
        for value in rows:
            value = _unwrap(value)
            if _is_empty_value(value):
                continue
            if anchor is not None and _payload_key(value) == anchor:
                continue
            return False
    return True


def _payload_key(value: Any) -> bytes | None:
    """Return a comparable identity for an encoded frame or image array."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    array = np.asarray(value)
    if array.dtype.kind == "O":
        return None
    return array.tobytes()


def _is_empty_value(value: Any) -> bool:
    """Return True for a padding value: zero numbers, empty bytes, or NaN."""
    value = _unwrap(value)
    if value is None:
        return True
    if isinstance(value, (bytes, bytearray)):
        return len(value) == 0
    if isinstance(value, str):
        return not value
    array = np.asarray(value)
    if array.size == 0:
        return True
    if array.dtype.kind in "fc":
        return bool(np.all(array == 0) or np.all(np.isnan(array)))
    return bool(np.all(array == 0))


def _unwrap(value: Any) -> Any:
    """Unwrap zarr 3's 0-d object array around variable-length bytes."""
    while isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, np.bytes_):
        value = bytes(value)
    return value


def _decode_image(value: Any, source: str) -> np.ndarray:
    """Decode one encoded frame (or an HWC/CHW array) to ``(H, W, 3)`` uint8."""
    from PIL import Image

    value = _unwrap(value)
    if isinstance(value, Image.Image):
        return np.asarray(value.convert("RGB"), dtype=np.uint8)
    if isinstance(value, (bytes, bytearray)):
        image = Image.open(io.BytesIO(bytes(value)))
        image.load()
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    array = np.asarray(value)
    if array.ndim == 3 and array.shape[-1] in (1, 3, 4):
        return array.astype(np.uint8, copy=False)
    if array.ndim == 3 and array.shape[0] in (1, 3, 4):
        return np.transpose(array, (1, 2, 0)).astype(np.uint8, copy=False)
    raise TypeError(
        f"image stream {source!r}: cannot decode frame of type "
        f"{type(value).__name__} with shape {getattr(array, 'shape', None)}"
    )


def _load_annotations(group: Any) -> list[Any] | None:
    """Load the ``annotations`` member as parsed JSON (``None`` if absent)."""
    try:
        node = group["annotations"]
    except KeyError:
        return None
    if getattr(node, "shape", None) is None:
        return None

    values: list[Any] = []
    for item in node[:]:
        item = _unwrap(item)
        if isinstance(item, (bytes, bytearray)):
            item = item.decode("utf-8")
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                pass
        values.append(item)
    return values


def _to_jsonable(value: Any) -> Any:
    """Convert zarr attrs (numpy scalars/arrays, bytes) into JSON-safe values."""
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


__all__ = ["EgoEgoverseReader"]
