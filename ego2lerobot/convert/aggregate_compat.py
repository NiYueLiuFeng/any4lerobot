"""Keep LeRobot 0.6 aggregation fixes local to its pandas/writer bindings."""
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

_WRITER_LOCK = RLock()


@contextmanager
def humanego_video_formats(enabled):
    """Compare the same RGB H.264 layout when each clip keeps its own file."""
    if not enabled:
        yield {}
        return

    from lerobot.datasets import aggregate as module

    with _WRITER_LOCK:
        original = module.features_equal_for_merge

        def comparison_features(features):
            for key, feature in features.items():
                info = feature.get("info") or {}
                if (
                    feature["dtype"] == "video"
                    and info.get("video.codec") == "h264"
                    and info.get("video.pix_fmt") in {"yuv420p", "yuvj420p"}
                    and not info.get("is_depth_map")
                    and not info.get("video.is_depth_map")
                ):
                    info = {**info, "video.pix_fmt": "yuv420p", "is_depth_map": False}
                    info.pop("video.is_depth_map", None)
                    feature = {**feature, "info": info}
                yield key, feature

        def compatible(left, right):
            return original(dict(comparison_features(left)), dict(comparison_features(right)))

        module.features_equal_for_merge = compatible
        try:
            yield {"concatenate_videos": False}
        finally:
            module.features_equal_for_merge = original


@contextmanager
def typed_array_parquet_writer(arrow_schema):
    """Normalize multidimensional rows before concat and retain their HF types.

    LeRobot's ordinary Arrow writer cannot handle HF Array2D columns, and
    datasets 4.8.5 cannot concatenate unequal-length pandas extension arrays.
    Ordinary list rows avoid those extension-array operations. Only LeRobot's
    module bindings change temporarily; pandas/datasets classes stay intact.
    """
    import datasets
    import pyarrow.parquet as pq
    from lerobot.datasets import aggregate as module
    from lerobot.datasets.io_utils import to_parquet_with_hf_images

    features = datasets.Features.from_arrow_schema(arrow_schema)
    array_types = (datasets.Array2D, datasets.Array3D, datasets.Array4D, datasets.Array5D)
    array_keys = [key for key, spec in features.items() if isinstance(spec, array_types)]
    if not array_keys:
        yield
        return

    with _WRITER_LOCK:
        original_pandas = module.pd
        original_writer = module.to_parquet_one_row_group_per_episode

        def plain_rows(frame):
            keys = [key for key in array_keys if key in frame]
            if not keys:
                return frame
            frame = frame.copy(deep=False)
            for key in keys:
                frame[key] = original_pandas.Series(
                    [value.tolist() if hasattr(value, 'tolist') else value for value in frame[key]],
                    index=frame.index, dtype=object,
                )
            return frame

        class PandasView:
            def __getattr__(self, name):
                return getattr(original_pandas, name)

            def read_parquet(self, path, *args, **kwargs):
                if not isinstance(path, (str, Path)) or Path(path).parent.parent.name != "data" or args or kwargs:
                    return original_pandas.read_parquet(path, *args, **kwargs)
                table = pq.read_table(path)
                keys = [key for key in array_keys if key in table.column_names]
                if not keys:
                    return table.to_pandas()
                frame = table.drop(keys).to_pandas()
                for key in keys:
                    frame[key] = original_pandas.Series(table[key].to_pylist(), dtype=object)
                return frame[table.column_names]

            def concat(self, frames, *args, **kwargs):
                return original_pandas.concat([plain_rows(frame) for frame in frames], *args, **kwargs)

        def write(frame, path):
            to_parquet_with_hf_images(plain_rows(frame), path, features=features)

        module.pd = PandasView()
        module.to_parquet_one_row_group_per_episode = write
        try:
            yield
        finally:
            module.pd = original_pandas
            module.to_parquet_one_row_group_per_episode = original_writer
