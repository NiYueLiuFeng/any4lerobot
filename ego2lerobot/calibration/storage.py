"""Standard episode Parquet columns; independent of calibration source."""
import json
from pathlib import Path
from typing import Mapping, Sequence
from .validation import validate_calibration
from .base import CameraBinding

CALIBRATION_COLUMNS = ('calibration', 'calibration_version')

#: Layout version written to every dataset.  Version 2 stores four intrinsics
#: values plus a separate distortion block; version 1 (nine values) is rejected.
CALIBRATION_VERSION = 2


def _info(root):
    info = json.loads((root / 'meta/info.json').read_text())
    expected = info['total_episodes']
    if type(expected) is not int or expected < 0:
        raise ValueError('total_episodes must be a non-negative integer')
    features = info.get('features')
    cameras = None
    if features is not None:
        if not isinstance(features, Mapping):
            raise ValueError('dataset features must be a mapping')
        cameras = {}
        for name, spec in features.items():
            if not isinstance(spec, Mapping):
                raise ValueError('dataset feature definitions must be mappings')
            if spec.get('dtype') in {'image', 'video'}:
                shape = spec.get('shape')
                if not isinstance(shape, list) or len(shape) != 3:
                    raise ValueError('dataset camera features require HWC shape')
                cameras[name] = CameraBinding(name, tuple(shape))
    return expected, cameras


def episode_parquet_paths(root: Path) -> list[Path]:
    return sorted((root / 'meta/episodes').glob('chunk-*/*.parquet'))


def _has_columns(root: Path) -> bool:
    import pyarrow as pa
    import pyarrow.parquet as pq
    paths = episode_parquet_paths(root)
    for path in paths:
        schema = pq.read_schema(path)
        if not all(key in schema.names for key in CALIBRATION_COLUMNS):
            return False
        if not (pa.types.is_string(schema.field('calibration').type)
                or pa.types.is_large_string(schema.field('calibration').type)):
            return False
        if not pa.types.is_integer(schema.field('calibration_version').type):
            return False
    return bool(paths)


def iter_episode_calibrations(root: Path):
    """Read and validate rows in LeRobot episode order without loading all rows."""
    import pyarrow.parquet as pq
    if not _has_columns(root):
        raise ValueError(f'episode metadata lacks calibration columns: {root}; use a fresh conversion output directory')
    expected, cameras = _info(root)
    index = 0
    for path in episode_parquet_paths(root):
        for batch in pq.ParquetFile(path).iter_batches(columns=['episode_index', *CALIBRATION_COLUMNS], batch_size=1024):
            for row in batch.to_pylist():
                if row['episode_index'] != index or row['calibration_version'] != CALIBRATION_VERSION:
                    raise ValueError(f'calibration episode order/version mismatch: {path}')
                if not isinstance(row['calibration'], str):
                    raise ValueError(f'calibration must be a JSON string: {path}')
                calibration = json.loads(row['calibration'])
                validate_calibration(calibration, cameras)
                yield {'episode_index': index, 'calibration': calibration, 'calibration_version': CALIBRATION_VERSION}
                index += 1
    if index != expected:
        raise ValueError(f'calibration row count differs from total_episodes: {root}')


def write_calibration_records(root: Path, records: Mapping[int, dict]) -> None:
    """Attach typed JSON/version columns, preserving existing columns and row groups.

    Called after LeRobot finalize and before the staged dataset is committed.
    Each Parquet replacement is atomic; the enclosing staging commit protects
    the entire dataset. Input can cover more than one episode/file.
    """
    import os
    import pyarrow as pa
    import pyarrow.parquet as pq
    expected, cameras = _info(root)
    if set(records) != set(range(expected)) or any(not isinstance(v, dict) for v in records.values()):
        raise ValueError('calibration records must cover each episode exactly once')
    for value in records.values():
        validate_calibration(value, cameras)
    paths = episode_parquet_paths(root)
    seen = set()
    for path in paths:
        parquet = pq.ParquetFile(path)
        table = parquet.read()
        indices = table['episode_index'].to_pylist()
        if any(i not in records or i in seen for i in indices) or len(set(indices)) != len(indices):
            raise ValueError(f'invalid or duplicate episode indices: {path}')
        seen.update(indices)
        values = [json.dumps(records[i], ensure_ascii=False, separators=(',', ':'), allow_nan=False) for i in indices]
        for name, column in [('calibration', pa.array(values, type=pa.string())),
                             ('calibration_version', pa.array([CALIBRATION_VERSION] * len(indices), type=pa.int32()))]:
            if name in table.column_names:
                table = table.set_column(table.column_names.index(name), name, column)
            else:
                table = table.append_column(name, column)
        metadata = dict(table.schema.metadata or {})
        # Some metadata files carry a Hugging Face schema: keep it consistent
        # with the added physical columns while retaining its other entries.
        if b'huggingface' in metadata:
            hf = json.loads(metadata[b'huggingface'])
            features = hf.setdefault('info', {}).setdefault('features', {})
            features.update({'calibration': {'dtype': 'string', '_type': 'Value'},
                             'calibration_version': {'dtype': 'int32', '_type': 'Value'}})
            metadata[b'huggingface'] = json.dumps(hf).encode()
            table = table.replace_schema_metadata(metadata)
        temporary = path.with_suffix('.parquet.calibration.tmp')
        codec = parquet.metadata.row_group(0).column(0).compression if parquet.metadata.num_row_groups else 'SNAPPY'
        codec = None if codec == 'UNCOMPRESSED' else codec.lower()
        try:
            with pq.ParquetWriter(temporary, table.schema, compression=codec) as writer:
                offset = 0
                for group in range(parquet.metadata.num_row_groups):
                    count = parquet.metadata.row_group(group).num_rows
                    writer.write_table(table.slice(offset, count), row_group_size=count)
                    offset += count
            parquet.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    if seen != set(records):
        raise ValueError('episode metadata is missing calibration record indices')


def has_episode_calibration(root: Path) -> bool:
    """A resumable dataset must have valid rows, JSON, geometry and version."""
    try:
        for _ in iter_episode_calibrations(root):
            pass
        return True
    except (OSError, ValueError, TypeError, KeyError, NotImplementedError):
        return False


def validate_aggregation_calibration(roots: Sequence[Path], output: Path, *, required: bool = False) -> None:
    """Aggregation retains columns on the same rows as reindexed episode_index."""
    if not required:
        import pyarrow.parquet as pq
        # Presence triggers validation even when every source has invalid rows.
        # A full-validity check here would silently bypass corrupt calibration.
        present = any(set(CALIBRATION_COLUMNS) & set(pq.read_schema(path).names)
                      for root in roots for path in episode_parquet_paths(root))
        if not present:
            return
    merged = iter(iter_episode_calibrations(output))
    offset = 0
    for root in roots:
        for source in iter_episode_calibrations(root):
            expected = {**source, 'episode_index': offset}
            if next(merged, None) != expected:
                raise ValueError(f'aggregated calibration differs from source episode: {root}, {source["episode_index"]}')
            offset += 1
    if next(merged, None) is not None:
        raise ValueError('aggregated metadata has extra calibration rows')
