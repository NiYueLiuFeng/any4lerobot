"""Verify a converted episode or aggregate using its pipeline configuration."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from ego2lerobot.common.lookup import MISSING, lookup
from ego2lerobot.config import PipelineConfig

CHECKS = frozenset({'metadata', 'values', 'images', 'calibration'})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _equal(actual, expected, label):
    if isinstance(expected, str):
        require(actual == expected, f'{label}: string differs')
    else:
        actual, expected = _array(actual), _array(expected)
        require(actual.size == expected.size, f'{label}: shape differs')
        np.testing.assert_array_equal(actual.reshape(expected.shape), expected, err_msg=label)


def _numeric_reference(spec, record, future):
    """Independent oracle for common numeric mappings, replay for other operations.

    This intentionally covers a small set rather than duplicating MappingConfig.
    Replay is identified in the report and cannot independently validate transforms.
    """
    simple = {'identity', 'astype', 'reshape', 'zeros_like', 'state_to_action'}
    if (spec.dtype in {'string', 'bool'} or any(s.transforms for s in spec.sources)
            or any(t.op not in simple for t in spec.transforms)
            or not spec.sources or spec.combine == 'first' and len(spec.sources) != 1):
        return spec.resolve(record, future=future), 'mapping_replay'
    index = min(spec.lookahead_frames, len(future))
    selected = future[index - 1] if index else record
    values = [lookup(selected, source.name, attributes=True, integer_indices=True) for source in spec.sources]
    if any(value is MISSING for value in values):
        return spec.resolve(record, future=future), 'mapping_replay'
    value = np.concatenate([np.atleast_1d(v) for v in values]) if spec.combine == 'concat' else np.asarray(values[0])
    for transform in spec.transforms:
        if transform.op == 'astype':
            value = value.astype(transform.params['dtype'])
        elif transform.op == 'reshape':
            value = value.reshape(transform.params['shape'])
        elif transform.op == 'zeros_like':
            value = np.zeros(value.shape, dtype=transform.params.get('dtype', 'float32'))
    return value, 'independent_numeric'


def _image(actual, expected, *, lossy, label, max_mae, min_psnr):
    pixels = _array(actual)
    require(pixels.ndim == 3 and np.isfinite(pixels).all(), f'{label}: invalid image')
    # LeRobot returns normalized CHW tensors.
    require(0 <= pixels.min() <= pixels.max() <= 1, f'{label}: image range differs')
    pixels = np.rint(pixels.transpose(1, 2, 0) * 255).astype(np.uint8)
    expected = np.asarray(expected)
    require(pixels.shape == expected.shape, f'{label}: image shape differs')
    if not lossy:
        np.testing.assert_array_equal(pixels, expected, err_msg=label)
        return
    error = pixels.astype(float) - expected.astype(float)
    mse = float(np.mean(error ** 2))
    require(float(np.mean(np.abs(error))) <= max_mae and
            (not mse or 10 * np.log10(255 ** 2 / mse) >= min_psnr), f'{label}: lossy image error exceeds limits')


def _video_files(root, name, shape, fps, count):
    import av
    paths = sorted((root / 'videos' / name).glob('chunk-*/*.mp4'))
    require(paths, f'{name}: no video files')
    decoded = 0
    for path in paths:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            require(float(stream.average_rate) == fps, f'{path}: video fps differs')
            require((stream.height, stream.width) == tuple(shape[:2]), f'{path}: video dimensions differ')
            local_index = 0
            for frame in container.decode(video=0):
                require(frame.pts is not None and abs(float(frame.pts * frame.time_base) - local_index / fps) < 1e-4,
                        f'{path}: video presentation time differs')
                local_index += 1
            decoded += local_index
    require(decoded == count, f'{name}: decoded {decoded} frames, expected {count}')


def verify_episode(root, pipeline, *, checks=CHECKS, dataset=None, max_mae=12., min_psnr=24.):
    """Stream source records once; validate only the requested categories."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import DEFAULT_FEATURES
    from ego2lerobot.calibration import iter_episode_calibrations, resolve_episode_calibration

    root = Path(root)
    checks = frozenset(checks)
    require(checks and checks <= CHECKS, f'unknown/empty checks: {sorted(checks)}')
    require((root / '_SUCCESS').is_file(), f'no _SUCCESS: {root}')
    provenance = json.loads((root / '_conversion.json').read_text())
    source = Path(provenance['input_path'])
    from ego2lerobot.readers import make_reader
    reader = make_reader(provenance['reader'])
    require(reader.kind == pipeline.reader.kind, 'reader type differs from conversion')
    dataset = dataset if dataset is not None else LeRobotDataset(pipeline.repo_id, root=root)
    report = {'status': 'passed', 'dataset_root': str(root), 'source': str(source),
              'checks': sorted(checks), 'frames': dataset.num_frames, 'value_oracles': {},
              'calibration': 'not_requested'}
    if 'metadata' in checks:
        require(dataset.num_episodes == 1 and len(dataset) == provenance['frames'], 'episode/frame count differs')
        require(dataset.fps == pipeline.fps == provenance['fps'], 'target fps differs')
        require(set(dataset.features) == set(pipeline.mapping.features) | set(DEFAULT_FEATURES), 'feature names differ')
        for name, spec in pipeline.mapping.features.items():
            stored = dataset.features[name]
            require(stored['dtype'] == spec.dtype and tuple(stored['shape']) == tuple(spec.shape or (1,)),
                    f'{name}: stored feature dtype/shape differs')
            if spec.key_name is not None or spec.names is not None:
                require(stored.get('names') == spec.to_lerobot().get('names'), f'{name}: feature names differ')
    if 'calibration' in checks:
        if pipeline.calibration:
            records = list(iter_episode_calibrations(root))
            expected = resolve_episode_calibration(pipeline, source, pipeline.reader.read_episode_metadata(source))
            require(len(records) == 1 and records[0]['calibration'] == expected, 'source calibration differs')
            report['calibration'] = 'source_mapping_and_storage'
        else:
            report['calibration'] = 'not_configured'

    cameras = {name: spec for name, spec in pipeline.mapping.features.items() if spec.dtype in {'image', 'video'}}
    values = {name: spec for name, spec in pipeline.mapping.features.items() if name not in cameras}
    if not checks & {'values', 'images'}:
        return report
    scalar_names = list(dict.fromkeys([*values, 'frame_index', 'episode_index', 'timestamp', 'task_index']))
    columns = dataset.hf_dataset.select_columns(scalar_names)
    samples = {0, len(dataset) // 2, len(dataset) - 1}
    window = deque()
    row = 0

    def compare(record, future):
        nonlocal row
        require(row < len(dataset), 'source has more selected frames than output')
        actual = columns[row]
        if 'values' in checks:
            for name, spec in values.items():
                expected, oracle = _numeric_reference(spec, record, future)
                _equal(actual[name], expected, f'frame={row} feature={name}')
                report['value_oracles'][name] = oracle
            _equal(actual['frame_index'], row, 'frame_index')
            _equal(actual['episode_index'], 0, 'episode_index')
            if 'timestamp' not in values:
                np.testing.assert_allclose(actual['timestamp'], row / pipeline.fps, rtol=0, atol=1e-5)
            task = dataset.meta.tasks.iloc[int(actual['task_index'])].name
            _equal(task, pipeline.mapping.task.resolve(record, future=future), 'task')
        if 'images' in checks and row in samples and cameras:
            frame = dataset[row]
            for name, spec in cameras.items():
                _image(frame[name], spec.resolve(record, future=future), lossy=spec.dtype == 'video',
                       label=f'frame={row} camera={name}', max_mae=max_mae, min_psnr=min_psnr)
        row += 1

    for record in reader.iter_frames(source):
        window.append(record)
        if len(window) > pipeline.mapping.max_lookahead:
            compare(window.popleft(), tuple(window))
    while window:
        compare(window.popleft(), tuple(window))
    require(row == len(dataset), f'source has {row} selected frames, output has {len(dataset)}')
    if 'images' in checks:
        for name, spec in cameras.items():
            if spec.dtype == 'video':
                _video_files(root, name, spec.shape, pipeline.fps, row)
        report['image_rows'] = sorted(samples)
    return report


def verify_aggregate(summary_path, pipeline, *, checks=CHECKS, max_mae=12., min_psnr=24., aggregate_output=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from ego2lerobot.calibration import validate_aggregation_calibration

    summary = json.loads(Path(summary_path).read_text())
    require(summary['summary']['failed'] == 0, 'conversion summary contains failures')
    root = Path(aggregate_output or summary['config']['aggregate']['output_root'])
    require((root / '_SUCCESS').is_file(), f'no aggregate _SUCCESS: {root}')
    dataset = LeRobotDataset(summary['config']['aggregate']['repo_id'], root=root)
    rows = summary.get('committed_order')
    if rows is None:
        require(not (summary['episode_order'] and summary.get('skipped')),
                'old summary loses mixed resumed episode order; write a new summary with committed_order')
        rows = summary['episode_order'] or summary.get('skipped', [])
    require(rows, 'summary contains no committed episodes')
    offset, reports, roots = 0, [], []
    names = [name for name in pipeline.mapping.features if pipeline.mapping.features[name].dtype not in {'image', 'video'}]
    for episode, row in enumerate(rows):
        source_root = Path(row['output_path'])
        source = LeRobotDataset(pipeline.repo_id, root=source_root)
        reports.append(verify_episode(source_root, pipeline, checks=checks, dataset=source,
                                      max_mae=max_mae, min_psnr=min_psnr))
        require(source.features == dataset.features and source.fps == dataset.fps, 'aggregate schema/fps differs')
        if 'values' in checks:
            source_columns = source.hf_dataset.select_columns(names + ['frame_index', 'timestamp', 'task_index'])
            merged_columns = dataset.hf_dataset.select_columns(names + ['index', 'episode_index', 'frame_index', 'timestamp', 'task_index'])
            for index in range(len(source)):
                actual, expected = merged_columns[offset + index], source_columns[index]
                for name in names + ['frame_index', 'timestamp']:
                    _equal(actual[name], expected[name], f'episode={episode} row={index} feature={name}')
                _equal(actual['index'], offset + index, 'global index')
                _equal(actual['episode_index'], episode, 'episode index')
                require(dataset.meta.tasks.index[int(actual['task_index'])] == source.meta.tasks.index[int(expected['task_index'])], 'aggregate task differs')
        if 'images' in checks:
            for index in sorted({0, len(source) // 2, len(source) - 1}):
                actual, expected = dataset[offset + index], source[index]
                for name, spec in pipeline.mapping.features.items():
                    if spec.dtype in {'image', 'video'}:
                        _equal(actual[name], expected[name], f'aggregate image {name}')
        metadata = dataset.meta.episodes[episode]
        require((int(metadata['dataset_from_index']), int(metadata['dataset_to_index'])) == (offset, offset + len(source)), 'aggregate episode boundaries differ')
        offset += len(source)
        roots.append(source_root)
    require(dataset.num_frames == offset and dataset.num_episodes == len(rows), 'aggregate frame/episode count differs')
    if 'calibration' in checks:
        validate_aggregation_calibration(roots, root, required=bool(pipeline.calibration))
    if 'images' in checks:
        for name, spec in pipeline.mapping.features.items():
            if spec.dtype == 'video':
                _video_files(root, name, spec.shape, pipeline.fps, offset)
    return {'status': 'passed', 'dataset_root': str(root), 'frames': offset, 'episodes': len(rows), 'sources': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--dataset-root', type=Path)
    inputs.add_argument('--summary', type=Path)
    parser.add_argument('--aggregate-output', type=Path, help='actual aggregate root when using --summary')
    parser.add_argument('--checks', default=','.join(sorted(CHECKS)), help='comma-separated: metadata,values,images,calibration')
    parser.add_argument('--max-image-mae', type=float, default=12.)
    parser.add_argument('--min-image-psnr', type=float, default=24.)
    parser.add_argument('--report', type=Path, help='optional JSON destination; failed checks raise before writing')
    args = parser.parse_args()
    checks = frozenset(args.checks.split(','))
    require(checks and checks <= CHECKS, 'unknown/empty checks')
    require(args.max_image_mae >= 0 and args.min_image_psnr >= 0, 'image thresholds must be non-negative')
    require(args.aggregate_output is None or args.summary is not None, '--aggregate-output requires --summary')
    pipeline = PipelineConfig.load(args.config)
    options = dict(checks=checks, max_mae=args.max_image_mae, min_psnr=args.min_image_psnr)
    report = (verify_episode(args.dataset_root, pipeline, **options) if args.dataset_root else
              verify_aggregate(args.summary, pipeline, aggregate_output=args.aggregate_output, **options))
    text = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.report:
        args.report.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
