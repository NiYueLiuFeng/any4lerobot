"""Registered episode calibration adapters and shared standard Parquet storage."""
from collections.abc import Mapping
from importlib import import_module

from .base import CalibrationAdapter, CameraBinding, EpisodeCalibration, EpisodeContext
from .adapters.mapped import MappedCalibration
from .adapters.ego_egoverse import EgoEgoverseCalibration
from .validation import validate_calibration
from .storage import (CALIBRATION_COLUMNS, episode_parquet_paths, has_episode_calibration,
                      iter_episode_calibrations, write_calibration_records,
                      validate_aggregation_calibration)

_ADAPTERS = {'mapped': MappedCalibration, 'ego_egoverse': EgoEgoverseCalibration}


def register_calibration(kind, adapter):
    if not isinstance(kind, str) or not kind or kind in _ADAPTERS:
        raise ValueError('calibration adapter name must be non-empty and unique')
    if not isinstance(adapter, type) or not issubclass(adapter, CalibrationAdapter):
        raise TypeError('adapter must implement CalibrationAdapter')
    _ADAPTERS[kind] = adapter


def make_calibration(config):
    if config is None or config == {}:
        return None
    if not isinstance(config, Mapping):
        raise ValueError('calibration must be a mapping')
    kind = config.get('type')
    if not isinstance(kind, str):
        raise ValueError(f'unknown calibration type: {kind!r}; available: {sorted(_ADAPTERS)}')
    if kind in _ADAPTERS:
        factory = _ADAPTERS[kind]
    elif ':' in kind:
        module, name = kind.split(':', 1)
        if not module or not name or ':' in name:
            raise ValueError('custom calibration type must be module:Class')
        try:
            factory = getattr(import_module(module), name)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f'cannot import calibration adapter {kind!r}') from exc
        if not isinstance(factory, type) or not issubclass(factory, CalibrationAdapter):
            raise ValueError('custom calibration type must implement CalibrationAdapter')
    else:
        raise ValueError(f'unknown calibration type: {kind!r}; available: {sorted(_ADAPTERS)}')
    adapter = factory.from_config(config)
    if not isinstance(adapter, CalibrationAdapter):
        raise ValueError('calibration factory must return a CalibrationAdapter')
    return adapter


def camera_bindings(mapping, reader, adapter):
    overrides = getattr(adapter, 'physical_cameras', {})
    cameras = {}
    for name, spec in mapping.features.items():
        if spec.dtype not in {'image', 'video'}:
            continue
        if len(spec.sources) != 1 or spec.combine != 'first' or spec.lookahead_frames:
            raise ValueError('calibration requires one current physical source per image feature')
        if spec.shape is None or len(spec.shape) != 3:
            raise ValueError('calibration images require a declared HWC shape')
        for transform in (*spec.sources[0].transforms, *spec.transforms):
            if transform.op not in {'identity', 'astype', 'as_image'}:
                raise ValueError(f'unsupported calibrated image geometry transform: {name}: {transform.op}')
        physical = overrides[name] if name in overrides else reader.physical_camera(spec.sources[0].name)
        cameras[name] = CameraBinding(physical, tuple(spec.shape))
    adapter.validate_bindings(cameras)
    return cameras


def resolve_episode_calibration(pipeline, input_path, metadata):
    from pathlib import Path
    adapter = make_calibration(pipeline.calibration)
    if adapter is None:
        return None
    cameras = camera_bindings(pipeline.mapping, pipeline.reader, adapter)
    result = adapter.resolve(EpisodeContext(Path(input_path), metadata, cameras)).to_dict()
    validate_calibration(result, cameras)
    return result
