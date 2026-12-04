"""Declarative camera calibration mapping, independent of dataset family."""
from copy import deepcopy
from typing import Mapping
import numpy as np

from ..base import CalibrationAdapter, EpisodeCalibration
from ..normalize import (normalize_intrinsics, normalize_extrinsics, UNITS,
                        DISTORTION_NAMES, canonical_distortion_type)
from ..sources import load_source, validate_source, lookup, MISSING
from ..validation import validate_calibration


def _rules(raw):
    return raw if isinstance(raw, list) else [raw]


def _validate_rule(rule, extrinsic=False):
    common = {'source', 'representation', 'required'}
    extra = {'reference_frame', 'direction', 'translation_unit', 'quaternion_order',
             'rotation_field', 'translation_field', 'quaternion_field', 'reference_frame_source'} if extrinsic else set()
    if not isinstance(rule, Mapping) or set(rule)-common-extra:
        raise ValueError('invalid calibration mapping rule keys')
    path = rule.get('source')
    if not isinstance(path, str) or not path or any(not part for part in path.split('.')):
        raise ValueError('calibration rule.source must be a non-empty field path')
    if type(rule.get('required', False)) is not bool:
        raise ValueError('calibration rule.required must be boolean')
    representations = {'matrix44', 'rotation_translation', 'quaternion_translation'} if extrinsic else {'k33', 'k34_zero_column', 'parameters'}
    if rule.get('representation') not in representations:
        raise ValueError('unsupported calibration representation')
    if extrinsic:
        if rule.get('direction') not in {'camera_to_reference', 'reference_to_camera'}:
            raise ValueError('extrinsic direction must be explicitly declared')
        if rule.get('translation_unit') not in UNITS:
            raise ValueError('extrinsic translation_unit must be m, cm or mm')
        if not isinstance(rule.get('reference_frame'), str) or not rule['reference_frame'].strip():
            raise ValueError('extrinsic reference_frame must be explicitly declared')
        if rule['representation'] == 'quaternion_translation' and rule.get('quaternion_order') not in {'xyzw', 'wxyz'}:
            raise ValueError('quaternion_order must be explicitly xyzw or wxyz')
        for key in extra-{'direction', 'translation_unit', 'reference_frame', 'quaternion_order'}:
            if key in rule and (not isinstance(rule[key], str) or not rule[key]):
                raise ValueError(f'extrinsic {key} must be a non-empty string')


def _value(data, rule):
    value = lookup(data, rule['source'])
    if value is MISSING or value is None:
        if rule.get('required', False):
            raise ValueError(f'missing required calibration field: {rule["source"]}')
        return MISSING
    return value


class MappedCalibration(CalibrationAdapter):
    def __init__(self, config):
        if set(config)-{'type', 'source', 'cameras'}:
            raise ValueError('unknown calibration configuration keys')
        self.source = deepcopy(config.get('source', {'type': 'reader_metadata'}))
        validate_source(self.source)
        cameras = config.get('cameras')
        if not isinstance(cameras, Mapping) or not cameras:
            raise ValueError('calibration.cameras must be a non-empty mapping; declare camera conventions explicitly')
        self.rules = deepcopy(dict(cameras))
        for name, spec in self.rules.items():
            if not isinstance(name, str) or not name or not isinstance(spec, Mapping) or set(spec)-{'physical_camera', 'intrinsics', 'extrinsics', 'distortion'}:
                raise ValueError('invalid calibration camera mapping')
            if 'physical_camera' in spec and (not isinstance(spec['physical_camera'], str) or not spec['physical_camera']):
                raise ValueError('physical_camera must be a non-empty source name')
            if not any(key in spec for key in ('intrinsics', 'extrinsics')):
                raise ValueError('camera requires an intrinsics or extrinsics rule')
            if 'intrinsics' in spec:
                rules = _rules(spec['intrinsics'])
                if not rules:
                    raise ValueError('intrinsics rules must not be empty')
                for rule in rules:
                    _validate_rule(rule)
            if 'extrinsics' in spec:
                if not isinstance(spec['extrinsics'], list) or not spec['extrinsics']:
                    raise ValueError('extrinsics must be a non-empty rule list')
                references = []
                for rule in spec['extrinsics']:
                    _validate_rule(rule, extrinsic=True)
                    references.append(rule['reference_frame'])
                if len(references) != len(set(references)):
                    raise ValueError('duplicate extrinsic reference_frame for camera')
            if 'distortion' in spec:
                if 'intrinsics' not in spec:
                    raise ValueError('distortion requires intrinsics rules')
                rule = spec['distortion']
                if (not isinstance(rule, Mapping) or set(rule)-{'source', 'model', 'required'}
                        or not isinstance(rule.get('source'), str) or not rule['source']
                        or type(rule.get('required', False)) is not bool):
                    raise ValueError('invalid distortion rule; declare a supported model and source')
                canonical_distortion_type(rule.get('model'))

    @classmethod
    def from_config(cls, config):
        return cls(config)

    @property
    def physical_cameras(self):
        return {name: spec['physical_camera'] for name, spec in self.rules.items() if 'physical_camera' in spec}

    def validate_bindings(self, cameras):
        unknown = set(self.rules)-set(cameras)
        if unknown:
            raise ValueError(f'calibration references unexported image features: {sorted(unknown)}')
        for name, physical in self.physical_cameras.items():
            if physical != cameras[name].physical_camera:
                raise ValueError(f'physical camera binding mismatch: {name}')

    def validate_source_data(self, data):
        """Adapters may reject unconsumed source calibration fields."""

    def resolve(self, context):
        self.validate_bindings(context.cameras)
        data = load_source(self.source, context)
        self.validate_source_data(data)
        result = {}
        for name, spec in self.rules.items():
            item = {}
            for rule in _rules(spec.get('intrinsics', [])):
                value = _value(data, rule)
                if value is MISSING:
                    continue
                intrinsics = normalize_intrinsics(value, rule['representation'], context.cameras[name].shape)
                if 'camera_intrinsics' in item and not np.allclose(item['camera_intrinsics'], intrinsics['camera_intrinsics'], rtol=1e-6, atol=1e-6):
                    raise ValueError(f'intrinsics representations disagree: {name}')
                for key in ('camera_intrinsics', 'camera_intrinsics_name',
                            'camera_distortion', 'camera_distortion_name',
                            'camera_distortion_type', 'image_width', 'image_height'):
                    item.setdefault(key, intrinsics[key])
            for rule in spec.get('extrinsics', []):
                value = _value(data, rule)
                if value is MISSING:
                    continue
                reference_path = rule.get('reference_frame_source')
                if reference_path:
                    declared = lookup(data, reference_path)
                    if declared is not MISSING and declared is not None and declared != rule['reference_frame']:
                        raise ValueError(f'source reference_frame conflicts with declared convention: {name}')
                item.setdefault('camera_extrinsics', []).append(normalize_extrinsics(value, rule))
            if 'distortion' in spec:
                rule = spec['distortion']; value = _value(data, rule)
                if value is not MISSING:
                    if 'camera_intrinsics' not in item:
                        raise ValueError('distortion requires camera intrinsics')
                    model = canonical_distortion_type(rule['model'])
                    names = DISTORTION_NAMES[model]
                    coefficients = np.asarray(value, dtype=float)
                    if (coefficients.shape != (len(names),)
                            or not np.isfinite(coefficients).all()):
                        raise ValueError(
                            f'invalid distortion coefficient count for {model}: '
                            f'expected {len(names)} values {names}')
                    item['camera_distortion'] = [float(v) for v in coefficients]
                    item['camera_distortion_name'] = list(names)
                    item['camera_distortion_type'] = model
            if item:
                result[name] = item
        validate_calibration(result, context.cameras)
        return EpisodeCalibration(result)
