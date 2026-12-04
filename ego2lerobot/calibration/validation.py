"""Validate the version-2 standard object for every adapter and storage reader."""
from collections.abc import Mapping
import numpy as np
from .normalize import (DISTORTION_NAMES, INTRINSICS_NAMES,
                        canonical_distortion_type, rigid_matrix)

_INTRINSICS_FIELDS = {
    'camera_intrinsics', 'camera_intrinsics_name', 'camera_distortion',
    'camera_distortion_name', 'camera_distortion_type', 'image_width',
    'image_height',
}
_DISTORTION_FIELDS = {'camera_distortion', 'camera_distortion_name',
                      'camera_distortion_type'}


def _validate_distortion(item, name):
    missing = _DISTORTION_FIELDS - set(item)
    if missing:
        raise ValueError(
            f'camera distortion metadata is incomplete for {name}: '
            f'missing {sorted(missing)}'
        )
    model = canonical_distortion_type(item['camera_distortion_type'])
    names = DISTORTION_NAMES[model]
    coefficients = item['camera_distortion']
    if not isinstance(coefficients, list) or len(coefficients) != len(names) \
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and np.isfinite(v) for v in coefficients):
        raise ValueError(
            f'camera_distortion must be {len(names)} finite numbers {names} '
            f'for {model}'
        )
    if item['camera_distortion_name'] != names:
        raise ValueError(
            f'camera_distortion_name must be {names} for {model}'
        )


def validate_calibration(value, cameras=None):
    if not isinstance(value, Mapping):
        raise ValueError('calibration must be an object')
    for name, item in value.items():
        if not isinstance(name, str) or not name or not isinstance(item, Mapping):
            raise ValueError('calibration cameras must be named objects')
        if cameras is not None and name not in cameras:
            raise ValueError(f'calibration references an unexported camera: {name}')
        if not item or set(item) - (_INTRINSICS_FIELDS | {'camera_extrinsics'}):
            raise ValueError(f'invalid calibration fields for {name}')
        if 'camera_intrinsics' in item:
            values = item['camera_intrinsics']
            if (not isinstance(values, list) or len(values) != len(INTRINSICS_NAMES)
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and np.isfinite(v) for v in values)):
                raise ValueError(f'camera_intrinsics must be {len(INTRINSICS_NAMES)} finite numbers '
                                 f'[fx, fy, cx, cy]')
            if values[0] <= 0 or values[1] <= 0:
                raise ValueError('camera_intrinsics requires positive fx and fy')
            if item.get('camera_intrinsics_name') != INTRINSICS_NAMES:
                raise ValueError(f'camera_intrinsics_name must be {INTRINSICS_NAMES}')
            _validate_distortion(item, name)
            for key in ('image_width', 'image_height'):
                if type(item.get(key)) is not int or item[key] <= 0:
                    raise ValueError('image dimensions must be positive integers')
            if cameras is not None and (item['image_height'], item['image_width']) != cameras[name].shape[:2]:
                raise ValueError('calibration dimensions disagree with output images')
        elif set(item) & (_INTRINSICS_FIELDS - {'camera_intrinsics'}):
            raise ValueError(f'intrinsics metadata requires camera_intrinsics for {name}')
        if 'camera_extrinsics' in item:
            poses = item['camera_extrinsics']
            if not isinstance(poses, list) or not poses:
                raise ValueError('camera_extrinsics must be a non-empty list')
            references = set()
            for spec in poses:
                keys = {'reference_frame', 'transform_direction', 'translation_unit', 'rotation_matrix', 'translation_vector'}
                if not isinstance(spec, Mapping) or set(spec) != keys:
                    raise ValueError('invalid camera_extrinsics fields')
                reference = spec['reference_frame']
                if not isinstance(reference, str) or not reference.strip() or reference in references:
                    raise ValueError('extrinsic reference frames must be non-empty and unique per camera')
                references.add(reference)
                if spec['transform_direction'] != 'camera_to_reference' or spec['translation_unit'] != 'm':
                    raise ValueError('standard extrinsics must be camera_to_reference in metres')
                rotation = np.asarray(spec['rotation_matrix'], dtype=float)
                translation = np.asarray(spec['translation_vector'], dtype=float)
                if rotation.shape != (3, 3) or translation.shape != (3,):
                    raise ValueError('standard R/t must be 3x3 and 3-vector')
                matrix = np.eye(4); matrix[:3, :3] = rotation; matrix[:3, 3] = translation
                rigid_matrix(matrix)
