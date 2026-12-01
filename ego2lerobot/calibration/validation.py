"""Validate the version-1 standard object for every adapter and storage reader."""
from collections.abc import Mapping
import numpy as np
from .normalize import camera_matrix, rigid_matrix, DISTORTION_MODELS


def validate_calibration(value, cameras=None):
    if not isinstance(value, Mapping):
        raise ValueError('calibration must be an object')
    for name, item in value.items():
        if not isinstance(name, str) or not name or not isinstance(item, Mapping):
            raise ValueError('calibration cameras must be named objects')
        if cameras is not None and name not in cameras:
            raise ValueError(f'calibration references an unexported camera: {name}')
        if not item or set(item)-{'camera_intrinsics', 'camera_extrinsics'}:
            raise ValueError(f'invalid calibration fields for {name}')
        if 'camera_intrinsics' in item:
            spec = item['camera_intrinsics']
            if not isinstance(spec, Mapping) or set(spec)-{'camera_matrix', 'image_width', 'image_height', 'distortion_model', 'distortion_coefficients'}:
                raise ValueError(f'invalid camera_intrinsics fields for {name}')
            camera_matrix(spec.get('camera_matrix'))
            for key in ('image_width', 'image_height'):
                if type(spec.get(key)) is not int or spec[key] <= 0:
                    raise ValueError('image dimensions must be positive integers')
            if cameras is not None and (spec['image_height'], spec['image_width']) != cameras[name].shape[:2]:
                raise ValueError('calibration dimensions disagree with output images')
            if 'distortion_coefficients' in spec or 'distortion_model' in spec:
                expected = DISTORTION_MODELS.get(spec.get('distortion_model'))
                coefficients = np.asarray(spec.get('distortion_coefficients'), dtype=float)
                if expected is None or coefficients.shape != (expected,) or not np.isfinite(coefficients).all():
                    raise ValueError('invalid distortion model/coefficient count')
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
