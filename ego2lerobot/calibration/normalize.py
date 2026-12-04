"""Explicit camera representations, units and rigid-transform direction."""
from typing import Mapping
import numpy as np

UNITS = {'m': 1., 'cm': .01, 'mm': .001}

#: Standard flat intrinsics layout stored in ``camera_intrinsics``.
#: Distortion is stored separately, so the intrinsic matrix has four values.
INTRINSICS_NAMES = ['fx', 'fy', 'cx', 'cy']

#: Supported distortion models and the exact coefficient names written to
#: ``camera_distortion_name``.  ``camera_distortion_type`` is the canonical key.
DISTORTION_NAMES = {
    'brown_conrady': ['k1', 'k2', 'p1', 'p2', 'k3'],
    'double_sphere': ['xi', 'alpha'],
}

#: Accepted aliases in configs and stored records, normalized to the canonical
#: name above.  ``brown_corady`` is a common misspelling kept for compatibility.
DISTORTION_ALIASES = {
    'brown_corady': 'brown_conrady',
    'opencv_brown_conrady': 'brown_conrady',
}


def canonical_distortion_type(value):
    """Return the canonical model name or raise for an unsupported model."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('distortion model must be a non-empty string')
    name = DISTORTION_ALIASES.get(value, value)
    if name not in DISTORTION_NAMES:
        raise ValueError(
            f'unsupported distortion model: {value!r}; '
            f'available: {sorted(DISTORTION_NAMES)}'
        )
    return name


def distortion_names(model):
    """Return the coefficient names for a distortion model."""
    return list(DISTORTION_NAMES[canonical_distortion_type(model)])


def camera_matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1], rtol=0, atol=1e-8)):
        raise ValueError('invalid camera intrinsics: expected finite pinhole K')
    return matrix


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8)):
        raise ValueError('extrinsics must be a finite homogeneous 4x4 transform')
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-5)):
        raise ValueError('extrinsic rotation is not a proper rotation matrix')
    return matrix


def normalize_intrinsics(value, representation, shape):
    if representation == 'k34_zero_column':
        matrix = np.asarray(value, dtype=np.float64)
        if matrix.shape != (3, 4) or not np.allclose(matrix[:, 3], 0, rtol=0, atol=1e-10):
            raise ValueError('intrinsics must be [K | 0]; invalid fourth column')
        value = matrix[:, :3]
    elif representation == 'parameters':
        if not isinstance(value, Mapping):
            raise ValueError('intrinsics parameters must be an fx/fy/cx/cy mapping')
        for key, expected in [('height', shape[0]), ('width', shape[1])]:
            if key in value and value[key] != expected:
                raise ValueError('intrinsics dimensions disagree with output images')
        value = [[value['fx'], 0, value['cx']], [0, value['fy'], value['cy']], [0, 0, 1]]
    elif representation != 'k33':
        raise ValueError(f'unsupported intrinsics representation: {representation}')
    matrix = camera_matrix(value)
    # No distortion rule means "no distortion": a zero Brown-Conrady model.
    zero = ['brown_conrady', [0.0] * len(DISTORTION_NAMES['brown_conrady'])]
    return {'camera_intrinsics': [float(matrix[0, 0]), float(matrix[1, 1]),
                                  float(matrix[0, 2]), float(matrix[1, 2])],
            'camera_intrinsics_name': list(INTRINSICS_NAMES),
            'camera_distortion': zero[1],
            'camera_distortion_name': distortion_names(zero[0]),
            'camera_distortion_type': zero[0],
            'image_width': shape[1], 'image_height': shape[0]}


def normalize_extrinsics(value, rule):
    representation = rule['representation']
    if representation == 'matrix44':
        matrix = rigid_matrix(value).copy()
    else:
        if not isinstance(value, Mapping):
            raise ValueError('pose must contain rotation/quaternion and translation')
        translation = np.asarray(value[rule.get('translation_field', 'translation_vector')], dtype=np.float64)
        if translation.shape != (3,):
            raise ValueError('translation must have three components')
        matrix = np.eye(4)
        matrix[:3, 3] = translation
        if representation == 'rotation_translation':
            rotation = np.asarray(value[rule.get('rotation_field', 'rotation_matrix')], dtype=np.float64)
            if rotation.shape != (3, 3):
                raise ValueError('rotation must be 3x3')
        elif representation == 'quaternion_translation':
            q = np.asarray(value[rule.get('quaternion_field', 'quaternion')], dtype=np.float64)
            if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1, atol=1e-5, rtol=0):
                raise ValueError('quaternion must have four finite unit components')
            q = q / np.linalg.norm(q)
            if rule['quaternion_order'] == 'wxyz':
                q = q[[1, 2, 3, 0]]
            x, y, z, w = q
            rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                                 [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        else:
            raise ValueError(f'unsupported extrinsics representation: {representation}')
        matrix[:3, :3] = rotation
        rigid_matrix(matrix)
    matrix[:3, 3] *= UNITS[rule['translation_unit']]
    if rule['direction'] == 'reference_to_camera':
        rotation = matrix[:3, :3].copy()
        matrix[:3, :3] = rotation.T
        matrix[:3, 3] = -rotation.T @ matrix[:3, 3]
    return {'reference_frame': rule['reference_frame'],
            'transform_direction': 'camera_to_reference', 'translation_unit': 'm',
            'rotation_matrix': matrix[:3, :3].tolist(), 'translation_vector': matrix[:3, 3].tolist()}
