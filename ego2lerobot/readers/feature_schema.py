"""Exact declared feature schemas, independent of routing and source FPS."""
from copy import deepcopy
from typing import Any, Mapping


def normalize_features(features: Any) -> dict:
    if not isinstance(features, Mapping) or not features:
        raise ValueError('features must be a non-empty mapping')
    result = {}
    for name, spec in features.items():
        if (not isinstance(name, str) or not isinstance(spec, Mapping)
                or not isinstance(spec.get('dtype'), str)
                or not isinstance(spec.get('shape'), list)):
            raise ValueError(f'invalid declared feature schema: {name!r}')
        shape = spec['shape']
        if name == 'annotations':
            if len(shape) != 1 or not (shape[0] == 'A' or type(shape[0]) is int and shape[0] >= 0):
                raise ValueError('annotations shape must be a variable-length vector')
            shape = ['A']
        elif any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f'invalid feature shape: {name!r}')
        result[name] = {'dtype': spec['dtype'], 'shape': list(shape)}
    return result


class FeatureSchemas:
    def __init__(self, schemas):
        if not isinstance(schemas, list) or not schemas:
            raise ValueError('reader.feature_schemas must be a non-empty list')
        self.schemas = [normalize_features(schema) for schema in schemas]

    def describe(self):
        return deepcopy(self.schemas)

    def validate(self, features):
        actual = normalize_features(features)
        if actual not in self.schemas:
            expected = self.schemas[0]
            added = sorted(set(actual) - set(expected))
            missing = sorted(set(expected) - set(actual))
            changed = sorted(name for name in set(actual) & set(expected)
                             if actual[name] != expected[name])
            raise ValueError('episode features do not match reader.feature_schemas; '
                             f'first allowed schema difference: added={added}, missing={missing}, '
                             f'dtype_or_shape_changed={changed}; regenerate configs for new schemas')
