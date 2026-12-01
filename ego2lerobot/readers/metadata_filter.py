"""Declarative JSON metadata filtering, independent of Zarr and LeRobot."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping

from ego2lerobot.common.lookup import MISSING as _MISSING, lookup as _path_lookup


def _conditions(raw: Any, name: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f'{name} must be a non-empty mapping')
    for key, value in raw.items():
        if not isinstance(key, str) or not key or any(not part for part in key.split('.')):
            raise ValueError(f'{name} keys must be non-empty dotted field paths')
        if isinstance(value, Mapping):
            if set(value)!={'exists'} or not isinstance(value['exists'],bool):
                raise ValueError(f'{name}.{key} operator must be {{exists: true/false}}')
            continue
        values = value if isinstance(value, list) else [value]
        if not values or any(not isinstance(v, (str, int, float, bool, type(None))) for v in values):
            raise ValueError(f'{name}.{key} must be a scalar or non-empty list of scalars')
    return deepcopy(dict(raw))


def _lookup(payload: Any, path: str) -> Any:
    return _path_lookup(payload, path, sequences=(list,))


def _equal(actual: Any, expected: Any) -> bool:
    # JSON booleans are not numeric values, despite Python's True == 1.
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    return actual == expected


def _matches_group(payload: Mapping[str, Any], conditions: Mapping[str, Any]) -> tuple[bool, bool]:
    matched = True
    missing = False
    for field, expected in conditions.items():
        actual = _lookup(payload, field)
        if isinstance(expected, Mapping):
            present = actual is not _MISSING
            matched = matched and present == expected['exists']
            missing = missing or (not present and expected['exists'])
            continue
        if actual is _MISSING:
            missing = True
            matched = False
        elif not any(_equal(actual, v) for v in (expected if isinstance(expected, list) else [expected])):
            matched = False
    return matched, missing


class MetadataFilter:
    """All common conditions AND at least one optional any_of condition group."""

    def __init__(self, config: Mapping[str, Any]):
        if not isinstance(config, Mapping):
            raise ValueError('reader.filter must be a mapping')
        unknown = set(config) - {'metadata_file', 'conditions', 'any_of'}
        if unknown:
            raise ValueError(f'unknown reader.filter keys: {sorted(unknown)}')
        filename = config.get('metadata_file')
        if not isinstance(filename, str) or not filename or filename == '.':
            raise ValueError('reader.filter.metadata_file must be an episode-relative file path')
        path = Path(filename)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('reader.filter.metadata_file must stay within the episode directory')
        self.metadata_file = path
        self.conditions = _conditions(config['conditions'], 'reader.filter.conditions') if 'conditions' in config else {}
        self.any_of: list[dict[str, Any]] = []
        if 'any_of' in config:
            groups = config['any_of']
            if not isinstance(groups, list) or not groups:
                raise ValueError('reader.filter.any_of must be a non-empty list of condition mappings')
            self.any_of = [_conditions(group, 'reader.filter.any_of') for group in groups]
        if not self.conditions and not self.any_of:
            raise ValueError('reader.filter needs conditions or any_of')
        self.reset_stats()

    def describe(self) -> dict[str, Any]:
        result: dict[str, Any] = {'metadata_file': self.metadata_file.as_posix()}
        if self.conditions:
            result['conditions'] = deepcopy(self.conditions)
        if self.any_of:
            result['any_of'] = deepcopy(self.any_of)
        return result

    def reset_stats(self) -> None:
        self.counts: Counter[str] = Counter()
        self.error_examples: list[dict[str, str]] = []

    def stats(self) -> dict[str, Any]:
        return {**{key: self.counts[key] for key in ('checked', 'matched', 'not_matched', 'missing_fields', 'errors')},
                'error_examples': deepcopy(self.error_examples)}

    def record_error(self, path: Path, error: Exception) -> None:
        self.counts['checked'] += 1
        self.counts['errors'] += 1
        if len(self.error_examples) < 20:
            self.error_examples.append({'path': str(path), 'error': f'{type(error).__name__}: {error}'})

    def matches(self, episode: Path, *, payload: Mapping[str, Any] | None = None, track: bool = True) -> bool:
        """Match one episode; bad metadata is skipped and reported during discovery.

        Callers may supply an already-read payload for this metadata file.
        Conversion uses track=False so a changed/missing file fails the task.
        """
        path = episode / self.metadata_file
        try:
            if payload is None:
                payload = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(payload, Mapping):
                raise ValueError('metadata JSON must be an object')
        except (OSError, ValueError) as exc:
            if not track:
                raise ValueError(f'cannot read filter metadata {path}: {exc}') from exc
            self.record_error(path, exc)
            return False
        common, missing = _matches_group(payload, self.conditions)
        groups = [_matches_group(payload, group) for group in self.any_of]
        matched = common and (not groups or any(result[0] for result in groups))
        missing = missing or any(result[1] for result in groups)
        if track:
            self.counts['checked'] += 1
            self.counts['matched' if matched else 'not_matched'] += 1
            if not matched and missing:
                self.counts['missing_fields'] += 1
        return matched
