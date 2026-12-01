"""Dotted paths: literal keys win at every mapping level."""
from collections.abc import Mapping

MISSING = object()


def lookup(value, path, *, sequences=(list, tuple), attributes=False, integer_indices=False):
    if isinstance(value, Mapping):
        if path in value:
            return value[path]
        parts = path.split('.')
        for end in range(len(parts) - 1, 0, -1):
            prefix = '.'.join(parts[:end])
            if prefix in value:
                return lookup(value[prefix], '.'.join(parts[end:]), sequences=sequences,
                              attributes=attributes, integer_indices=integer_indices)
        return MISSING
    head, separator, tail = path.partition('.')
    if isinstance(value, sequences):
        try:
            index = int(head) if integer_indices or head.isdecimal() else -1
        except ValueError:
            return MISSING
        if index < 0 or index >= len(value):
            return MISSING
        item = value[index]
    elif attributes and hasattr(value, head):
        item = getattr(value, head)
    else:
        return MISSING
    return lookup(item, tail, sequences=sequences, attributes=attributes,
                  integer_indices=integer_indices) if separator else item
