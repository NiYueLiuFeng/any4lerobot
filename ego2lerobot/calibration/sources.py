"""Episode metadata and sidecar loading; no camera conventions here."""
import json
from pathlib import Path
from typing import Mapping

from ego2lerobot.common.lookup import MISSING, lookup


def validate_source(config):
    if not isinstance(config, Mapping) or set(config)-{'type', 'path', 'required'}:
        raise ValueError('invalid calibration.source keys')
    kind = config.get('type')
    if kind not in {'reader_metadata', 'json', 'yaml'}:
        raise ValueError('calibration.source.type must be reader_metadata, json or yaml')
    if type(config.get('required', True)) is not bool:
        raise ValueError('calibration.source.required must be boolean')
    if kind == 'reader_metadata':
        if 'path' in config:
            raise ValueError('reader_metadata source has no path')
    elif not isinstance(config.get('path'), str) or not config['path'].strip():
        raise ValueError('sidecar calibration source requires a path')


def load_source(config, context):
    if config['type'] == 'reader_metadata':
        value = context.metadata
    else:
        path = Path(config['path']).expanduser()
        if not path.is_absolute():
            base = context.input_path if context.input_path.is_dir() else context.input_path.parent
            path = base / path
        try:
            text = path.read_text(encoding='utf-8')
        except FileNotFoundError:
            if config.get('required', True):
                raise
            return {}
        if config['type'] == 'json':
            value = json.loads(text)
        else:
            import yaml
            value = yaml.safe_load(text)
    if not isinstance(value, Mapping):
        raise ValueError('calibration source must contain an episode metadata object')
    return value
