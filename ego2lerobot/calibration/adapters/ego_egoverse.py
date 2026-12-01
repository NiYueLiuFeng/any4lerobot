"""EgoVerse metadata structure checks; all camera conventions come from config."""
from collections.abc import Mapping
from .mapped import MappedCalibration, _rules


class EgoEgoverseCalibration(MappedCalibration):
    def validate_source_data(self, data):
        if data.get('camera_intrinsics') is not None and not any(
                rule['source'] == 'camera_intrinsics' for camera in self.rules.values()
                for rule in _rules(camera.get('intrinsics', []))):
            raise ValueError('unmapped camera_intrinsics; update calibration config')
        if data.get('camera_extrinsics') is not None:
            raise ValueError('unmapped camera_extrinsics layout; use explicit mapped calibration rules')
        for root, rule_name in [('intrinsics', 'intrinsics'), ('extrinsics', 'extrinsics')]:
            values = data.get(root)
            if values is None:
                continue
            if not isinstance(values, Mapping):
                raise ValueError(f'{root} must be a camera/reference mapping or null')
            consumed = {rule['source'][len(root)+1:]
                        for camera in self.rules.values()
                        for rule in _rules(camera.get(rule_name, []))
                        if rule['source'].startswith(root+'.')}
            unknown = set(values)-consumed
            if unknown:
                raise ValueError(f'unmapped {root} entries: {sorted(unknown)}; update calibration config')
