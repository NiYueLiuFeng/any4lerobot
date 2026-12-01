"""Semantic checks for standard configs and explicit placeholder actions."""
import json
import unittest
from pathlib import Path

import numpy as np

from ego2lerobot.config import PipelineConfig
from ego2lerobot.mapping.config import apply_transform
from ego2lerobot.mapping import MappingError
from ego2lerobot.readers.ego_egoverse import _load_annotations


CONFIGS = Path(__file__).resolve().parents[1] / 'configs/egoverse_20261009_30fps'


class StandardConfigsTest(unittest.TestCase):
    def test_configured_actions(self):
        profiles = json.loads((CONFIGS/'index.json').read_text())['profiles']
        self.assertEqual(len(profiles), 16)
        for profile in profiles:
            path = CONFIGS/profile['config']
            config = PipelineConfig.load(path)
            features = config.mapping.features
            self.assertEqual('observation.states.eye_gaze' in features, 'obs_eye_gaze' in profile['source_features'])
            if 'observation.states.eye_gaze' in features:
                gaze = features['observation.states.eye_gaze']
                with self.assertRaises(MappingError):
                    gaze.resolve({})
                np.testing.assert_array_equal(gaze.resolve({'obs_eye_gaze':np.array([1.,2.,3.])}), [1.,2.,3.])
            self.assertTrue(config.mapping.task.resolve({'attrs':{'task_description':'  '}}).strip())
            spec = config.mapping.features['action']
            self.assertEqual(config.mapping.features['annotations'].sources[0].name, 'attrs.annotations')
            self.assertEqual([t.op for t in config.mapping.features['annotations'].transforms], ['to_json'])
            self.assertFalse(any(k.endswith(('_valid','_exist')) for k in config.mapping.features))
            if config.mapping.robot_type.startswith(('eva_','yam_')):
                record = {s.name: np.arange(6 if s.name.endswith('joints') else 1, dtype=np.float32) for s in spec.sources}
                expected = np.concatenate([record[s.name] for s in spec.sources])
                np.testing.assert_array_equal(spec.resolve(record), expected)
                continue
            with self.subTest(path=path.name):
                record = {s.name: np.full(7, np.nan) for s in spec.sources}
                result = spec.resolve(record)
                np.testing.assert_array_equal(result, np.zeros(spec.shape, dtype=np.float32))
                self.assertEqual(result.dtype, np.float32)

    def test_annotation_bytes_to_json_roundtrip(self):
        annotations = [{'label':'拿杯子', 'start':1, 'end':3}, {'success':True}]
        node = np.array([json.dumps(x, ensure_ascii=False).encode('utf8') for x in annotations], dtype=object)
        decoded = _load_annotations({'annotations':node})
        self.assertEqual(json.loads(apply_transform('to_json', decoded)), annotations)
        self.assertEqual(json.loads(apply_transform('to_json', [])), [])


if __name__ == '__main__':
    unittest.main()
