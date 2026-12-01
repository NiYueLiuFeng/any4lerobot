"""Release configs must route observed schemas and retain every raw feature."""
from pathlib import Path
import unittest
from ego2lerobot.config import PipelineConfig
from ego2lerobot.mapping import MappingError
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


class ReleaseConfigsTest(unittest.TestCase):
    def test_keypoint_names_follow_source_layout_without_reordering_values(self):
        mano=('wrist thumb_cmc thumb_mcp thumb_ip thumb_tip index_mcp index_pip index_dip index_tip '
              'middle_mcp middle_pip middle_dip middle_tip ring_mcp ring_pip ring_dip ring_tip '
              'little_mcp little_pip little_dip little_tip').split()
        aria=('thumb_tip index_tip middle_tip ring_tip little_tip wrist thumb_mcp thumb_ip '
              'index_mcp index_pip index_dip middle_mcp middle_pip middle_dip ring_mcp ring_pip ring_dip '
              'little_mcp little_pip little_dip palm_center').split()
        checked=0
        for path in (ROOT/'configs/egoverse_20261009_30fps').glob('*.yaml'):
            config=PipelineConfig.load(path)
            for spec in config.mapping.features.values():
                if not spec.sources:continue
                source=spec.sources[0].name
                if not source.endswith(('obs_keypoints','obs_aria_keypoints')):continue
                side=source.split('.')[0]
                points=aria if source.endswith('obs_aria_keypoints') else mano
                expected=tuple(f'{side}_{point}_{axis}' for point in points for axis in 'xyz')
                with self.subTest(config=path.name,source=source):
                    self.assertEqual(spec.key_name,expected)
                    self.assertEqual(spec.to_lerobot()['names'],list(expected))
                    values=np.arange(63,dtype=np.float64)
                    np.testing.assert_array_equal(spec.resolve({source:values}),values.astype(np.float32).reshape(21,3))
                checked+=1
        self.assertGreater(checked,0)



    def test_dotted_raw_fields_are_preserved_without_padding_or_masks(self):
        path=ROOT/'configs/egoverse_20261009_30fps/human_bimanual_480x640_30fps_with_rgb_timestamp_with_aria_keypoints.yaml'
        config=PipelineConfig.load(path)
        feature=config.mapping.features['observation.states.hand_aria_keypoints_left']
        expected=np.arange(63,dtype=np.float32).reshape(21,3)
        np.testing.assert_array_equal(feature.resolve({'left.obs_aria_keypoints':expected.reshape(63)}),expected)
        np.testing.assert_array_equal(feature.resolve({'left':{'obs_aria_keypoints':expected.reshape(63)}}),expected)
        with self.assertRaises(MappingError):feature.resolve({})



if __name__=='__main__':unittest.main()
