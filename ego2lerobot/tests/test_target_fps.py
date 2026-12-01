"""Target timing is independent of optional source-FPS selection."""
import json
from pathlib import Path
import tempfile
import unittest

from ego2lerobot.config import PipelineConfig
from ego2lerobot.common.types import ConversionTask
from ego2lerobot.convert.worker import _write_conversion_meta


def payload():
    return {'repo_id':'test/timing','output_root':'unused','fps':30,
            'reader':{'type':'ego_egoverse','arrays':{'state':'pose','clock':'obs_rgb_timestamps_ns'},
                      'images':{},'filter':{'metadata_file':'zarr.json',
                      'conditions':{'attributes.embodiment':'test_arm'}}},
            'features':{'observation.state':{'dtype':'float32','shape':[2],'source':'state'},
                        'action':{'dtype':'float32','shape':[2],'source':'state','transforms':[{'op':'zeros_like'}]},
                        'observation.timestamp_ns':{'dtype':'int64','shape':[1],'source':'clock'}}}


class TargetFpsTest(unittest.TestCase):
    def test_source_filter_is_optional_and_independent_of_target_fps(self):
        for allowed,expected in ((None,[True,True,True]),(30,[False,True,False]),([21,30],[True,True,False])):
            raw=payload()
            if allowed is not None:raw['reader']['filter']['conditions']['attributes.fps']=allowed
            pipeline=PipelineConfig.from_dict(raw)
            self.assertEqual(pipeline.fps,30)
            self.assertEqual((pipeline.reader.start,pipeline.reader.stop,pipeline.reader.stride),(0,None,1))
            for source_fps,match in zip((21,30,59),expected):
                attrs={'embodiment':'test_arm','fps':source_fps}
                self.assertEqual(pipeline.reader.metadata_filter.matches(Path('.'),payload={'attributes':attrs},track=False),match)

    def test_conversion_provenance_records_both_time_axes(self):
        config=PipelineConfig.from_dict(payload())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);task=ConversionTask('episode',root/'zarr.json',root)
            _write_conversion_meta(task,config,root,492,source_attrs={'fps':21,'total_frames':492,'features':{'obs_rgb_timestamps_ns':{}}})
            info=json.loads((root/'_conversion.json').read_text())
            self.assertEqual((info['source_fps'],info['target_fps']),(21,30))
            self.assertEqual(info['time_axis']['mode'],'frame_index_over_target_fps')
            self.assertFalse(info['time_axis']['resampled'])
            self.assertEqual(info['time_axis']['timestamp_sources'],{'observation.timestamp_ns':['clock']})

    def test_raw_nanosecond_values_are_not_scaled_to_target_fps(self):
        import numpy as np
        config=PipelineConfig.from_dict(payload())
        original=np.array([1740000000123456789],dtype=np.int64)
        values=config.mapping.resolve({'state':np.array([1.,2.]),'clock':original})
        np.testing.assert_array_equal(values['observation.timestamp_ns'],original)
        self.assertEqual(values['observation.timestamp_ns'].dtype,np.int64)
        from ego2lerobot.demo.verify_dataset import _equal
        with self.assertRaises(AssertionError):
            _equal(original + 1, original, 'nanosecond precision')


if __name__=='__main__':unittest.main()
