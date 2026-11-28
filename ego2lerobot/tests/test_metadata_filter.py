"""Reader metadata selection must happen before conversion tasks are built."""
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

from ego2lerobot.config import PipelineConfig
from ego2lerobot.convert.run import plan_conversion
from ego2lerobot.readers.ego_egoverse import EgoEgoverseReader
from ego2lerobot.readers.metadata_filter import MetadataFilter

CONFIGS = Path(__file__).resolve().parents[1] / 'configs/egoverse_20261009_30fps'


class MetadataFilterTest(unittest.TestCase):
    def test_exists_condition_distinguishes_absent_and_null(self):
        for expected in (False,True):
            filt=MetadataFilter({'metadata_file':'zarr.json','conditions':{'attributes.features.obs_rgb_timestamps_ns':{'exists':expected}}})
            for features,present in (({},False),({'obs_rgb_timestamps_ns':None},True),({'obs_rgb_timestamps_ns':{'shape':[]}},True)):
                self.assertEqual(filt.matches(Path('.'),payload={'attributes':{'features':features}},track=False),present==expected)
            self.assertEqual(MetadataFilter(filt.describe()).describe(),filt.describe())
        for invalid in ({'exists':1},{'exists':True,'other':0},{'other':True}):
            with self.assertRaises(ValueError):MetadataFilter({'metadata_file':'zarr.json','conditions':{'x':invalid}})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def episode(self, name, attrs):
        path = self.root / name / 'zarr.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'node_type':'group', 'attributes':attrs}))
        return path

    def test_and_list_exact_values_missing_and_null(self):
        filt = MetadataFilter({'metadata_file':'zarr.json', 'conditions':{'attributes.embodiment':['scale','scale_bimanual'], 'attributes.hand_used':'Right'}})
        path = self.episode('right', {'embodiment':'scale','hand_used':'Right'})
        self.assertTrue(filt.matches(path.parent))
        for attrs in ({'embodiment':'scale','hand_used':'Left'}, {'embodiment':'scale','hand_used':'right'}, {'embodiment':'eva_right_arm','hand_used':'Right'}, {'embodiment':'scale'}):
            self.assertFalse(filt.matches(path.parent, payload={'attributes':attrs}))
        null = MetadataFilter({'metadata_file':'zarr.json','conditions':{'attributes.x':None}})
        self.assertTrue(null.matches(path.parent,payload={'attributes':{'x':None}}))
        self.assertFalse(null.matches(path.parent,payload={'attributes':{}}))
        flag = MetadataFilter({'metadata_file':'zarr.json','conditions':{'x':True}})
        self.assertFalse(flag.matches(path.parent,payload={'x':1}))
        self.assertEqual(filt.stats()['missing_fields'],1)

    def test_array_index_paths_preserve_literal_dotted_keys(self):
        filt=MetadataFilter({'metadata_file':'zarr.json','conditions':{'attributes.features.images.front_1.shape.0':480,'attributes.features.images.front_1.shape.1':640}})
        payload={'attributes':{'features':{'images.front_1':{'shape':[480,640,3]}}}}
        self.assertTrue(filt.matches(self.root,payload=payload))
        payload['attributes']['features']['images.front_1']['shape'][0]=360
        self.assertFalse(filt.matches(self.root,payload=payload))
        for field in ('shape.3','shape.-1','shape.width'):
            other=MetadataFilter({'metadata_file':'zarr.json','conditions':{field:None}})
            self.assertFalse(other.matches(self.root,payload={'shape':[480,640,3]}))

    def test_any_of_and_common_conditions_and_roundtrip(self):
        filt = MetadataFilter({'metadata_file':'zarr.json', 'conditions':{'attributes.fps':30}, 'any_of':[{'attributes.embodiment':'scale','attributes.hand_used':'Both'},{'attributes.embodiment':'scale_bimanual'}]})
        for attrs, expected in (({'fps':30,'embodiment':'scale','hand_used':'Both'},True), ({'fps':30,'embodiment':'scale_bimanual'},True), ({'fps':30,'embodiment':'scale','hand_used':'Right'},False), ({'fps':20,'embodiment':'scale_bimanual'},False)):
            self.assertEqual(filt.matches(self.root,payload={'attributes':attrs}),expected)
        reader = EgoEgoverseReader(filter=filt.describe())
        self.assertEqual(EgoEgoverseReader.from_config(reader.describe()).describe(),reader.describe())

    def test_custom_metadata_file_and_error_diagnostics(self):
        path = self.episode('ep', {'embodiment':'aria_bimanual'})
        filt = MetadataFilter({'metadata_file':'metadata/info.json','conditions':{'camera.id':'front'}})
        self.assertFalse(filt.matches(path.parent))
        metadata = path.parent/'metadata/info.json'
        metadata.parent.mkdir()
        metadata.write_text('{broken')
        self.assertFalse(filt.matches(path.parent))
        metadata.write_text(json.dumps({'camera':{'id':'front'}}))
        reader = EgoEgoverseReader(filter=filt.describe())
        self.assertTrue(reader.accepts_input(path))
        path.write_text('[]')
        self.assertFalse(reader.accepts_input(path))
        self.assertEqual(reader.discovery_stats()['errors'],1)
        metadata.write_text('[]')
        self.assertFalse(filt.matches(path.parent))
        with self.assertRaisesRegex(ValueError,'cannot read filter metadata'):
            filt.matches(path.parent,track=False)
        stats = filt.stats()
        self.assertEqual(stats['errors'],3)
        self.assertEqual(len(stats['error_examples']),3)
        for _ in range(30):
            filt.matches(path.parent)
        self.assertEqual(len(filt.stats()['error_examples']),20)

    def test_invalid_config_fails_early(self):
        cases = [False, {}, {'metadata_file':'zarr.json'}, {'metadata_file':'/tmp/zarr.json','conditions':{'x':1}}, {'metadata_file':'../zarr.json','conditions':{'x':1}}, {'metadata_file':'zarr.json','conditions':{}}, {'metadata_file':'zarr.json','conditions':{'x':[]}}, {'metadata_file':'zarr.json','conditions':{'x':{'eq':1}}}, {'metadata_file':'zarr.json','conditions':{'a..b':1}}, {'metadata_file':'zarr.json','any_of':[]}, {'metadata_file':'zarr.json','any_of':[{}]}, {'metadata_file':'zarr.json','any_of':{'x':1}}, {'metadata_file':'zarr.json','conditions':{'x':1},'typo':True}]
        for config in cases:
            with self.subTest(config=config), self.assertRaises(ValueError):
                EgoEgoverseReader(filter=config)

    def test_discovery_builds_only_matching_tasks_and_resets_stats(self):
        right=self.episode('right',{'embodiment':'scale','hand_used':'Right'})
        self.episode('left',{'embodiment':'scale','hand_used':'Left'})
        self.episode('missing',{'embodiment':'scale'})
        broken=self.episode('broken',{})
        broken.write_text('{broken')
        array=self.root/'array/zarr.json'
        array.parent.mkdir()
        array.write_text('{"node_type":"array"}')
        config=PipelineConfig.load(CONFIGS.parent/'ego_egoverse.yaml')
        config=replace(config,reader=EgoEgoverseReader(filter={'metadata_file':'zarr.json','conditions':{'attributes.embodiment':'scale','attributes.hand_used':'Right'}}))
        for limit in (None, 1):
            plan=plan_conversion(config,[self.root],max_depth=1,max_files=limit)
            self.assertEqual([t.input_path for t in plan.tasks],[right])
            stats=plan.summary()['reader_filter']
            self.assertEqual((stats['checked'],stats['matched'],stats['not_matched'],stats['errors']),(4,1,2,1))
            self.assertEqual(stats['missing_fields'],1)
        with patch('ego2lerobot.readers.ego_egoverse._open_group') as open_group:
            with self.assertRaisesRegex(ValueError,'does not match reader.filter'):
                config.reader.validate(self.root/'left')
            open_group.assert_not_called()
        old = PipelineConfig.load(CONFIGS.parent/'ego_egoverse.yaml')
        plan = plan_conversion(old,[self.root],max_depth=1)
        self.assertEqual(len(plan.tasks),3)
        self.assertNotIn('reader_filter',plan.summary())



if __name__ == '__main__':
    unittest.main()
