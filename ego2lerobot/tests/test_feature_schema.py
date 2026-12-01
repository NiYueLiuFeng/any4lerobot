"""Declared feature schemas reject drift before reading array streams."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ego2lerobot.readers.ego_egoverse import EgoEgoverseReader
from ego2lerobot.readers.feature_schema import FeatureSchemas


class FeatureSchemaTest(unittest.TestCase):
    def test_declared_schema_is_accepted_and_unknown_fields_fail_before_streams(self):
        features={'pose':{'dtype':'float64','shape':[7]},
                  'annotations':{'dtype':'json','shape':['A']}}
        reader=EgoEgoverseReader(
            filter={'metadata_file':'zarr.json','conditions':{'attributes.embodiment':'test_arm'}},
            feature_schemas=[features])
        reader.feature_schemas.validate(features)
        self.assertEqual(reader.from_config(reader.describe()).describe(),reader.describe())
        changed=deepcopy(features)
        changed['unmapped.new_sensor']={'dtype':'float32','shape':[3]}
        payload={'attributes':{'embodiment':'test_arm','features':changed}}
        self.assertTrue(reader.metadata_filter.matches(Path('.'),payload=payload,track=False))
        with patch.object(reader.metadata_filter,'matches',return_value=True), \
             patch('ego2lerobot.readers.ego_egoverse._open_group',return_value=SimpleNamespace(attrs={'features':changed})), \
             patch.object(reader,'_resolve') as resolve:
            with self.assertRaisesRegex(ValueError,'added=.*unmapped.new_sensor'):
                reader.validate('unused')
            resolve.assert_not_called()

    def test_missing_shape_dtype_and_annotations_length(self):
        raw={'pose':{'dtype':'float64','shape':[7]},'annotations':{'dtype':'json','shape':['A']}}
        guard=FeatureSchemas([raw])
        for length in (0,19):
            changed=deepcopy(raw);changed['annotations']['shape']=[length]
            guard.validate(changed)
        for change in ('missing','shape','dtype'):
            changed=deepcopy(raw)
            if change=='missing':del changed['pose']
            elif change=='shape':changed['pose']['shape']=[8]
            else:changed['pose']['dtype']='int64'
            with self.assertRaisesRegex(ValueError,'do not match'):guard.validate(changed)
        for invalid in ([],[{}],[{'pose':{'dtype':'float32','shape':[-1]}}]):
            with self.assertRaises(ValueError):FeatureSchemas(invalid)


if __name__=='__main__':unittest.main()
