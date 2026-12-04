"""Calibration persistence, resume and aggregation protocol."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from ego2lerobot.calibration import (write_calibration_records, iter_episode_calibrations,
    has_episode_calibration, validate_aggregation_calibration)
from ego2lerobot.config import PipelineConfig


def pipeline():
    return PipelineConfig.from_dict({'repo_id':'test/storage','fps':10,
        'reader':{'type':'h5','arrays':{'state':'/state','camera':'/image'}},
        'features':{'action':{'dtype':'float32','shape':[1],'source':'state'},
                    'image':{'dtype':'image','shape':[4,4,3],'source':'camera'}},
        'calibration':{'type':'mapped','cameras':{'image':{'intrinsics':{'source':'K','representation':'k33'}}}}})


def standard_record(number):
    return {'camera':{'camera_intrinsics':[number,100,2,2],
                      'camera_intrinsics_name':['fx','fy','cx','cy'],
                      'camera_distortion':[0,0,0,0,0],
                      'camera_distortion_name':['k1','k2','p1','p2','k3'],
                      'camera_distortion_type':'brown_conrady',
                      'image_width':4,'image_height':4}}


class CalibrationStorageTest(unittest.TestCase):

    def test_completed_old_dataset_is_not_silently_reused_without_calibration(self):
        from ego2lerobot.common.types import ConversionTask
        from ego2lerobot.convert.worker import process_task
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);(output/'_SUCCESS').touch()
            task=ConversionTask('old',output/'zarr.json',output)
            result=process_task(task,pipeline())
            self.assertEqual(result.status,'failed')
            self.assertIn('lacks calibration',result.error)
            self.assertTrue((output/'_SUCCESS').exists())
            from ego2lerobot.convert.run import run_conversion
            from types import SimpleNamespace
            with self.assertRaisesRegex(ValueError,'lacks calibration'):
                run_conversion(pipeline(),output / "unused.yaml",SimpleNamespace(tasks=[task]))

    def test_parquet_columns_preserve_values_metadata_row_groups_and_empty_objects(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'meta/episodes/chunk-000/file-000.parquet';path.parent.mkdir(parents=True)
            table=pa.table({'episode_index':[0,1],'length':[8,9],'tasks':[['first'],['second']],
                            'stats/position/mean':[[1.,2.],[3.,4.]]}).replace_schema_metadata({b'custom':b'preserve'})
            pq.write_table(table,path,row_group_size=1)
            (root/'meta/info.json').write_text(json.dumps({'total_episodes':2}))
            self.assertFalse(has_episode_calibration(root))
            write_calibration_records(root,{0:standard_record(1.23456789012345),1:{}})
            after=pq.read_table(path)
            self.assertEqual(after.select(table.column_names).to_pydict(),table.to_pydict())
            self.assertEqual(after.schema.metadata[b'custom'],b'preserve')
            self.assertEqual(pq.ParquetFile(path).metadata.num_row_groups,2)
            self.assertEqual(after['calibration'].to_pylist()[1],'{}')
            self.assertTrue(pa.types.is_string(after.schema.field('calibration').type))
            self.assertEqual(after.schema.field('calibration_version').type,pa.int32())
            self.assertEqual([r['calibration'] for r in iter_episode_calibrations(root)],[standard_record(1.23456789012345),{}])
            self.assertFalse((root/'meta/calibration.json').exists())
            with self.assertRaisesRegex(ValueError,'cover each episode'):
                write_calibration_records(root,{0:{}})

    def test_aggregation_validation_detects_mismatched_rows_and_missing_columns(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def dataset(name,values):
                target=root/name;path=target/'meta/episodes/chunk-000/file-000.parquet';path.parent.mkdir(parents=True)
                pq.write_table(pa.table({'episode_index':list(range(len(values))),'length':[1]*len(values)}),path)
                (target/'meta/info.json').write_text(json.dumps({'total_episodes':len(values)}))
                write_calibration_records(target,{i:standard_record(v) for i,v in enumerate(values)})
                return target
            first=dataset('b',[21,22]);second=dataset('a',[11]);merged=dataset('merged',[21,22,11])
            validate_aggregation_calibration([first,second],merged,required=True)
            write_calibration_records(merged,{0:standard_record(21),1:standard_record(11),2:standard_record(22)})
            with self.assertRaisesRegex(ValueError,'differs from source'):
                validate_aggregation_calibration([first,second],merged,required=True)
            path=second/'meta/episodes/chunk-000/file-000.parquet'
            table=pq.read_table(path).drop(['calibration','calibration_version']);pq.write_table(table,path)
            with self.assertRaisesRegex(ValueError,'lacks calibration columns'):
                list(iter_episode_calibrations(second))
