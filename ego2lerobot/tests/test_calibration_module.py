"""Generic calibration across metadata layouts, sidecars, readers and storage."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ego2lerobot.calibration import (CameraBinding, EpisodeContext, EpisodeCalibration,
    CalibrationAdapter, make_calibration, register_calibration, resolve_episode_calibration,
    has_episode_calibration, iter_episode_calibrations)
from ego2lerobot.calibration import validate_aggregation_calibration
from ego2lerobot.config import PipelineConfig, PipelineConfigError

CAMERA='observation.images.front'
K=[[100.,0,2],[0,100.,2],[0,0,1]]
T=np.eye(4);T[:3,3]=[.1,.2,.3]


def intrinsic(source='K', representation='k33', **kwargs):
    return {'source':source,'representation':representation,**kwargs}


def extrinsic(source='T', **kwargs):
    return {'source':source,'representation':'matrix44','reference_frame':'robot_base',
            'direction':'camera_to_reference','translation_unit':'m',**kwargs}


def config(**kwargs):
    return {'type':'mapped','source':{'type':'reader_metadata'},'cameras':{
        CAMERA:{'physical_camera':'front_sensor','intrinsics':intrinsic(),
                'extrinsics':[extrinsic()]}},**kwargs}


def context(metadata, path=Path('.'), names=(CAMERA,)):
    return EpisodeContext(path,metadata,{n:CameraBinding('front_sensor',(4,4,3)) for n in names})


def payload(calibration):
    return {'repo_id':'test/generic_calibration','output_root':'unused','fps':10,
            'reader':{'type':'h5','arrays':{'state':'/state','camera':'/images'},'attrs':False},
            'features':{'observation.state':{'dtype':'float32','shape':[2],'source':'state'},
                        'action':{'dtype':'float32','shape':[2],'source':'state','transforms':[{'op':'zeros_like'}]},
                        CAMERA:{'dtype':'image','shape':[4,4,3],'source':'camera'}},
            'writer':{'use_videos':False,'image_writer_threads':2},'calibration':calibration}


class CalibrationModuleTest(unittest.TestCase):
    def test_reader_metadata_and_json_yaml_sidecars_normalize_equally(self):
        pose=T.copy();pose[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
        expected=make_calibration(config()).resolve(context({'K':K,'T':pose.tolist()})).to_dict()
        inverse=np.linalg.inv(pose);inverse[:3,3]*=1000
        data={'lens':{'fx':100,'fy':100,'cx':2,'cy':2,'height':4,'width':4},
              'pose':{'R':inverse[:3,:3].tolist(),'t':inverse[:3,3].tolist()}}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for kind in ('json','yaml'):
                path=root/('camera.'+kind)
                if kind=='json':path.write_text(json.dumps(data))
                else:
                    import yaml
                    path.write_text(yaml.safe_dump(data))
                raw=config(source={'type':kind,'path':path.name})
                raw['cameras'][CAMERA]['intrinsics']=intrinsic('lens','parameters')
                raw['cameras'][CAMERA]['extrinsics']=[extrinsic('pose',representation='rotation_translation',
                    rotation_field='R',translation_field='t',translation_unit='mm',direction='reference_to_camera')]
                actual=make_calibration(raw).resolve(context({},root/'episode.h5')).to_dict()
                self.assertEqual(actual,expected)


    def test_pinhole_and_parameter_representations_agree(self):
        raw=config()
        raw['cameras'][CAMERA]['intrinsics']=[intrinsic('K34','k34_zero_column'),intrinsic('lens','parameters')]
        adapter=make_calibration(raw)
        data={'K34':np.c_[np.asarray(K),np.zeros(3)].tolist(),
              'lens':{'fx':100,'fy':100,'cx':2,'cy':2,'width':4,'height':4}}
        result=adapter.resolve(context(data)).to_dict()[CAMERA]
        self.assertEqual(result['camera_intrinsics'],[100,100,2,2])
        self.assertEqual(result['camera_intrinsics_name'],['fx','fy','cx','cy'])
        self.assertEqual(result['camera_distortion'],[0,0,0,0,0])
        self.assertEqual(result['camera_distortion_name'],['k1','k2','p1','p2','k3'])
        self.assertEqual(result['camera_distortion_type'],'brown_conrady')
        self.assertEqual((result['image_width'],result['image_height']),(4,4))
        self.assertNotIn('camera_extrinsics',result)
        for field, replacement, message in [('K34',[[100,0,2,1],[0,100,2,0],[0,0,1,0]],'fourth column'),
                ('lens',{**data['lens'],'fx':1},'disagree'),
                ('lens',{**data['lens'],'width':8},'dimensions')]:
            with self.subTest(field=field,message=message), self.assertRaisesRegex(ValueError,message):
                adapter.resolve(context({**data,field:replacement}))

    def test_quaternion_order_unit_and_inverse_are_explicit(self):
        raw=config();raw['cameras'][CAMERA]['extrinsics']=[extrinsic('pose',
            representation='quaternion_translation',quaternion_order='wxyz',translation_unit='cm')]
        data={'K':K,'pose':{'quaternion':[2**-.5,0,0,2**-.5],'translation_vector':[10,20,30]}}
        out=make_calibration(raw).resolve(context(data)).to_dict()[CAMERA]['camera_extrinsics'][0]
        np.testing.assert_allclose(out['rotation_matrix'],[[0,-1,0],[1,0,0],[0,0,1]],atol=1e-15)
        np.testing.assert_allclose(out['translation_vector'],[.1,.2,.3])
        del raw['cameras'][CAMERA]['extrinsics'][0]['quaternion_order']
        with self.assertRaisesRegex(ValueError,'quaternion_order'):make_calibration(raw)
        for key in ('direction','translation_unit','reference_frame'):
            raw=config();del raw['cameras'][CAMERA]['extrinsics'][0][key]
            with self.subTest(key=key),self.assertRaises(ValueError):make_calibration(raw)

    def test_distortion_model_required_fields_and_bad_geometry(self):
        raw=config();raw['cameras'][CAMERA]['distortion']={'source':'D','model':'opencv_brown_conrady','required':True}
        adapter=make_calibration(raw)
        data={'K':K,'D':[.1,.2,.3,.4,.5]}
        result=adapter.resolve(context(data)).to_dict()[CAMERA]
        self.assertEqual(result['camera_intrinsics'],[100,100,2,2])
        self.assertEqual(result['camera_distortion'],[.1,.2,.3,.4,.5])
        self.assertEqual(result['camera_distortion_name'],['k1','k2','p1','p2','k3'])
        self.assertEqual(result['camera_distortion_type'],'brown_conrady')
        for value in ([1,2], [0,0,0,0,float('nan')]):
            with self.assertRaises(ValueError):adapter.resolve(context({**data,'D':value}))
        with self.assertRaisesRegex(ValueError,'missing required'):adapter.resolve(context({'K':K}))
        raw=config();raw['cameras'][CAMERA]['distortion']={'source':'D','model':'brown_corady'}
        out=make_calibration(raw).resolve(context({'K':K,'D':[.1,.2,.3,.4,.5]})).to_dict()[CAMERA]
        self.assertEqual(out['camera_distortion_type'],'brown_conrady')
        raw=config();raw['cameras'][CAMERA]['distortion']={'source':'D','model':'double_sphere'}
        adapter=make_calibration(raw)
        out=adapter.resolve(context({'K':K,'D':[-.2,.7]})).to_dict()[CAMERA]
        self.assertEqual(out['camera_distortion'],[-.2,.7])
        self.assertEqual(out['camera_distortion_name'],['xi','alpha'])
        self.assertEqual(out['camera_distortion_type'],'double_sphere')
        with self.assertRaisesRegex(ValueError,'coefficient count'):
            adapter.resolve(context({'K':K,'D':[.1,.2,.3,.4,.5]}))
        raw=config();raw['cameras'][CAMERA]['distortion']={'source':'D','model':'fisheye_equidistant'}
        with self.assertRaisesRegex(ValueError,'unsupported distortion model'):
            make_calibration(raw)
        raw=config();raw['cameras'][CAMERA]['intrinsics']['required']=True
        with self.assertRaisesRegex(ValueError,'missing required'):make_calibration(raw).resolve(context({}))
        with self.assertRaises(ValueError):make_calibration(config()).resolve(context({'K':K,'T':np.zeros((4,4)).tolist()}))
        with self.assertRaises(ValueError):make_calibration(config()).resolve(context({'K':[K,K]}))

    def test_optional_missing_is_empty_but_invalid_present_is_not_suppressed(self):
        self.assertEqual(make_calibration(config()).resolve(context({})).to_dict(),{})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw=config(source={'type':'json','path':'absent.json','required':False})
            self.assertEqual(make_calibration(raw).resolve(context({},root/'input.h5')).to_dict(),{})
            (root/'absent.json').write_text('[]')
            with self.assertRaisesRegex(ValueError,'metadata object'):make_calibration(raw).resolve(context({},root/'input.h5'))
        raw=config();raw['cameras'][CAMERA]['intrinsics']['source']='camera.K'
        result=make_calibration(raw).resolve(context({'camera.K':K})).to_dict()
        self.assertEqual(result[CAMERA]['camera_intrinsics'],[100,100,2,2])
        self.assertEqual(result[CAMERA]['camera_distortion'],[0,0,0,0,0])
        self.assertEqual(result[CAMERA]['camera_distortion_type'],'brown_conrady')

    def test_geometry_and_unexported_camera_rejected_at_config_load(self):
        raw=payload(config());raw['features'][CAMERA]['transforms']=[{'op':'slice','start':1}]
        with self.assertRaisesRegex(PipelineConfigError,'geometry'):PipelineConfig.from_dict(raw)
        raw=payload(config());raw['calibration']['cameras']['unknown']=raw['calibration']['cameras'].pop(CAMERA)
        with self.assertRaisesRegex(PipelineConfigError,'unexported'):PipelineConfig.from_dict(raw)
        for invalid in (False, {'type':'guess'}, {'type':'mapped'}):
            raw=payload(config());raw['calibration']=invalid
            with self.subTest(calibration=invalid), self.assertRaises(PipelineConfigError):PipelineConfig.from_dict(raw)

    def test_duplicate_physical_camera_exports_keep_both_poses(self):
        other='observation.images.front_copy';raw=payload(config())
        raw['features'][other]=deepcopy(raw['features'][CAMERA])
        raw['calibration']['cameras'][other]=deepcopy(raw['calibration']['cameras'][CAMERA])
        pipeline=PipelineConfig.from_dict(raw)
        result=resolve_episode_calibration(pipeline,Path('unused'),{'K':K,'T':T.tolist()})
        self.assertEqual(result[CAMERA],result[other])
        self.assertEqual(len(result[other]['camera_extrinsics']),1)

    def test_custom_adapter_registration_uses_the_same_contract(self):
        class Custom(CalibrationAdapter):
            @classmethod
            def from_config(cls, config):return cls()
            def resolve(self, context):return EpisodeCalibration({})
        from ego2lerobot.calibration import _ADAPTERS
        from unittest.mock import patch
        registry = patch.dict(_ADAPTERS)
        registry.start()
        self.addCleanup(registry.stop)
        register_calibration('test_custom_calibration',Custom)
        self.assertEqual(make_calibration({'type':'test_custom_calibration'}).resolve(context({})).to_dict(),{})
        with self.assertRaises(ValueError):register_calibration('test_custom_calibration',Custom)
        with self.assertRaises(TypeError):register_calibration('not_an_adapter',dict)
        raw=config(type='ego2lerobot.calibration.adapters.mapped:MappedCalibration')
        self.assertEqual(make_calibration(raw).resolve(context({})).to_dict(),{})
        for kind in ('collections:Counter','not_a_real_module:Adapter','missing','mapped:'):
            with self.assertRaises(ValueError):make_calibration({'type':kind})

    def test_restore_rejects_invalid_json_version_geometry_count_and_camera(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        valid=make_calibration(config()).resolve(context({'K':K,'T':T.tolist()})).to_dict()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'meta/episodes/chunk-000/file-000.parquet';path.parent.mkdir(parents=True)
            (root/'meta/info.json').write_text(json.dumps({'total_episodes':1,'features':{CAMERA:{'dtype':'image','shape':[4,4,3]}}}))
            def write(value,version=2,index=0):
                pq.write_table(pa.table({'episode_index':[index],'calibration':pa.array([value],type=pa.string()),
                                        'calibration_version':pa.array([version],type=pa.int32())}),path)
            write(json.dumps(valid));self.assertTrue(has_episode_calibration(root))
            malformed=deepcopy(valid);malformed[CAMERA]['camera_extrinsics'][0]['translation_unit']='mm'
            for text,version,index in [(None,2,0),('bad json',2,0),(json.dumps(valid),99,0),
                                       (json.dumps(valid),1,0),(json.dumps(valid),2,1),
                                       (json.dumps(malformed),2,0),
                                       (json.dumps({'wrong_camera':valid[CAMERA]}),2,0)]:
                write(text,version,index)
                self.assertFalse(has_episode_calibration(root))
                with self.assertRaises((ValueError, TypeError)):
                    validate_aggregation_calibration([root],root,required=False)
            write(json.dumps(valid));(root/'meta/info.json').write_text(json.dumps({'total_episodes':2}))
            self.assertFalse(has_episode_calibration(root))

    def test_h5_attrs_and_json_sources_convert_and_aggregate_with_typed_columns(self):
        try:
            import h5py
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            self.skipTest(str(exc))
        from ego2lerobot.common.types import ConversionTask
        from ego2lerobot.convert.worker import process_task
        from ego2lerobot.convert.run import aggregate
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);results=[];expected=[]
            for episode,length in enumerate((2,3)):
                source=root/f'episode-{episode}.h5'
                matrix=deepcopy(K);matrix[0][0]+=episode*10
                pose=T.copy();pose[0,3]+=episode*.1
                with h5py.File(source,'w') as handle:
                    handle.create_dataset('state',data=np.arange(length*2,dtype=np.float32).reshape(length,2))
                    handle.create_dataset('images',data=np.full((length,4,4,3),episode*40,dtype=np.uint8))
                    handle.attrs['features']=7  # unrelated source attributes must not break provenance
                    if not episode:
                        handle.attrs['K']=np.asarray(matrix);handle.attrs['T']=pose
                raw=config()
                if episode:
                    sidecar={'lens':{'fx':matrix[0][0],'fy':100,'cx':2,'cy':2},
                             'pose':{'rotation_matrix':pose[:3,:3].tolist(),'translation_vector':(pose[:3,3]*1000).tolist()}}
                    (root/'camera.json').write_text(json.dumps(sidecar))
                    raw['source']={'type':'json','path':'camera.json'}
                    raw['cameras'][CAMERA]['intrinsics']=intrinsic('lens','parameters')
                    raw['cameras'][CAMERA]['extrinsics']=[extrinsic('pose',representation='rotation_translation',translation_unit='mm')]
                pipeline=PipelineConfig.from_dict(payload(raw))
                result=process_task(ConversionTask(str(episode),source,root/f'output-{episode}'),pipeline)
                self.assertEqual(result.status,'ok',result.error)
                self.assertTrue(has_episode_calibration(Path(result.output_path)))
                record=list(iter_episode_calibrations(Path(result.output_path)))[0]['calibration']
                self.assertEqual(record[CAMERA]['camera_intrinsics'],
                                 [matrix[0][0],matrix[1][1],matrix[0][2],matrix[1][2]])
                self.assertEqual(record[CAMERA]['camera_distortion'],[0,0,0,0,0])
                self.assertEqual(record[CAMERA]['camera_distortion_type'],'brown_conrady')
                np.testing.assert_allclose(record[CAMERA]['camera_extrinsics'][0]['translation_vector'],pose[:3,3])
                results.append(result);expected.append(record)
            target=aggregate(pipeline,results,output_root=root/'merged')
            merged=LeRobotDataset(pipeline.aggregate_repo_id,root=target)
            self.assertEqual((merged.num_episodes,merged.num_frames),(2,5))
            records=list(iter_episode_calibrations(target))
            self.assertEqual([r['episode_index'] for r in records],[0,1])
            self.assertEqual([r['calibration'] for r in records],expected)


if __name__=='__main__':unittest.main()
