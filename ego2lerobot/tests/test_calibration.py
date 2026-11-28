"""EgoVerse camera ownership and configured reference frames."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
import yaml

from ego2lerobot.calibration import (make_calibration, EpisodeContext, CameraBinding, camera_bindings)
from ego2lerobot.config import PipelineConfig

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/egoverse_20261009_30fps/eva_bimanual_480x640_30fps.yaml'


def source_attrs(kind):
    # Synthetic calibration values: test configured semantics, not a release
    # inventory or a whitelist of particular station matrices.
    pose=np.eye(4);pose[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];pose[:3,3]=[.1,.2,.3]
    other=np.eye(4);other[:3,3]=[-.2,.4,.6]
    extrinsics={'left':pose.tolist(),'right':other.tolist()} if kind.startswith('eva_') else {'front_1':pose.tolist()}
    return {'embodiment':kind,'extrinsics':extrinsics,
            'intrinsics':{'front_1':[[450,0,320,0],[0,455,240,0],[0,0,1,0]]}}


def build_egoverse_calibration(attrs, cameras):
    filenames={'human_bimanual':'human_bimanual_480x640_30fps_without_rgb_timestamp.yaml',
               'eva_bimanual':CONFIG.name,'yam_bimanual':'yam_bimanual_480x640_30fps_without_rgb_timestamp.yaml'}
    path=CONFIG.parent/filenames[attrs.get('embodiment','human_bimanual')]
    config=deepcopy(yaml.safe_load(path.read_text())['calibration'])
    config['cameras']={name:spec for name,spec in config['cameras'].items() if name in cameras}
    adapter=make_calibration(config)
    bindings={name:(binding if isinstance(binding, CameraBinding) else CameraBinding(binding[0],tuple(binding[1]))) for name,binding in cameras.items()}
    return adapter.resolve(EpisodeContext(Path('.'),attrs,bindings)).to_dict()


class CalibrationTest(unittest.TestCase):


    def test_eva_bases_belong_to_front_camera_not_wrists(self):
        attrs=source_attrs('eva_bimanual');pipeline=PipelineConfig.load(CONFIG)
        out=build_egoverse_calibration(attrs,camera_bindings(pipeline.mapping, pipeline.reader, make_calibration(pipeline.calibration)))
        self.assertEqual(set(out),{'observation.images.front'})
        transforms=out['observation.images.front']['camera_extrinsics']
        self.assertEqual([x['reference_frame'] for x in transforms],['left_base','right_base'])
        for key,item in zip(('left','right'),transforms):
            reconstructed=np.eye(4);reconstructed[:3,:3]=item['rotation_matrix'];reconstructed[:3,3]=item['translation_vector']
            np.testing.assert_array_equal(reconstructed,attrs['extrinsics'][key])
            self.assertEqual(item['transform_direction'],'camera_to_reference')
        # The convention is configured; recalibration must not need a code whitelist.
        attrs['extrinsics']['left'][0][3]+=0.1
        updated=build_egoverse_calibration(attrs,camera_bindings(pipeline.mapping, pipeline.reader, make_calibration(pipeline.calibration)))
        self.assertEqual(updated['observation.images.front']['camera_extrinsics'][0]['translation_vector'][0],attrs['extrinsics']['left'][0][3])

    def test_yam_configured_base_reference_accepts_recalibration(self):
        rl2=np.eye(4);rl2[:3,:3]=[[0,1,0],[-1,0,0],[0,0,1]];rl2[:3,3]=[-.3,.2,.8]
        legacy=source_attrs('yam_bimanual')
        current={**legacy,'extrinsics':{'front_1':rl2.tolist()},'pose_world_frame':'left_base'}
        cameras={'observation.images.front':('images.front_1',[480,640,3])}
        for attrs in (legacy,current):
            out=build_egoverse_calibration(attrs,cameras)
            spec=out['observation.images.front']['camera_extrinsics'][0]
            self.assertEqual(spec['reference_frame'],'left_base')
            np.testing.assert_array_equal(spec['translation_vector'],np.array(attrs['extrinsics']['front_1'])[:3,3])

    def test_unknown_or_nonrigid_extrinsics_fail_without_raw_export(self):
        attrs={'embodiment':'human_bimanual','extrinsics':{'front_1':np.eye(4).tolist()}}
        cameras={'observation.images.front':('images.front_1',[480,640,3])}
        with self.assertRaisesRegex(ValueError,'unmapped extrinsics'):build_egoverse_calibration(attrs,cameras)
        attrs['embodiment']='yam_bimanual';attrs['extrinsics']['front_1'][0][0]=2
        with self.assertRaisesRegex(ValueError,'rotation'):build_egoverse_calibration(attrs,cameras)
        self.assertEqual(build_egoverse_calibration({'extrinsics':None},cameras),{})


if __name__=='__main__':unittest.main()
