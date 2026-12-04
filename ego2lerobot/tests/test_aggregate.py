"""Regression coverage for image datasets with multidimensional keypoints."""

import tempfile
import json
import unittest
from pathlib import Path

import numpy as np

from ego2lerobot.common.types import TaskResult
from ego2lerobot.config import PipelineConfig
from ego2lerobot.convert.run import aggregate
from ego2lerobot.calibration import write_calibration_records, iter_episode_calibrations


class AggregateTest(unittest.TestCase):
    def test_non_image_array2d_parquet_preserves_shape_and_episode_groups(self):
        try:
            import datasets
            import pyarrow.parquet as pq
            from lerobot.datasets import aggregate as module
            from ego2lerobot.convert.aggregate_compat import typed_array_parquet_writer
        except ImportError as exc:
            self.skipTest(f'optional conversion dependency missing: {exc}')
        values=np.arange(5*21*3,dtype=np.float32).reshape(5,21,3)
        schema=datasets.Features({'keypoints':datasets.Array2D(shape=(21,3),dtype='float32'),
                                  'episode_index':datasets.Value('int64')})
        frame=datasets.Dataset.from_dict({'keypoints':values,'episode_index':[0,0,1,1,1]},features=schema).to_pandas()
        original=module.to_parquet_one_row_group_per_episode
        original_pandas=module.pd
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'data.parquet'
            with typed_array_parquet_writer(schema.arrow_schema):
                combined=module.pd.concat([frame.iloc[:2],frame.iloc[2:]],ignore_index=True)
                self.assertEqual(len(combined),5)
                module.to_parquet_one_row_group_per_episode(combined,path)
            self.assertIs(module.to_parquet_one_row_group_per_episode,original)
            self.assertIs(module.pd,original_pandas)
            self.assertEqual(pq.ParquetFile(path).metadata.num_row_groups,2)
            restored=datasets.Dataset.from_parquet(str(path)).with_format('numpy')
            self.assertEqual(restored.features['keypoints'],schema['keypoints'])
            np.testing.assert_array_equal(np.asarray(restored['keypoints'][:]),values)
        with self.assertRaisesRegex(RuntimeError,'restore hook'):
            with typed_array_parquet_writer(schema.arrow_schema):raise RuntimeError('restore hook')
        self.assertIs(module.to_parquet_one_row_group_per_episode,original)
        self.assertIs(module.pd,original_pandas)

    def test_two_image_episodes_with_array2d_keypoints(self):
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            self.skipTest(f"optional conversion dependency missing: {exc}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = PipelineConfig.load(
                Path(__file__).resolve().parents[1] / "configs/ego_egoverse.yaml"
            )
            features = {
                "observation.state": {"dtype": "float32", "shape": (1,), "names": None},
                "action": {"dtype": "float32", "shape": (1,), "names": None},
                "observation.keypoints": {"dtype": "float32", "shape": (21, 3), "names": None},
                "observation.images.front": {"dtype": "image", "shape": (4, 4, 3), "names": ["height", "width", "channel"]},
            }
            results = []
            for episode in range(2):
                source = root / f"source_{episode}"
                dataset = LeRobotDataset.create(
                    repo_id=pipeline.repo_id, root=source, fps=30,
                    features=features, use_videos=False,
                )
                for frame in range(2):
                    value = episode * 2 + frame
                    dataset.add_frame({
                        "observation.state": np.array([value], dtype=np.float32),
                        "action": np.array([value + 1], dtype=np.float32),
                        "observation.keypoints": np.full((21, 3), value, dtype=np.float32),
                        "observation.images.front": np.full((4, 4, 3), value * 10, dtype=np.uint8),
                        "task": f"task {episode}",
                    })
                dataset.save_episode()
                dataset.finalize()
                write_calibration_records(source, {0: {
                    "observation.images.front": {
                        "camera_intrinsics": [100 + episode, 100 + episode, 2, 2],
                        "camera_intrinsics_name": ["fx", "fy", "cx", "cy"],
                        "camera_distortion": [0, 0, 0, 0, 0],
                        "camera_distortion_name": ["k1", "k2", "p1", "p2", "k3"],
                        "camera_distortion_type": "brown_conrady",
                        "image_width": 4, "image_height": 4,
                    }
                }})
                (source / "_SUCCESS").touch()
                results.append(TaskResult(
                    task_id=str(episode), status="ok", episodes=1, frames=2,
                    output_path=str(source),
                ))

            target = aggregate(pipeline, results, output_root=root / "merged")
            merged = LeRobotDataset(repo_id=pipeline.aggregate_repo_id, root=target)
            self.assertEqual((merged.num_episodes, merged.num_frames), (2, 4))
            self.assertTrue((target / "_SUCCESS").is_file())
            calibration = list(iter_episode_calibrations(target))
            self.assertFalse((target / 'meta/calibration.json').exists())
            self.assertEqual([r['episode_index'] for r in calibration], [0, 1])
            self.assertEqual([r['calibration']['observation.images.front']['camera_intrinsics'][0]
                              for r in calibration], [100, 101])
            self.assertNotIn('calibration', json.loads((target / "meta/info.json").read_text()))
            repeated=aggregate(pipeline,[TaskResult(task_id='merged',status='ok',output_path=str(target),episodes=2,frames=4)],output_root=root/'merged_again')
            self.assertEqual(list(iter_episode_calibrations(repeated)),calibration)
            self.assertEqual(LeRobotDataset(pipeline.aggregate_repo_id,root=repeated).num_episodes,2)
            for index in range(4):
                frame = merged[index]
                self.assertEqual(frame["episode_index"].item(), index // 2)
                self.assertEqual(frame["frame_index"].item(), index % 2)
                self.assertEqual(frame["index"].item(), index)
                self.assertEqual(frame["task"], f"task {index // 2}")
                np.testing.assert_array_equal(frame["observation.keypoints"], np.full((21, 3), index))
                np.testing.assert_allclose(frame["observation.images.front"], index * 10 / 255)


if __name__ == "__main__":
    unittest.main()
