"""Read-ahead must retain selected frames and bound each retained window."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from ego2lerobot.readers.ego_egoverse import EgoEgoverseReader, _IMAGE, _NUMERIC


class Node:
    def __init__(self, data):
        self.data = data
        self.shape = data.shape
        self.ndim = data.ndim
        self.calls = []

    def __getitem__(self, index):
        self.calls.append(index)
        return self.data[index]


class EgoverseCacheTest(unittest.TestCase):
    def test_cached_and_uncached_frames_are_equal_with_stride_and_scalar(self):
        def read(cache_rows):
            array = Node(np.arange(18, dtype=np.float32).reshape(9, 2))
            image = Node(np.arange(9*2*2*3, dtype=np.uint8).reshape(9, 2, 2, 3))
            scalar = Node(np.array(42, dtype=np.int64))
            reader = EgoEgoverseReader(start=1, stop=8, stride=2, cache_rows=cache_rows)
            streams = {'pose':(array, _NUMERIC), 'image':(image, _IMAGE), 'scalar':(scalar, _NUMERIC)}
            with patch.object(reader, '_prepare', return_value=(SimpleNamespace(attrs={}), streams, 9)):
                records = list(reader.iter_frames('unused'))
            return records, array, image
        uncached, _, _ = read(0)
        cached, array, image = read(3)
        self.assertEqual([r['frame_index'] for r in cached], [1,3,5,7])
        for expected, actual in zip(uncached, cached):
            for key in ('pose','image','scalar'):
                np.testing.assert_array_equal(actual[key],expected[key])
        self.assertEqual(array.calls,[slice(1,4),slice(5,8)])
        self.assertEqual(image.calls,array.calls)
        cached[0]['pose'][0] = -999
        self.assertEqual(array.data[1,0],2)

    def test_cache_config_validation_and_roundtrip(self):
        with self.assertRaises(ValueError):
            EgoEgoverseReader(cache_rows=-1)
        reader=EgoEgoverseReader(cache_rows=256)
        self.assertEqual(EgoEgoverseReader.from_config(reader.describe()).describe(),reader.describe())


if __name__=='__main__':
    unittest.main()
