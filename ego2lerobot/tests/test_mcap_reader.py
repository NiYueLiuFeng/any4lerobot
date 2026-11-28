"""Optional MCAP decoder must preserve nanosecond timestamps exactly."""
from pathlib import Path
import tempfile
import unittest

from ego2lerobot.readers.mcap import _iter_mcap_ros2, McapReader


class McapReaderTest(unittest.TestCase):
    def test_real_ros2_message_preserves_timestamp_and_values(self):
        try:
            from mcap_ros2.writer import Writer
        except ImportError:
            self.skipTest('optional mcap-ros2-support is not installed')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'episode.mcap'
            times=[1_700_000_000_123_456_789,1_700_000_000_223_456_789]
            with path.open('wb') as handle:
                writer=Writer(handle)
                schema=writer.register_msgdef('test_msgs/msg/State','float64[2] values')
                for i,timestamp in enumerate(times):
                    writer.write_message('/state',schema,{'values':[float(i),float(i+1)]},log_time=timestamp)
                writer.finish()
            rows=list(_iter_mcap_ros2(path,['/state']))
            self.assertEqual([r[1] for r in rows],times)
            self.assertEqual(list(rows[1][2].values),[1.,2.])
            reader=McapReader({'state':'/state'},fields={'state':'values'})
            frames=list(reader.iter_frames(path))
            self.assertEqual(len(frames),2)
            self.assertEqual(list(frames[0]['state']),[0.,1.])


if __name__=='__main__':unittest.main()
