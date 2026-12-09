import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import protocol_2cm as protocol

class ProtocolTest(unittest.TestCase):
    def test_map_preserves_order_and_relative_poses(self):
        start = [0.10, 0.15, 0.55, 0, 0, 0, 1]
        poses = [[0.10, 0.25, 0.75, 0, 0, 0, 1],
                 [0.30, 0.15, 0.85, 0, 0, 1, 0]]
        begin, goals = protocol.map_trajectory(start, poses, [0, 0], [.5, .4], -np.pi/2, .24)
        relative = Rotation.from_quat(begin[3:]).inv().apply(goals[:,:3]-begin[:3])
        np.testing.assert_allclose(relative,np.asarray(poses)[:,:3]-start[:3],atol=1e-10)
        relative_rot = Rotation.from_quat(begin[3:]).inv()*Rotation.from_quat(goals[:,3:])
        np.testing.assert_allclose(relative_rot.as_matrix(), Rotation.from_quat(np.asarray(poses)[:,3:]).as_matrix(),atol=1e-10)
        np.testing.assert_allclose(begin[:3],[.65,.30,.79])

    def test_each_event_has_the_current_goal_and_is_strictly_below_2_cm(self):
        self.assertEqual(protocol.task_progress(3, 12), 25)
        self.assertEqual(protocol.task_progress(0, 12), 0)
        with self.assertRaises(ValueError):
            protocol.task_progress(13, 12)
        self.assertEqual(protocol.score_events([0,1,1], [.01,.021,.03], 2), 50)
        with self.assertRaises(ValueError):
            protocol.score_events([0,1], [.0201,.01], 2)
        with self.assertRaises(ValueError):
            protocol.score_events([0,2], [.01,.01], 2)

if __name__ == '__main__':
    unittest.main()
