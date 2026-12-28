import unittest
import numpy as np
from transforms3d.quaternions import axangle2quat
from pose_stability import relative_pose, pose_change


class PoseStabilityTest(unittest.TestCase):
    def test_joint_world_motion_preserves_relative_grasp(self):
        initial = relative_pose([1, 0, 0], [1, 0, 0, 0], [0, 0, 0], [1, 0, 0, 0])
        q = axangle2quat([0, 0, 1], np.pi / 2)
        moved = relative_pose([0, 1, 0], q, [0, 0, 0], q)
        translation, angle = pose_change(initial, moved)
        self.assertLess(translation, 1e-10)
        self.assertLess(angle, 1e-7)

    def test_detects_relative_translation_and_rotation(self):
        identity = np.eye(4)
        shifted = relative_pose([0.03, 0, 0], axangle2quat([0, 0, 1], 0.2),
                                [0, 0, 0], [1, 0, 0, 0])
        translation, angle = pose_change(identity, shifted)
        self.assertAlmostEqual(translation, 0.03)
        self.assertAlmostEqual(angle, 0.2)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            relative_pose([0, 0, 0], [0, 0, 0, 0], [0, 0, 0], [1, 0, 0, 0])
        with self.assertRaises(ValueError):
            pose_change(np.eye(3), np.eye(4))


if __name__ == "__main__":
    unittest.main()
