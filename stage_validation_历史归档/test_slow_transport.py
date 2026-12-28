"""Check that the physical handover bridge preserves trajectory endpoints."""
import unittest
import numpy as np

from recovery_skills import _move_slowly


class SlowTransportTest(unittest.TestCase):
    def test_slows_gripper_commands_without_changing_endpoints(self):
        received = []

        class Task:
            plan_success = True
            def __init__(self):
                self.take_dense_action = lambda controls, save_freq=-1: received.append(controls)
            def move(self, action):
                self.take_dense_action(action)
                return True

        grip = {"result": np.array([1., .5, 0., 0.]), "per_step": -.25, "num_step": 4}
        controls = {"left_arm": None, "right_arm": None, "left_gripper": grip, "right_gripper": None}
        _move_slowly(Task(), controls, 3, slow_gripper=True)
        stretched = received[0]["left_gripper"]
        self.assertEqual(stretched["num_step"], 12)
        np.testing.assert_allclose(stretched["result"][[0, -1]], [1., 0.])
        self.assertAlmostEqual(stretched["per_step"], -.25 / 3)

    def test_interpolation_preserves_endpoints_and_restores_executor(self):
        received = []

        class Task:
            plan_success = True

            def __init__(self):
                self.take_dense_action = lambda controls, save_freq=-1: received.append(controls)

            def move(self, action):
                self.take_dense_action(action)
                return True

        task = Task()
        original = task.take_dense_action
        path = {"position": np.array([[0., 1.], [1., 3.]]),
                "velocity": np.array([[3., 6.], [3., 6.]])}
        controls = {"left_arm": path, "right_arm": None,
                    "left_gripper": None, "right_gripper": None}
        _move_slowly(task, controls, 3)
        stretched = received[0]["left_arm"]
        self.assertEqual(stretched["position"].shape, (6, 2))
        np.testing.assert_allclose(stretched["position"][[0, -1]], path["position"])
        np.testing.assert_allclose(stretched["velocity"], np.tile([1., 2.], (6, 1)))
        self.assertIs(task.take_dense_action, original)

    def test_executor_is_restored_when_move_fails(self):
        class Task:
            plan_success = True

            def __init__(self):
                self.take_dense_action = lambda controls, save_freq=-1: None

            def move(self, action):
                raise RuntimeError("planner unavailable")

        task = Task()
        original = task.take_dense_action
        with self.assertRaises(RuntimeError):
            _move_slowly(task, None, 3)
        self.assertIs(task.take_dense_action, original)


if __name__ == "__main__":
    unittest.main()
