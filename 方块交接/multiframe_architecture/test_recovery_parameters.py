"""CPU checks for recovery parameters and computed target geometry."""
import unittest
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

envs = types.ModuleType('envs')
utils = types.ModuleType('envs.utils')
utils.Action = object
with patch.dict(sys.modules, {'envs': envs, 'envs.utils': utils}):
    from skills import PlanningFailure, SkillExecutor, validate_actions


class RecoveryParameterTest(unittest.TestCase):
    def test_pull_towards_camera_uses_requested_distance(self):
        class Task:
            plan_success = True
            box = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=np.array([0., 0., 0.])))
            cameras = SimpleNamespace(head_camera_id=0, static_camera_info_list=[{'position': [3., 4., 2.]}])
            def move_by_displacement(self, arm, **kwargs):
                self.delta = kwargs
                return 'pull'
            def move(self, *actions):
                return True
        task = Task()
        SkillExecutor(task, 'left').execute({'skill': 'pull_toward_camera',
                                             'target': 'current_target', 'distance_m': 0.1})
        self.assertAlmostEqual(task.delta['x'], 0.06)
        self.assertAlmostEqual(task.delta['y'], 0.08)

    def test_place_yaw_rotates_both_poses_about_target(self):
        class Task:
            plan_success = True
            box = object()
            target_box = SimpleNamespace(get_functional_point=lambda *args: SimpleNamespace(p=np.zeros(3)))
            def place_actor(self, *args, **kwargs):
                self.moves = [SimpleNamespace(action='move', target_pose=[1., 0., z, 1., 0., 0., 0.])
                              for z in (0.8, 0.75)]
                return ('right', self.moves)
            def back_to_origin(self, arm):
                return ('left', [])
            def move(self, *actions):
                return True
        task = Task()
        SkillExecutor(task, SimpleNamespace(opposite='right')).execute({'skill': 'place', 'yaw_offset_deg': 90})
        for action, z in zip(task.moves, (0.8, 0.75)):
            np.testing.assert_allclose(action.target_pose[:3], [0., 1., z], atol=1e-8)
            self.assertAlmostEqual(abs(action.target_pose[3]), 2 ** -0.5)
            self.assertAlmostEqual(abs(action.target_pose[6]), 2 ** -0.5)
        with self.assertRaises(ValueError):
            validate_actions([{'skill': 'place', 'yaw_offset_deg': 181}])

    def test_planner_failure_is_distinguishable(self):
        class Task:
            plan_success = False
            def move(self, *actions):
                return False
        with self.assertRaises(PlanningFailure):
            SkillExecutor(Task(), 'left')._move('action')


if __name__ == '__main__':
    unittest.main()
