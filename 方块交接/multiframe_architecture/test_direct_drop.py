import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from test_skill_feedback import controller


class Left(str):
    opposite = 'right'


class DirectRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.pose = SimpleNamespace(p=np.array([0.,0.,.84]), q=[1.,0.,0.,0.])
        self.task = Mock()
        self.task.box.get_pose.return_value = self.pose
        self.task.box.get_contact_point.return_value = [0.,0.,.77]
        self.task.robot.get_right_tcp_pose.return_value = [0.,0.,.77]
        self.exe = controller.SkillExecutor(self.task, Left('left'))
        for name in ('_home_after_drop','_wait_for_table','_check_receiver_gap','_execute_receiver_paths','_move'):
            setattr(self.exe,name,Mock())
        self.exe._plan_receiver = Mock(return_value=(1,2,3,4,5))
        self.exe._table_support = Mock(return_value=True)
        self.exe.grasp_check_diagnostics = {}
        self.exe.check_grasp = Mock(return_value=True)

    def test_valid(self):
        self.exe._recover_dropped()
        self.assertTrue(self.exe.direct_right)
        self.task.box.get_contact_point.assert_called_once_with(4,'list')
        self.exe.check_grasp.assert_called_once_with('right')
        self.assertEqual(self.exe._home_after_drop.call_count,1)

    def test_inverted_and_flat(self):
        self.exe._select_flat_arm = Mock()
        for q in ([0,1,0,0],[1,0,1,0]):
            self.pose.q=q
            self.exe.direct_right=True
            self.exe._recover_dropped()
            self.assertFalse(self.exe.direct_right)
        self.exe._plan_receiver.assert_not_called()
        self.exe._select_flat_arm.assert_called_once()

    def test_no_path_or_arm_collision(self):
        self.exe._plan_receiver.return_value=None
        self.exe._recover_dropped()
        self.assertFalse(self.exe.direct_right)
        self.exe._plan_receiver.return_value=(1,2,3,4,5)
        self.exe._check_receiver_gap.side_effect=controller.PlanningFailure('blocked')
        self.exe._recover_dropped()
        self.assertFalse(self.exe.direct_right)
        self.exe._execute_receiver_paths.assert_not_called()

    def test_wrong_end_or_no_bilateral_contact(self):
        for z,held in ((.91,True),(.77,False)):
            self.task.robot.get_right_tcp_pose.return_value=[0.,0.,z]
            self.exe.check_grasp.return_value=held
            self.exe._recover_dropped()
            self.assertFalse(self.exe.direct_right)
            self.exe._home_after_drop.assert_called_with(('right',))

    def test_never_release_an_unsupported_object(self):
        self.exe.check_grasp.return_value=False
        self.exe._table_support.return_value=False
        with self.assertRaises(controller.PlanningFailure):
            self.exe._recover_dropped()
        self.assertEqual(self.exe._home_after_drop.call_count,1)


    def test_flat_uses_other_arm_before_motion(self):
        self.task.robot.get_left_tcp_pose.return_value = [-.2, 0, .85]
        self.pose.p[0] = -.1
        self.exe._grasp_paths = ['reserved']
        moves = [SimpleNamespace(target_pose=[0.] * 7), None]
        self.exe._search_downward_grasp = Mock(side_effect=[
            controller.PlanningFailure('left blocked'), ('right', moves)])
        self.exe._preview_followup = Mock(return_value=3)
        self.exe._select_flat_arm(self.pose, np.array([1., 0., 0.]), {})
        self.assertEqual(self.exe.drop_arm, 'right')
        self.assertEqual(self.exe._search_downward_grasp.call_args.args[0], [4, 5, 6, 7])
        self.assertEqual(str(self.exe.arm), 'left')
        self.exe._move.assert_not_called()

    def test_signed_end_and_orientation_are_independent(self):
        self.exe._right_grip(upright=True)
        self.task.robot.get_right_tcp_pose.return_value = [0., 0., .91]
        with self.assertRaises(controller.RightGripFailure):
            self.exe._right_grip(upright=True)
        self.pose.q = [0., 1., 0., 0.]
        with self.assertRaises(controller.PlanningFailure):
            self.exe._right_grip(upright=True)

    def test_no_right_hook_or_wrong_contact(self):
        for skill, params in [('single_finger_hook', {}), ('grasp', {'contact':'side'}),
                              ('grasp', {'contact':'nearest'})]:
            with self.assertRaises(ValueError):
                controller.validate_actions([dict(skill=skill, arm='right', target='current_target', **params)])

    def test_right_lift_retry_keeps_distance(self):
        steps = controller.recovery_steps(dict(skill=controller.RIGHT_LIFT),
            dict(skill='grasp', target='current_target'),
            dict(skill='lift', target='current_target', distance_m=.13))
        self.assertEqual([s['skill'] for s in steps], ['check_grasp','pull_toward_camera','lift'])
        self.assertTrue(all(s['arm'] == 'right' for s in steps))
        self.assertEqual(steps[-1]['distance_m'], .13)
