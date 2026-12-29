import unittest
from unittest.mock import Mock, patch
from test_skill_feedback import controller


class Left(str):
    opposite = 'right'


class GiverRetreatTest(unittest.TestCase):
    def setUp(self):
        self.task = Mock()
        self.task.scene.get_contacts.return_value = []
        self.exe = controller.SkillExecutor(self.task, Left('left'))
        self.exe.handover_transfer_diagnostics = {'phase': 'giver_retreat'}
        self.task.move_by_displacement.return_value = ('left', [Mock(target_pose=[1], args={})])
        self.task.robot.left_arm_joints_name = ['fl_joint5']
        self.exe._plan_chain = Mock(return_value=[('retreat', [], {'position': [[1.]]})])
        self.exe._run_chain = Mock()
        self.exe._clear_path = Mock(return_value=True)

    def test_only_valid_after_giver_retreat(self):
        self.exe.handover_transfer_diagnostics['phase'] = 'receiver_closed'
        with self.assertRaises(controller.PlanningFailure):
            self.exe.recover_giver_retreat()
        self.exe._plan_chain.assert_not_called()

    @patch('collision.set_block_obstacle')
    def test_planned_recovery_and_failure(self, obstacle):
        self.exe._plan_chain.return_value = None
        with self.assertRaises(controller.PlanningFailure):
            self.exe.recover_giver_retreat()
        self.exe._run_chain.assert_not_called()
        self.assertEqual(self.exe.handover_transfer_diagnostics['phase'], 'giver_retreat')
        self.assertEqual(obstacle.call_args_list[-1].args[2], False)

    @patch('collision.set_block_obstacle')
    def test_unsafe_arm_clearance_stops_recovery(self, obstacle):
        self.exe._clear_path.return_value = False
        with self.assertRaises(controller.PlanningFailure):
            self.exe.recover_giver_retreat()
        self.exe._run_chain.assert_not_called()
        self.assertEqual(self.exe.handover_transfer_diagnostics['phase'], 'giver_retreat')

    @patch('collision.set_block_obstacle')
    def test_recovery_completes_after_checked_motion(self, obstacle):
        self.exe.recover_giver_retreat()
        self.exe._run_chain.assert_called_once()
        self.assertEqual(self.exe._run_chain.call_args.kwargs['settle'], 50)
        self.assertEqual(self.exe.handover_transfer_diagnostics['phase'], 'complete')

    def test_shorter_withdrawal_after_unsafe_interior_sample(self):
        unsafe = [('retreat', [], {'position': [[1.], [1.65], [1.]]})]
        safe = self.exe._plan_chain.return_value
        self.exe._plan_chain.side_effect = [unsafe, safe]
        attempts = []
        self.exe._checked_left_retreat((.1, .075), attempts)
        self.assertEqual(attempts[0]['rejected'], 'left_wrist_bend')
        self.assertEqual(attempts[1]['distance_m'], .075)
        self.exe._run_chain.assert_called_once_with(safe, attempts[1], settle=50)

    @patch('collision.set_block_obstacle')
    def test_unsafe_recovery_wrist_stops(self, obstacle):
        self.exe._plan_chain.return_value = [('retreat', [], {'position': [[1.7]]})]
        with self.assertRaises(controller.PlanningFailure):
            self.exe.recover_giver_retreat()
        self.exe._run_chain.assert_not_called()
        self.assertFalse(obstacle.call_args.args[2])

    def test_recovery_cannot_be_combined(self):
        with self.assertRaises(ValueError):
            controller.validate_actions([{'skill': 'recover_giver_retreat'}, {'skill': 'wait'}])


if __name__ == '__main__':
    unittest.main()
