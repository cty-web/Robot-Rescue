"""Contract tests, with no simulator and no physical-success claims."""
import unittest
from structured_skills import Executor, validate_actions

class FakeTask:
    plan_success = True
    def __init__(self): self.calls = []
    def open_gripper(self, arm): return 'open'
    def back_to_origin(self, arm): return 'home'
    def close_gripper(self, arm): return 'close'
    def move_by_displacement(self, arm, **kwargs): return 'lift'
    def move(self, action):
        self.calls.append(action)
        return action != 'home'

class ContractTests(unittest.TestCase):
    def test_whole_sequence_rejected_before_motion(self):
        task = FakeTask()
        with self.assertRaises(ValueError):
            Executor(task, 'left').execute([{'skill':'open_gripper'}, {'skill':'bad'}])
        self.assertEqual(task.calls, [])
    def test_stop_prevents_later_actions(self):
        task = FakeTask()
        result = Executor(task, 'left').execute([{'skill':'open_gripper'}, {'skill':'return_to_start'},
                                                {'skill':'close_gripper'}])
        self.assertEqual(result, {'status':'stopped', 'completed_actions':1})
        self.assertEqual(task.calls, ['open', 'home'])
    def test_target_and_length_validation(self):
        for bad in [[{'skill':'lift', 'target':'any_object'}],
                    [{'skill':'close_gripper', 'pos':3}],
                    [{'skill':'open_gripper'}] * 9]:
            with self.assertRaises(ValueError): validate_actions(bad)
    def test_pregrasp_required(self):
        task = FakeTask()
        with self.assertRaises(ValueError):
            Executor(task, 'left').execute([{'skill':'open_gripper'}, {'skill':'move_to_grasp', 'target':'current_target'}])
        self.assertEqual(task.calls, [])

if __name__ == '__main__': unittest.main()
