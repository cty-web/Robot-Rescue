"""Guard against treating planner failure as recoverable by clearing a flag."""
import unittest
from unittest.mock import Mock

from recovery_skills import RecoveryUnavailable, regrasp_after_miss


class RecoveryPreconditionTest(unittest.TestCase):
    def test_planner_failure_does_not_clear_flag_or_move(self):
        task = Mock()
        task.plan_success = False
        with self.assertRaises(RecoveryUnavailable):
            regrasp_after_miss(task, "handover_block", "left")
        self.assertIs(task.plan_success, False)
        task.move.assert_not_called()
        task.open_gripper.assert_not_called()
        task.setup_demo.assert_not_called()


if __name__ == "__main__":
    unittest.main()
