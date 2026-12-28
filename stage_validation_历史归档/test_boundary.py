"""Fast checks for the fixed-step limiter and the high-level response boundary."""
import unittest

from fixed_controller import validate_reply
from simulation_worker import BudgetExceeded, BudgetScene


class FakeScene:
    def __init__(self):
        self.calls = 0

    def step(self):
        self.calls += 1


class BoundaryTest(unittest.TestCase):
    def test_hard_step_limit(self):
        raw = FakeScene()
        scene = BudgetScene(raw)
        scene.budget = 2
        scene.step()
        scene.step()
        with self.assertRaises(BudgetExceeded):
            scene.step()
        self.assertEqual((scene.steps, raw.calls), (2, 2))

    def test_response_whitelist(self):
        reply = {"type": "budget_elapsed", "stage": "grasp", "budget_steps": 12}
        self.assertEqual(validate_reply(reply, "grasp", 12), reply)
        for key in ("box_position", "plan_success", "task_success", "event"):
            with self.assertRaises(ValueError):
                validate_reply({**reply, key: True}, "grasp", 12)
        with self.assertRaises(ValueError):
            validate_reply({**reply, "stage": "lift"}, "grasp", 12)


if __name__ == "__main__":
    unittest.main()
