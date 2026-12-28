import unittest

from skills import SkillExecutor, SkillExecutionError, validate_actions


class FakeScene:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


class FakeTask:
    def __init__(self):
        self.plan_success = True
        self.bottle = object()
        self.left_target_pose = ["left target"]
        self.right_target_pose = ["right target"]
        self.calls = []
        self.scene = FakeScene()
        self.fail_move = False

    def grasp_actor(self, actor, **kwargs):
        self.calls.append(("grasp", actor, kwargs))
        return "grasp_action"

    def move_by_displacement(self, arm, **kwargs):
        self.calls.append(("move_by", arm, kwargs))
        return "move_action"

    def place_actor(self, actor, **kwargs):
        self.calls.append(("place", actor, kwargs))
        return "place_action"

    def open_gripper(self, arm, **kwargs):
        self.calls.append(("open", arm, kwargs))
        return "open_action"

    def move(self, action):
        self.calls.append(("execute", action))
        return not self.fail_move


class SkillsTest(unittest.TestCase):
    def test_retract_held(self):
        action = {"skill": "retract_held", "target": "current_target"}
        for arm, params, distance in [("left", {}, .14), ("right", {"distance_m": .07}, .07)]:
            task = FakeTask()
            executor = SkillExecutor(task, arm)
            setattr(task, f"is_{arm}_gripper_close", lambda: False)
            with self.assertRaisesRegex(SkillExecutionError, "closed gripper"):
                executor.execute(action)
            self.assertEqual(task.calls, [])
            setattr(task, f"is_{arm}_gripper_close", lambda: True)
            executor.execute({**action, **params})
            self.assertEqual(task.calls, [("move_by", arm, {"y": -distance, "move_axis": "world"}),
                                         ("execute", "move_action")])
            task.fail_move = True
            with self.assertRaises(SkillExecutionError):
                executor.execute_sequence([action, {"skill": "wait"}])
            self.assertEqual(task.scene.steps, 0)
        for val in [0, -.14, .21, float("nan"), True]:
            with self.assertRaises(ValueError):
                validate_actions([{**action, "distance_m": val}])
        with self.assertRaises(ValueError):
            validate_actions([{"skill": "retract_held"}])

    def test_removed_observation_skill_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_actions([{"skill": "move_to_observation"}])

    def test_invalid_sequence_is_rejected_before_motion(self):
        task = FakeTask()
        ex = SkillExecutor(task, "left")
        with self.assertRaises(ValueError):
            ex.execute_sequence([{"skill": "open_gripper"}, {"skill": "grasp", "target": "unknown"}])
        self.assertEqual(task.calls, [])
        for val in [float("nan"), float("inf"), True, 99]:
            with self.assertRaises(ValueError):
                validate_actions([{"skill": "lift", "target": "current_target", "distance_m": val}])
        with self.assertRaises(ValueError):
            validate_actions([{"skill": "wait", "steps": 1.5}])

    def test_original_task_mapping_and_parameters(self):
        task = FakeTask()
        ex = SkillExecutor(task, "right")
        self.assertEqual(ex.execute_sequence([
            {"skill": "grasp", "target": "current_target"},
            {"skill": "lift", "target": "current_target"},
            {"skill": "adjust_to_target", "target": "current_target"},
        ]), 3)
        self.assertEqual(task.calls[0][2], {"arm_tag": "right", "pre_grasp_dis": 0.1, "grasp_dis": 0.0})
        self.assertEqual(task.calls[2][2], {"z": 0.1, "move_axis": "arm"})
        self.assertEqual(task.calls[4][2], {"target_pose": task.right_target_pose, "arm_tag": "right",
            "functional_point_id": 0, "pre_dis": 0.0, "dis": 0.02, "is_open": False})

    def test_failure_and_cancellation_stop_sequence(self):
        task = FakeTask()
        task.fail_move = True
        ex = SkillExecutor(task, "left")
        with self.assertRaises(SkillExecutionError):
            ex.execute_sequence([{"skill": "open_gripper"}, {"skill": "wait", "steps": 2}])
        self.assertEqual(task.scene.steps, 0)
        task.fail_move = False
        self.assertEqual(ex.execute_sequence([{"skill": "open_gripper"}, {"skill": "wait", "steps": 2}],
            after_skill=lambda action: False), 1)
        self.assertEqual(task.scene.steps, 0)

    def test_failed_planner_never_constructs_action(self):
        task = FakeTask()
        task.plan_success = False
        with self.assertRaises(SkillExecutionError):
            SkillExecutor(task, "left").execute({"skill": "open_gripper"})
        self.assertEqual(task.calls, [])

    def test_private_exception_is_not_exposed(self):
        task = FakeTask()
        def private_failure(*args, **kwargs):
            raise RuntimeError("private pose = 1,2,3")
        task.grasp_actor = private_failure
        with self.assertRaises(SkillExecutionError) as result:
            SkillExecutor(task, "left").execute({"skill": "grasp", "target": "current_target"})
        self.assertNotIn("private", str(result.exception))


if __name__ == "__main__":
    unittest.main()
