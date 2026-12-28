"""Planner and contact doubles only. No simulator, GPU or model client."""
import math
import unittest
from types import SimpleNamespace as NS

try:
    import numpy as np
    from transforms3d.quaternions import quat2mat
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Run with .runtime/robotwin/bin/python for motion tests") from exc

from bottle_motion import BottleMotion, grasp_candidates
from rolling_recovery import RollingRecoveryGate
from run_interactive import after_recovery_skill
from skills import RecoveryFailure, SkillExecutor, SkillExecutionError, validate_actions


def action(name, **kwargs):
    return dict(skill=name, target="current_target", **kwargs)


TOP = action("grasp", approach_angle_deg=90)
LIFT = action("lift", axis="world")
PULL = action("pull_toward_camera")
RELEASE = action("retreat_gripper")
ADJUST = action("adjust_to_target")


class Task:
    def __init__(self, side="left"):
        self.plan_success = True
        self.closed = False
        self.support = True
        self.touch = True
        self.center = np.array([.1, .2, .77])
        self.pose = [.1, -.3, 1., 1., 0., 0., 0.]
        self.table = NS(name="table")
        self.bottle = NS(actor=NS(name="bottle"), get_functional_point=lambda i: self.center,
                         get_pose=lambda: NS(to_transformation_matrix=lambda: np.eye(4)))
        self.cameras = NS(head_camera_id=0, static_camera_list=[
            NS(get_entity_pose=lambda: NS(p=np.array([.4, -.2, 1.35])))])
        self.robot = NS()
        self.paths, self.calls, self.goals = [], [], []
        self.reject = lambda pose: False
        self.q = np.array([0., 0.])
        entity = NS(get_qpos=lambda: self.q, get_active_joints=lambda: [NS(get_name=lambda: "j")])
        fingers = [(NS(child_link=NS(get_name=lambda i=i: i)), 1., 0.) for i in ("a", "b")]
        for key, value in (("entity", entity), ("arm_joints_name", ["j"]),
                           ("plan_path", self.plan), ("gripper", fingers)):
            setattr(self.robot, side+"_"+key, value)
        setattr(self, side+"_joint_path", self.paths)
        setattr(self, "is_"+side+"_gripper_close", lambda: self.closed)
        setattr(self, "is_"+side+"_gripper_open", lambda: not self.closed)
        setattr(self, side+"_target_pose", [])

    def check_actors_contact(self, actor, other):
        return self.support if other == "table" else self.closed and (other == "a" or self.touch)

    def get_arm_pose(self, arm):
        return self.pose

    def plan(self, pose, last_qpos, constraint_pose):
        assert last_qpos.dtype == np.float32
        self.goals.append(pose)
        if self.reject(pose):
            return dict(status="Fail")
        return dict(status="Success", pose=pose, position=np.array([[last_qpos[0]+.01]]),
                    velocity=np.zeros((1, 1)))

    def take_dense_action(self, controls):
        p = controls["left_arm"] or controls["right_arm"]
        self.q[0] = p["position"][-1, 0]
        if self.closed and p["pose"][2] > self.pose[2] + .01:
            self.support = False
        self.pose = p["pose"]
        return True

    def close_gripper(self, arm):
        return "close"

    def open_gripper(self, arm):
        return "open"

    def place_actor(self, *args, **kw):
        return "adjust"

    def move(self, cmd):
        self.calls.append(cmd)
        if cmd != "adjust":
            self.closed = cmd == "close"
        return True


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.t = Task()
        self.ex = SkillExecutor(self.t, "left")

    def test_direct_top_lift_adjust_both_arms(self):
        for side in ("left", "right"):
            t = Task(side)
            SkillExecutor(t, side).execute_sequence([TOP, LIFT, ADJUST])
            self.assertEqual(t.calls, ["close", "adjust"])
            self.assertTrue(np.allclose(np.subtract(t.goals[2][:3], t.goals[1][:3]), [0,0,.1]))
            self.assertTrue(np.allclose(quat2mat(t.pose[3:])[:, 0], [0,0,-1]))

    def test_failed_lift_pull_and_lift_without_release(self):
        self.ex.execute(TOP)
        t = self.t
        t.reject = lambda p: True
        with self.assertRaisesRegex(RecoveryFailure, "lift: planning_failed"):
            self.ex.execute(LIFT)
        self.assertTrue(t.plan_success)
        self.assertEqual(len(t.paths), 2)
        old = t.pose
        t.reject = lambda p: False
        self.ex.execute(PULL)
        self.assertTrue(np.allclose(np.subtract(t.pose, old), [.084,-.112,0,0,0,0,0]))
        self.ex.execute_sequence([LIFT,ADJUST])
        self.assertEqual(t.calls, ["close", "adjust"])

    def test_slanted_pull_release_wait_and_regrasp(self):
        t = self.t
        t.reject = lambda p: quat2mat(p[3:])[2,0] < -.999
        with self.assertRaisesRegex(RecoveryFailure, "pregrasp: planning_failed"):
            self.ex.execute(TOP)
        self.assertFalse(t.calls or t.paths)
        self.ex.execute_sequence([action("grasp", approach_angle_deg=60), PULL, RELEASE])
        self.assertEqual(t.calls, ["close","open"])
        self.assertAlmostEqual(t.goals[-1][2]-t.goals[-2][2], .1*math.sin(math.pi/3))
        gate = RollingRecoveryGate()
        after_recovery_skill(dict(action=RELEASE,returned=True),gate)
        with self.assertRaises(ValueError):
            gate.check(dict(actions=[TOP]),None)
        for i in range(3):
            gate.check(dict(actions=[TOP if i==2 else {"skill":"wait"}],
                            rolling_observation=dict(motion="stationary",evidence="still")),
                       dict(index=i,action=dict(skill="wait"),returned=True,start_step=0,
                            end_step=125,frames=[{'step': t} for t in (0,60,125)]))
        self.assertFalse(gate.active)
        t.reject = lambda p: False
        self.ex.execute_sequence([TOP,LIFT,ADJUST])
        self.assertEqual(t.calls, ["close","open","close","adjust"])

    def test_approach_rejected_before_any_motion(self):
        self.t.reject = lambda p: p[2] < .94
        with self.assertRaisesRegex(RecoveryFailure, "approach: planning_failed"):
            self.ex.execute(TOP)
        self.assertFalse(self.t.paths or self.t.calls)

    def test_angles_and_finger_geometry(self):
        for yaw in (0, 45, 90):
            a = math.radians(yaw)
            axis = np.array([math.cos(a),math.sin(a),0])
            for pitch in (0,30,60,75,90):
                for pre, goal in grasp_candidates(self.t.center,axis,pitch,.1,0,np.zeros(3)):
                    r = quat2mat(goal[3:])
                    self.assertAlmostEqual(r[2,0], -math.sin(math.radians(pitch)))
                    self.assertAlmostEqual(r[:,1]@axis,0)
                    self.assertTrue(np.allclose(goal[:3]+.12*r[:,0],self.t.center))
                    self.assertTrue(np.allclose(np.subtract(goal[:3],pre[:3]),.1*r[:,0]))

    def test_missing_contact_or_table(self):
        self.t.touch = False
        with self.assertRaisesRegex(RecoveryFailure, "close: grip_unconfirmed"):
            self.ex.execute(TOP)
        for cmd in (LIFT,PULL):
            with self.assertRaisesRegex(RecoveryFailure, "grip_unconfirmed"):
                self.ex.execute(cmd)
        self.t.support = False
        for cmd in (PULL,RELEASE):
            with self.assertRaisesRegex(RecoveryFailure, "table_support_required"):
                self.ex.execute(cmd)
        self.assertEqual(self.t.calls,["close"])

    def test_failure_during_motion_is_not_replanned(self):
        self.t.take_dense_action = lambda controls: False
        with self.assertRaisesRegex(RecoveryFailure, "pregrasp: execution_failed"):
            self.ex.execute(TOP)
        self.assertEqual(len(self.t.paths),1)
        self.assertFalse(self.t.calls)

    def test_failed_retreat_still_requires_wait(self):
        self.ex.execute(TOP)
        self.t.reject = lambda p: True
        with self.assertRaisesRegex(RecoveryFailure, "retreat: planning_failed") as err:
            self.ex.execute(RELEASE)
        gate = RollingRecoveryGate()
        after_recovery_skill(dict(action=RELEASE, returned=False, failure_stage=err.exception.stage),gate)
        self.assertTrue(gate.active)

    def test_actual_angle_mismatch_does_not_close(self):
        self.t.get_arm_pose = lambda arm: [0., 0., .9, 1., 0., 0., 0.]
        with self.assertRaisesRegex(RecoveryFailure, "approach: angle_mismatch"):
            self.ex.execute(TOP)
        self.assertEqual(self.t.calls, [])

    def test_pull_contact_loss_stops_remaining_segments(self):
        self.ex.execute(TOP)
        run = self.t.take_dense_action
        def slip(controls):
            self.t.touch = False
            return run(controls)
        self.t.take_dense_action = slip
        with self.assertRaisesRegex(RecoveryFailure, "pull: pull_contact_lost"):
            self.ex.execute_sequence([PULL, RELEASE])
        self.assertEqual(len(self.t.paths), 3)
        self.assertEqual(self.t.calls, ["close"])

    def test_unexpected_retreat_error_still_requires_wait(self):
        gate = RollingRecoveryGate()
        after_recovery_skill(dict(action=RELEASE, returned=False,
                                  failure_reason="table_support_required"), gate)
        self.assertFalse(gate.active)
        after_recovery_skill(dict(action=RELEASE, returned=False), gate)
        self.assertTrue(gate.active)

    def test_dual_hook_symmetry(self):
        far = np.array([0.,1.,0.])
        for sign in (-1,1):
            goals = list(BottleMotion._dual_goals(self.t.center,far,.034,35,sign,.14))
            for _, pose, _ in goals:
                rot = quat2mat(pose[3:])
                self.assertAlmostEqual(abs(rot[0,1]),1.)
                self.assertAlmostEqual(rot[2,1],0.)
            self.assertTrue(np.allclose(np.subtract(goals[2][1][:3], goals[3][1][:3]),.14*far))

    def test_dual_hook_slowdown(self):
        q = np.arange(12,dtype=np.float32).reshape(4,3)
        slowed = BottleMotion._slow_path(dict(position=q), 5.6, .004)
        self.assertEqual(len(slowed['position']),1401)
        self.assertTrue(np.allclose(slowed['position'][[0,-1]],q[[0,-1]]))
        self.assertFalse(slowed['velocity'][[0,-1]].any())

    def test_dual_hook_parameters(self):
        for kw in [dict(speed_m_s=0),dict(hold_steps=3.5),dict(distance_m=.3)]:
            with self.assertRaises(ValueError):
                validate_actions([action("dual_finger_hook",**kw)])

    def test_rigid_arc(self):
        pivot = np.array([.002,.14,.774])
        for sweep in (45., -45., 37.):
            pose = [-.24,.06,.88,1.,0.,0.,0.]
            goals = list(BottleMotion._arc_goals(pose,pivot,sweep))
            self.assertEqual(len(goals),1+math.ceil(abs(sweep)/5))
            tip = np.array([.15557,-.045,0.])
            for i,(_,g,lock) in enumerate(goals[:-1],1):
                self.assertIsNone(lock)
                a = math.radians(sweep*i/(len(goals)-1))
                c, s = math.cos(a), math.sin(a)
                r = np.array([[c,-s,0],[s,c,0],[0,0,1]])
                self.assertTrue(np.allclose(quat2mat(g[3:]),r))
                self.assertTrue(np.allclose(g[:3]+r@tip,pivot+r@(pose[:3]+tip-pivot)))
            self.assertAlmostEqual(goals[-1][1][2]-goals[-2][1][2],.10)

    def test_arc_parameters(self):
        validate_actions([action("rotate_hook", end="bottom", pivot="cap",rotation_deg=45)])
        for kw in [dict(pivot="bottom"),dict(end="bad"),dict(rotation_deg=0),
                   dict(angular_speed_deg_s=-2),dict(rotation_deg=True)]:
            with self.assertRaises(ValueError):
                validate_actions([action("rotate_hook",**kw)])

    def test_pivot_ends(self):
        center = np.array([-.12,.14,.774])
        far = np.array([0.,1.,0.])
        for end, direction in [('bottom', -1), ('cap', 1)]:
            site, outward = BottleMotion._pivot_site(center,[1,0,0],.125,.8,end)
            self.assertAlmostEqual(site[0],center[0]+direction*.1)
            goals = list(BottleMotion._hook_goals(site,far,.034,35,22,1,.08,outward))
            for _, pose, _ in goals:
                rot = quat2mat(pose[3:])
                tip = pose[:3]+.15557*rot[:,0]-.045*rot[:,1]
                self.assertAlmostEqual(tip[0],site[0])
                self.assertGreater(direction*rot[0,1],0)
            self.assertTrue(np.allclose(np.subtract(goals[2][1][:3],goals[3][1][:3]),.08*far))
        for kw in [dict(end="wrong"),dict(offset_fraction=1),dict(distance_m=.25)]:
            with self.assertRaises(ValueError):
                validate_actions([action("pivot_bottle",**kw)])
        gate = RollingRecoveryGate()
        after_recovery_skill(dict(action=action("pivot_bottle"),returned=True),gate)
        self.assertTrue(gate.active)

    def test_hook_tip_and_idle_finger(self):
        center = np.array([-.12,.14,.774])
        far = np.array([0.,1.,0.])
        goals = list(BottleMotion._hook_goals(center,far,.034,35,22,1,.14))
        self.assertEqual([g[0] for g in goals],["over","hook","engage","draw","release"])
        tips = []
        for _, pose, _ in goals:
            rot = quat2mat(pose[3:])
            middle = pose[:3] + .15557*rot[:,0]
            active, idle = middle - .045*rot[:,1], middle + .045*rot[:,1]
            self.assertGreater(idle[2],active[2])
            self.assertGreater(idle[1],active[1])
            tips.append(active)
        self.assertTrue(np.allclose(tips[2]-tips[3],.14*far))
        self.assertAlmostEqual(tips[2][0],center[0])

    def test_hook_rejects_wrong_orientation_and_closed_hand(self):
        hook = action("single_finger_hook")
        with self.assertRaisesRegex(RecoveryFailure, "unsupported_orientation"):
            self.ex.execute(hook)
        self.t.closed = True
        with self.assertRaisesRegex(RecoveryFailure, "open_gripper_required"):
            self.ex.execute(hook)
        self.assertFalse(self.t.calls or self.t.paths)
        for args in (dict(distance_m=.21),dict(approach_angle_deg=60)):
            with self.assertRaises(ValueError):
                validate_actions([dict(hook,**args)])

    def test_hook_requires_wait_after_motion(self):
        for steps, active in [(0,False),(200,True)]:
            gate = RollingRecoveryGate()
            after_recovery_skill(dict(action=action("single_finger_hook"), returned=False,
                                      start_step=0, end_step=steps), gate)
            self.assertEqual(gate.active, active)

    def test_invalid_parameters(self):
        for cmd in [dict(TOP,approach_angle_deg=x) for x in (-1,91,True,None,float("nan"))]+[
                dict(TOP,pre_grasp_distance_m=.02,grasp_distance_m=.03),dict(LIFT,axis="z"),
                dict(PULL,distance_m=.3),dict(RELEASE,distance_m=0),{"skill":"pull_toward_camera"}]:
            with self.assertRaises(ValueError):
                validate_actions([cmd])

    def test_interrupts_and_private_failures(self):
        class Stop(Exception): pass
        def abort(p): raise Stop()
        self.t.reject = abort
        with self.assertRaises(Stop):
            SkillExecutor(self.t,"left",interrupt_exceptions=(Stop,)).execute(TOP)
        with self.assertRaisesRegex(SkillExecutionError,"skill execution interrupted"):
            self.ex.execute(TOP)


if __name__ == "__main__":
    unittest.main()
