"""CPU checks for recovery parameters and computed target geometry."""
import unittest
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import transforms3d as t3d

envs = types.ModuleType('envs')
utils = types.ModuleType('envs.utils')
utils.Action = object
with patch.dict(sys.modules, {'envs': envs, 'envs.utils': utils}):
    from skills import PlanningFailure, SkillExecutor, validate_actions


def fake_entity():
    return SimpleNamespace(get_qpos=lambda: np.zeros(6), get_active_joints=lambda: [
        SimpleNamespace(get_name=lambda i=i: str(i)) for i in range(6)])


def fake_path():
    return dict(status='Success', position=np.zeros((1, 6)), velocity=np.zeros((1, 6)))


class RecoveryParameterTest(unittest.TestCase):
    def test_compound_parameter_validation(self):
        for actions in ([dict(skill='recover_far_object', hook_distance_m=.21)],
                        [dict(skill='recover_grasp_unreachable', approach_angle_deg=-1)],
                        [dict(skill='recover_lift_unreachable', pull_distance_m=True)],
                        [dict(skill='recover_far_object'), dict(skill='wait')]):
            with self.assertRaises(ValueError):
                validate_actions(actions)

    def test_retry_uses_actual_angle_and_preserves_initial_parameters(self):
        executor = SkillExecutor(None, 'left')
        previous = dict(skill='handover_adjust', front_angle_deg=22.5)
        executor.receiver_angle = 15.
        retry = executor.retry_adjustment(previous, 'receiver_missed')
        self.assertEqual(retry['front_angle_deg'], 30.)
        executor.receiver_angle = 30.
        shifted = executor.retry_adjustment(retry, 'grippers_close')
        self.assertEqual(shifted['front_angle_deg'], 10.)
        self.assertEqual(shifted['left_shift_m'], .02)
        self.assertEqual(executor.failed_receiver_angles, {15., 30.})
        self.assertEqual(previous['front_angle_deg'], 22.5)
        executor.retry_adjustment(shifted, 'tilted')
        self.assertTrue(executor.vertical_only)
        self.assertEqual(executor.retry_adjustment(shifted, 'giver_slip'), shifted)
        self.assertFalse(executor.vertical_only)

    def test_drop_settle_requires_stable_support_and_clear_fingers(self):
        from unittest.mock import Mock
        def contact(name):
            return SimpleNamespace(bodies=[SimpleNamespace(entity=SimpleNamespace(name=n))
                                           for n in ('box', name)])
        contacts = []
        scene = SimpleNamespace(step=Mock(), get_contacts=lambda: contacts)
        pose = SimpleNamespace(p=[0., 0., .8], q=[1., 0., 0., 0.])
        box = SimpleNamespace(actor=SimpleNamespace(name='box'), get_pose=lambda: pose)
        executor = SkillExecutor(SimpleNamespace(scene=scene, box=box, table=SimpleNamespace(name='table')), 'left')
        with self.assertRaises(PlanningFailure):
            executor._wait_for_table()
        contacts.extend([contact('table'), contact('fr_link7')])
        with self.assertRaises(PlanningFailure):
            executor._wait_for_table()
        contacts.pop()
        scene.step.reset_mock()
        executor._wait_for_table()
        self.assertEqual(scene.step.call_count, 75)
        # Persistent small motion (3 mm across 50 steps) may pass.
        scene.step.side_effect = lambda: pose.p.__setitem__(0, pose.p[0] + .00006)
        executor._wait_for_table()
        self.assertAlmostEqual(executor.last_table_wait['samples'][-1]['instability'], .75)
        # Reject rotation alone even when the position stays still.
        scene.step.side_effect = lambda: setattr(pose, 'q', t3d.quaternions.axangle2quat(
            [0., 1., 0.], np.deg2rad(.12 * scene.step.call_count)))
        with self.assertRaisesRegex(PlanningFailure, 'motion_above_limit'):
            executor._wait_for_table()
        scene.step.side_effect = lambda: pose.p.__setitem__(0, pose.p[0] + .001)
        with self.assertRaises(PlanningFailure):
            executor._wait_for_table()

    def test_default_side_and_explicit_nearest(self):
        from unittest.mock import Mock
        task = SimpleNamespace(
            box=SimpleNamespace(config={'scale':[.03,.03,.1]},
                get_pose=lambda: SimpleNamespace(p=np.array([0.,0.,.77]),q=[2**-.5,0,2**-.5,0]),
                get_contact_point=lambda i, mode: [.07 if i==0 else -.07,0,.77]),
            robot=SimpleNamespace(get_left_tcp_pose=lambda:[-.3,0.,.9]),
            table=SimpleNamespace(get_pose=lambda:SimpleNamespace(p=[0.,0.,.74])))
        e=SkillExecutor(task,'left')
        with patch.object(e,'_plan_grasp_group',return_value=('left',[])), patch.object(e,'_move'):
            e.execute(dict(skill='grasp',target='current_target'))
            self.assertEqual(e.grasp_search_diagnostics['selected_contact_group'],'side')
            e.execute(dict(skill='grasp',contact='nearest',target='current_target'))
            self.assertEqual(e.grasp_search_diagnostics['selected_contact_group'],'end')

    def test_check_grasp_uses_both_fingers_on_target(self):
        def hit(a,b):
            return SimpleNamespace(bodies=[SimpleNamespace(entity=SimpleNamespace(name=n)) for n in [a,b]],
                                   points=[SimpleNamespace(impulse=[.01,0.,0.])])
        contacts=[hit('box','fl_link7'),hit('fl_link8','table'),hit('box','fr_link8')]
        e=SkillExecutor(SimpleNamespace(box=SimpleNamespace(actor=SimpleNamespace(name='box')),
            scene=SimpleNamespace(get_contacts=lambda:contacts)),'left')
        with self.assertRaisesRegex(RuntimeError,'bilateral'):
            e.execute(dict(skill='check_grasp'))
        contacts.append(hit('fl_link8','box'))
        e.execute(dict(skill='check_grasp'))
        self.assertTrue(e.grasp_check_diagnostics['bilateral'])

    def test_hook_follows_object_pose_and_rejects_vertical(self):
        def goals(c,a):
            return list(SkillExecutor._hook_goals(c,a,.03,35,-1,.013,.16))
        c=np.array([-.2,.2,.77])
        a=np.array([1.,0.,0.])
        R=t3d.euler.euler2mat(0,0,.2)
        for x,y in zip(goals(c,a),goals(c+.01,-R@a)):
            np.testing.assert_allclose(y[1][:3], c+.01+R@(x[1][:3]-c))
        with self.assertRaises(PlanningFailure):
            goals(c,[0,0,1])

    def test_no_alignment_motion_if_already_correct(self):
        task=SimpleNamespace(box=SimpleNamespace(get_pose=lambda:SimpleNamespace(p=np.zeros(3),
            q=[2**-.5,0.,2**-.5,0.])),robot=SimpleNamespace(get_left_tcp_pose=lambda:[.07,0.,0.]),
            get_arm_pose=lambda arm:[0.,0.,0.,1.,0.,0.,0.])
        e=SkillExecutor(task,'left')
        e.execute(dict(skill='align_held_x',target='current_target'))
        self.assertTrue(e.x_alignment_diagnostics['skipped'])

    def test_stale_chain_never_executes(self):
        robot=SimpleNamespace(left_entity=fake_entity(),left_arm_joints_name=list('012345'),
                              left_plan_path=lambda *a,**kw:fake_path())
        e=SkillExecutor(SimpleNamespace(robot=robot),'left')
        with self.assertRaisesRegex(PlanningFailure,'stale'):
            e._run_chain([('pre',np.ones(6),fake_path())],{})

    def test_old_handover_obeys_new_adjustment_failure(self):
        e=SkillExecutor(SimpleNamespace(),'left')
        with patch.object(e,'_handover_adjust',side_effect=PlanningFailure('blocked')) as adjust:
            with self.assertRaisesRegex(PlanningFailure,'blocked'):
                e.execute(dict(skill='handover'))
            adjust.assert_called_once()

    def test_upright_grasp_guards_transit_and_preserves_approach(self):
        moves = [SimpleNamespace(action='move', target_pose=[i], args=args)
                 for i, args in enumerate(({}, {'constraint_pose': [1, 1, 1, 0, 0, 0]}))]
        grasp = ('left', moves + [SimpleNamespace(action='close')])
        task = SimpleNamespace(box=object(), grasp_actor=lambda *a, **k: grasp)
        executor = SkillExecutor(task, 'left')
        args = dict(pre_grasp_distance_m=.07, grasp_distance_m=0.)
        with patch.object(executor, '_plan_chain', return_value=['checked']) as plan:
            self.assertIs(executor._plan_grasp_group([0], args, False, False), grasp)
            self.assertEqual(executor._grasp_paths, ['checked'])
            self.assertTrue(plan.call_args.kwargs['guard_pre'])
            self.assertEqual(plan.call_args.args[0], [('pre', [0], None),
                            ('approach', [1], [1, 1, 1, 0, 0, 0])])
            plan.side_effect = [None, None, ['alternate']]
            executor._plan_grasp_group([0, 1], args, False, False)
            self.assertEqual(executor._grasp_paths, ['alternate'])
            self.assertEqual(executor.grasp_search_diagnostics['upright_attempts'][-1]['face'], 1)
            plan.side_effect = None
            plan.return_value = None
            with self.assertRaises(PlanningFailure):
                executor._plan_grasp_group([0], args, False, False)

    def test_grasp_nearest_selects_contact_group_by_current_tcp(self):
        class Box:
            config = {'scale': [0.03, 0.03, 0.1]}
            def get_pose(self): return SimpleNamespace(p=np.array([0., 0., .9]), q=[1., 0., 0., 0.])
            def get_contact_point(self, i, mode):
                return [1., 0., 0., 1., 0., 0., 0.] if i == 0 else [-1., 0., 0., 1., 0., 0., 0.]
        class Task:
            box = Box()
            table = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0., 0., .74]))
            robot = SimpleNamespace(get_left_tcp_pose=lambda: [-2., 0., 0., 1., 0., 0., 0.])
            plan_success = True
            def grasp_actor(self, box, arm_tag, contact_point_id, **kwargs):
                self.selected = contact_point_id
                return ('left', [SimpleNamespace(action='move', target_pose=[i], args={})
                                 for i in range(2)])
            def move(self, action): return True
        task = Task()
        executor = SkillExecutor(task, 'left')
        with patch.object(executor, '_plan_chain', return_value=['checked']), patch.object(executor, '_run_chain'):
            executor.execute({'skill': 'grasp', 'target': 'current_target', 'contact': 'nearest'})
        self.assertEqual(task.selected, [4, 5, 6, 7])
        self.assertEqual(executor.grasp_search_diagnostics['selected_contact_group'], 'end')
        self.assertEqual(executor.grasp_search_diagnostics['gripper_to_contact_m'], {'side': 3., 'end': 1.})

    def test_front_adjustment_skips_unreachable_receiver_before_motion(self):
        self._run_front_adjustment(False)

    def test_front_adjustment_switches_angle_after_all_preferred_paths_collide(self):
        self._run_front_adjustment(True)

    def _run_front_adjustment(self, fallback):
        from unittest.mock import Mock
        class Arm(str):
            opposite = 'right'
        box = SimpleNamespace(p=np.array([0., 0., 1.]), q=[1., 0., 0., 0.])
        fp = SimpleNamespace(p=np.array([0., 0., .9]), q=[0., 1., 0., 0.])
        paths = [dict(status='Success', position=np.array([[bend]]), velocity=np.zeros((1, 1)))
                 for bend in (1.8, .5, .2, 1.2)]
        robot = SimpleNamespace(left_plan_path=Mock(side_effect=paths*2), left_arm_joints_name=['fl_joint5'],
            left_entity=SimpleNamespace(get_qpos=lambda: np.zeros(1),
                get_active_joints=lambda: [SimpleNamespace(get_name=lambda: 'fl_joint5')]),
            get_left_tcp_pose=lambda: [0., 0., 1.07], get_left_ee_pose=lambda: [0.,0.,1.19,1.,0.,0.,0.])
        task = SimpleNamespace(robot=robot, box=SimpleNamespace(get_pose=lambda: box,
            get_functional_point=Mock(return_value=fp), get_contact_point=Mock(return_value=[0.,0.,.93])),
            block_middle_pose=[0.,0.,.9,0.,1.,0.,0.], scene=SimpleNamespace(step=lambda: None),
            left_joint_path=[], take_dense_action=Mock(return_value=True))
        executor = SkillExecutor(task, Arm('left'))
        def check(other, center, rotation, diag, angle, predicted):
            task.take_dense_action.assert_not_called()
            np.testing.assert_allclose(center, [0.,0.,.93], atol=1e-8)
            np.testing.assert_allclose(predicted.p, box.p, atol=1e-8)
            forward = executor._face_approaches(rotation, angle)[0][1]
            rad = np.deg2rad(angle)
            np.testing.assert_allclose(forward, [-np.cos(rad), np.sin(rad), 0.], atol=1e-7)
            if rotation[1, 0] < -.9:
                return None
            diag['score_deg'] = 1.
            return (paths[1], paths[1])
        def settle(controls):
            self.assertIs(controls['left_arm'], paths[1])
            box.q = robot.left_plan_path.call_args_list[-3].args[0][3:]
            return True
        task.take_dense_action.side_effect = settle
        def clear(left, receiver, attempt, shift):
            return not fallback or attempt['front_angle_deg'] != 22.5
        with patch.object(executor, '_plan_receiver', side_effect=check), patch.object(executor, '_pair_clear', side_effect=clear):
            executor.execute({'skill':'handover_adjust'})
        self.assertTrue(executor.handover_ready)
        self.assertEqual(executor.handover_adjust_diagnostics['attempts'][2]['rejected'], 'receiver_unreachable')
        selected = 15. if fallback else 22.5
        self.assertEqual(executor.handover_adjust_diagnostics['selected_front_angle_deg'], selected)
        self.assertEqual(executor.handover_adjust_diagnostics['selected_yaw_offset_deg'], 90.-selected)
        task.take_dense_action.assert_called_once()
        task.box.get_functional_point.assert_called_with(0, 'pose')
        task.box.get_contact_point.assert_called_with(4, 'list')

    def test_front_face_rejects_mirrored_yaw(self):
        mirrored = t3d.euler.euler2mat(0., 0., np.deg2rad(22.5))
        self.assertEqual(SkillExecutor._face_approaches(mirrored, 22.5), [])

    def test_tilted_rotated_block_uses_all_four_side_normals(self):
        rotation = t3d.euler.euler2mat(*np.deg2rad([177., 5., 63.]))
        candidates = SkillExecutor._face_approaches(rotation)
        self.assertEqual(len({tuple(v) for _, v in candidates}), 4)
        self.assertAlmostEqual(candidates[0][1][0], -max(abs(rotation[0, :2])))
        for face, direction in candidates:
            jaw = np.cross(direction, rotation[:, 2])
            self.assertAlmostEqual(abs(jaw @ rotation[:, 1 - face]), 1.)
            self.assertAlmostEqual(abs(direction @ rotation[:, face]), 1.)

    def test_face_aligned_receiver_prefers_right_and_checks_both_paths(self):
        from unittest.mock import Mock
        success = dict(status='Success', position=np.array([[.5]]), velocity=np.zeros((1, 1)))
        fail = dict(status='Fail')
        plan = Mock(side_effect=[success, fail, success, success])
        robot = SimpleNamespace(right_entity=SimpleNamespace(get_qpos=lambda: np.array([.5]),
            get_active_joints=lambda: [SimpleNamespace(get_name=lambda: 'j')]),
            right_arm_joints_name=['j'], right_plan_path=plan)
        task = SimpleNamespace(robot=robot, right_joint_path=[], take_dense_action=Mock(return_value=True),
            close_gripper=lambda side: 'close', move=Mock(return_value=True), plan_success=True, grasp_actor=Mock(return_value='fallback'),
            box=SimpleNamespace(get_contact_point=lambda i, mode: [.01, .02, .94]))
        executor = SkillExecutor(task, 'left')
        executor.handover_transfer_diagnostics = {}
        collision = SimpleNamespace(set_block_obstacle=Mock())
        with patch.dict(sys.modules, {'collision': collision}), patch.dict(
                SkillExecutor.execute.__globals__, {'Action': lambda *a, **kw: kw}):
            executor._right_face_grasp('right', [0], np.diag([1., -1., -1.]))
            self.assertEqual(plan.call_count, 4)
            self.assertEqual(task.take_dense_action.call_count, 2)
            self.assertIs(task.right_joint_path[0], success)
            task.move.assert_called_once_with('close')
            self.assertEqual(executor.handover_transfer_diagnostics['approach_source'], 'preplanned')
            np.testing.assert_allclose(plan.call_args_list[0].args[0][:3], [.23, .02, .94])
            np.testing.assert_allclose(plan.call_args_list[1].args[0][:3], [.13, .02, .94])
            self.assertEqual(plan.call_args.kwargs['last_qpos'][0], .5)
            plan.side_effect = None
            plan.return_value = fail
            with self.assertRaises(PlanningFailure):
                executor._right_face_grasp('right', [4], np.eye(3))
            task.grasp_actor.assert_not_called()
            self.assertEqual(len(executor.handover_transfer_diagnostics['face_attempts']), 8)
            self.assertFalse(collision.set_block_obstacle.call_args.args[-1])

    def test_receiver_reuses_or_replans_from_actual_state(self):
        from unittest.mock import Mock
        def path(q):
            return dict(status='Success', position=np.array([[q]]), velocity=np.zeros((1, 1)))
        for degrees, failed in [(1., False), (3., False), (3., True)]:
            actual = np.array([.8, np.deg2rad(degrees)])
            revised = dict(status='Fail', planner_status='IK_FAIL') if failed else path(.2)
            plan = Mock(return_value=revised)
            robot = SimpleNamespace(right_entity=SimpleNamespace(get_qpos=lambda: actual),
                                    right_plan_path=plan)
            task = SimpleNamespace(robot=robot, right_joint_path=[], take_dense_action=Mock(return_value=True))
            executor = SkillExecutor(task, 'left')
            executor.handover_transfer_diagnostics = {}
            first, second = path(0.), path(.1)
            args = (first, second, [1.], [1, 1, 1, 0, 0, 0], [1])
            if failed:
                with self.assertRaisesRegex(PlanningFailure, 'IK_FAIL'):
                    executor._execute_receiver_paths(*args)
                self.assertEqual(task.take_dense_action.call_count, 1)
            else:
                executor._execute_receiver_paths(*args)
                self.assertIs(task.take_dense_action.call_args.args[0]['right_arm'],
                              second if degrees <= 2 else revised)
            self.assertIs(task.take_dense_action.call_args_list[0].args[0]['right_arm'], first)
            if degrees > 2:
                np.testing.assert_array_equal(plan.call_args.kwargs['last_qpos'], actual)
            else:
                plan.assert_not_called()

    def test_receiver_rejects_round_trip_and_invalid_trajectory(self):
        for q in ([[2.], [0.]], [[np.nan]]):
            log = {}
            path = dict(status='Success', position=q, velocity=np.zeros_like(q))
            self.assertFalse(SkillExecutor._check_arm_path(path, np.zeros(1), log, 'pre'))
            self.assertIn('pre_failure', log)

    def test_transfer_uses_correct_arm_at_each_checkpoint(self):
        class Arm(str):
            opposite = 'right'
        events = []
        task = SimpleNamespace(open_gripper=lambda arm, pos=1.: ('open', arm, pos),
                               move_by_displacement=lambda arm, **kw: ('retreat', arm))
        executor = SkillExecutor(task, Arm('left'))
        executor._move = events.append
        executor._checked_left_retreat = lambda distances, attempts: events.append(('retreat', executor.arm))
        collision = types.ModuleType('collision')
        collision.set_block_obstacle = lambda task, arm, enabled: events.append(('obstacle', arm, enabled))
        with patch.dict(sys.modules, {'collision': collision}):
            executor.handover_transfer_diagnostics = dict(phase='receiver_closed')
            executor.withdraw_receiver()
            self.assertEqual(events, [('open', 'right', 1.), ('obstacle', 'right', True),
                                      ('retreat', 'right'), ('obstacle', 'right', False)])
            with self.assertRaises(RuntimeError):
                executor.finish_handover()
            events.clear()
            executor.handover_transfer_diagnostics = dict(phase='receiver_closed')
            executor.partial_release()
            self.assertEqual(events, [('open', 'left', .5)])
            with self.assertRaises(RuntimeError):
                executor.withdraw_receiver()
            executor.finish_handover()
            self.assertEqual(events[1:], [('open', 'left', 1.), ('obstacle', 'left', True),
                                          ('retreat', 'left'), ('obstacle', 'left', False)])

    def test_handover_retreat_uses_left_block_obstacle_and_cleans_up(self):
        class Arm(str):
            @property
            def opposite(self): return Arm('right')
        class Task:
            robot = SimpleNamespace(get_left_tcp_pose=lambda: [0., 0., .07])
            box = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=np.zeros(3), q=[1., 0., 0., 0.]))
            def grasp_actor(self, *args, **kwargs):
                self.contacts = kwargs['contact_point_id']
                return ('right', ['pre', 'approach', 'close'])
            def open_gripper(self, arm): return 'open'
            def move_by_displacement(self, arm, **kwargs): return 'retreat'
        for fail_retreat in (False, True):
            events = []
            collision = types.ModuleType('collision')
            collision.set_block_obstacle = lambda task, arm, enabled: events.append(('obstacle', str(arm), enabled))
            def move(action):
                events.append(('move', action))
                if action == 'retreat' and fail_retreat:
                    raise PlanningFailure('retreat failed')
            task = Task()
            task.box = SimpleNamespace(get_pose=lambda: SimpleNamespace(
                p=np.zeros(3), q=[0., 1., 0., 0.] if fail_retreat else [1., 0., 0., 0.]))
            executor = SkillExecutor(task, Arm('left'))
            executor._right_face_grasp = lambda arm, ids, axis: task.grasp_actor(contact_point_id=ids)
            executor._checked_left_retreat = lambda distances, attempts: move("retreat")
            executor.handover_ready = True
            with patch.dict(sys.modules, {'collision': collision}), patch.object(executor, '_move', side_effect=move):
                if fail_retreat:
                    with self.assertRaises(PlanningFailure):
                        executor.execute({'skill': 'handover_transfer'})
                else:
                    executor.execute({'skill': 'handover_transfer'})
            self.assertEqual(task.contacts, [0, 1, 2, 3] if fail_retreat else [4, 5, 6, 7])
            self.assertEqual(events, [('move', 'open'), ('obstacle', 'left', True),
                                      ('move', 'retreat'), ('obstacle', 'left', False)])

    def test_left_arm_xy_shift_preserves_grip_and_requires_increased_separation(self):
        from unittest.mock import Mock
        for outcome in ('ok', 'stationary', 'x_only', 'y_only', 'tilt', 'fail'):
            box = SimpleNamespace(p=np.array([0., 0., 1.]), q=[1., 0., 0., 0.])
            pose = [0., 0., 1.07, 1., 0., 0., 0.]
            path = dict(status='Success', position=np.zeros((1, 1)), velocity=np.zeros((1, 1)))
            plan = Mock(side_effect=[path, {'status':'Fail'} if outcome == 'fail' else path])
            robot = SimpleNamespace(left_plan_path=plan, left_arm_joints_name=['j'],
                left_entity=SimpleNamespace(get_qpos=lambda: np.zeros(1),
                    get_active_joints=lambda: [SimpleNamespace(get_name=lambda: 'j')]),
                get_left_tcp_pose=lambda: pose, get_right_tcp_pose=lambda: [.3, -.2, .94])
            def move(controls):
                self.assertIsNone(controls['left_gripper'])
                self.assertIsNone(controls['right_arm'])
                if len(task.left_joint_path) == 2 and outcome != 'stationary':
                    if outcome != 'y_only':
                        pose[0] = box.p[0] = -.05
                    if outcome != 'x_only':
                        pose[1] = box.p[1] = .05
                    if outcome == 'tilt':
                        box.q = t3d.axangles.axangle2mat([1,0,0], .3)
                        box.q = t3d.quaternions.mat2quat(box.q)
                return True
            task = SimpleNamespace(robot=robot, box=SimpleNamespace(get_pose=lambda: box),
                block_middle_pose=[0.,0.,.9,0.,1.,0.,0.], scene=SimpleNamespace(step=lambda: None),
                get_place_pose=Mock(return_value=pose), get_arm_pose=lambda arm: pose,
                left_joint_path=[], take_dense_action=move)
            executor = SkillExecutor(task, 'left')
            if outcome == 'ok':
                executor.execute({'skill':'handover_adjust', 'front_angle_deg':0., 'left_shift_m':.05})
                self.assertEqual(plan.call_args.args[0], [-.05, .05, 1.07, 1., 0., 0., 0.])
                self.assertTrue(executor.handover_ready)
            else:
                with self.assertRaises(RuntimeError):
                    executor.execute({'skill':'handover_adjust', 'front_angle_deg':0., 'left_shift_m':.05})
                self.assertFalse(executor.handover_ready)

    def test_handover_adjustment_tries_upright_then_tilt_and_checks_actual_axis(self):
        class Joint:
            def get_name(self): return 'j0'
        class Entity:
            def get_active_joints(self): return [Joint()]
            def get_qpos(self): return np.zeros(1)
        class Robot:
            def get_left_tcp_pose(self): return [0., 0., .97]
            left_entity = Entity()
            left_arm_joints_name = ['j0']
            def __init__(self): self.calls = 0
            def left_plan_path(self, pose, **kwargs):
                self.calls += 1
                return {'status': 'Fail'} if self.calls == 1 else {'status': 'Success', 'position': [[0.1]], 'velocity': [[0.]]}
        class Scene:
            steps = 0
            def step(self): self.steps += 1
        class Task:
            robot = Robot()
            scene = Scene()
            block_middle_pose = [0., 0., .9, 0., 1., 0., 0.]
            box = SimpleNamespace(get_pose=lambda: SimpleNamespace(
                p=np.array([0., 0., .9]), q=t3d.quaternions.axangle2quat([1., 0., 0.], np.deg2rad(7))))
            plan_success = True
            left_joint_path = []
            def get_place_pose(self, box, target_pose, **kwargs): return target_pose
            def take_dense_action(self, controls): self.moved = controls; return True
        task = Task()
        executor = SkillExecutor(task, 'left')
        executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
        diag = executor.handover_adjust_diagnostics
        self.assertEqual([a['target_tilt_deg'] for a in diag['attempts']], [0., 5.])
        self.assertEqual(diag['selected_target_tilt_deg'], 5.)
        self.assertAlmostEqual(diag['vertical_angle_deg'], 7.)
        self.assertEqual(task.scene.steps, 125)
        self.assertEqual(task.robot.calls, 2)
        self.assertEqual(len(task.left_joint_path), 1)
        self.assertIs(task.moved['left_arm'], task.left_joint_path[0])
        self.assertIsNone(task.moved['right_arm'])
        self.assertTrue(executor.handover_ready)

        task.robot.calls = 0
        retry = executor.retry_adjustment(dict(skill='handover_adjust', front_angle_deg=0.), 'tilted')
        with self.assertRaises(PlanningFailure):
            executor.execute(retry)
        self.assertEqual(task.robot.calls, 1)
        self.assertFalse(executor.handover_ready)
        self.assertEqual(len(task.left_joint_path), 1)

    def test_handover_adjustment_rejects_failed_plans_and_actual_tilt(self):
        class Joint:
            def get_name(self): return 'j0'
        class Entity:
            def get_active_joints(self): return [Joint()]
            def get_qpos(self): return np.zeros(1)
        class Robot:
            def get_left_tcp_pose(self): return [0., 0., .97]
            left_entity = Entity()
            left_arm_joints_name = ['j0']
            succeed = False
            def left_plan_path(self, pose, **kwargs):
                return {'status': 'Success', 'position': [[0.]], 'velocity': [[0.]]} if self.succeed else {'status': 'Fail'}
        class Scene:
            def step(self): pass
        class Task:
            robot = Robot()
            scene = Scene()
            block_middle_pose = [0., 0., .9, 0., 1., 0., 0.]
            box = SimpleNamespace(get_pose=lambda: SimpleNamespace(
                p=np.array([0., 0., .9]), q=t3d.quaternions.axangle2quat([1., 0., 0.], np.deg2rad(12))))
            plan_success = True
            moved = False
            left_joint_path = []
            def get_place_pose(self, box, target_pose, **kwargs): return target_pose
            def take_dense_action(self, controls): self.moved = controls; return True
        task = Task()
        executor = SkillExecutor(task, 'left')
        with self.assertRaises(PlanningFailure):
            executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
        self.assertEqual(len(executor.handover_adjust_diagnostics['attempts']), 25)
        self.assertFalse(task.moved)
        self.assertFalse(executor.handover_ready)
        task.robot.succeed = True
        with self.assertRaisesRegex(RuntimeError, 'verticality'):
            executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
        self.assertFalse(executor.handover_ready)
        with self.assertRaisesRegex(RuntimeError, 'has not passed'):
            executor.execute({'skill': 'handover_transfer'})
        executor.handover_ready = True
        with self.assertRaisesRegex(RuntimeError, 'no longer meets'):
            executor.execute({'skill': 'handover_transfer'})
        self.assertFalse(executor.handover_ready)

    def test_adjustment_rejects_winding_and_executes_only_checked_path(self):
        from unittest.mock import Mock
        def path(values):
            return dict(status='Success', position=np.array(values)[:, None],
                        velocity=np.zeros((len(values), 1)))
        valid = path([0., 1.])
        plan = Mock(side_effect=[path([-6.84]), path([2., 0.]), path([np.nan]), valid])
        robot = SimpleNamespace(get_left_tcp_pose=lambda: [0., 0., .07], left_entity=SimpleNamespace(
            get_active_joints=lambda: [SimpleNamespace(get_name=lambda: 'joint')],
            get_qpos=lambda: np.zeros(1)), left_arm_joints_name=['joint'], left_plan_path=plan)
        task = SimpleNamespace(robot=robot, left_joint_path=[], scene=SimpleNamespace(step=lambda: None),
            block_middle_pose=[0., 0., .9, 0., 1., 0., 0.],
            box=SimpleNamespace(get_pose=lambda: SimpleNamespace(p=np.zeros(3), q=[1., 0., 0., 0.])),
            get_place_pose=Mock(return_value=[0., 0., .9, 1., 0., 0., 0.]),
            take_dense_action=Mock(return_value=True))
        executor = SkillExecutor(task, 'left')
        executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
        attempts = executor.handover_adjust_diagnostics['attempts']
        self.assertEqual([a.get('rejected') for a in attempts],
                         ['joint_travel_limit', 'joint_travel_limit', 'invalid_trajectory', None])
        self.assertEqual(plan.call_count, 4)
        task.take_dense_action.assert_called_once()
        self.assertIs(task.take_dense_action.call_args.args[0]['left_arm'], valid)
        plan.side_effect = None
        plan.return_value = path([2., 0.])
        with self.assertRaises(PlanningFailure):
            executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
        task.take_dense_action.assert_called_once()
        self.assertFalse(executor.handover_ready)

    def test_negative_end_rotates_up_and_lower_grip_blocks_transfer(self):
        from unittest.mock import Mock
        pose = SimpleNamespace(p=np.zeros(3), q=[1., 0., 0., 0.])
        tcp = [0., 0., -.07]
        robot = SimpleNamespace(get_left_tcp_pose=lambda: tcp,
            left_entity=SimpleNamespace(get_active_joints=lambda: [SimpleNamespace(get_name=lambda: 'j')],
                                        get_qpos=lambda: np.zeros(1)), left_arm_joints_name=['j'],
            left_plan_path=lambda *a, **kw: dict(status='Success', position=[[0.]], velocity=[[0.]]))
        task = SimpleNamespace(robot=robot, box=SimpleNamespace(get_pose=lambda: pose),
            block_middle_pose=[0., 0., .9, 0., 1., 0., 0.], left_joint_path=[],
            get_place_pose=Mock(return_value=[0., 0., .9, 1., 0., 0., 0.]),
            scene=SimpleNamespace(step=lambda: None), take_dense_action=lambda controls: True)
        executor = SkillExecutor(task, 'left')
        with self.assertRaisesRegex(RuntimeError, 'above block center'):
            executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
        self.assertFalse(executor.handover_ready)
        target = task.get_place_pose.call_args.kwargs
        self.assertEqual(target['functional_point_id'], 1)
        self.assertAlmostEqual(t3d.quaternions.quat2mat(target['target_pose'][3:])[2, 2], 1.)
        def flip(controls):
            pose.q = [0., 1., 0., 0.]
            tcp[2] = .07
            return True
        task.take_dense_action = flip
        executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
        self.assertTrue(executor.handover_ready)
        tcp[2] = -.07
        with self.assertRaisesRegex(RuntimeError, 'above block center'):
            executor.execute({'skill': 'handover_transfer'})
        self.assertFalse(executor.handover_ready)

    def test_preflight_chains_joint_positions_and_native_action_constraints(self):
        calls = []
        def plan(target, last_qpos, constraint_pose):
            calls.append((last_qpos.copy(), constraint_pose))
            return {'status': 'Success', 'position': [[.25]], 'velocity': [[0.]]}
        robot = SimpleNamespace(left_arm_joints_name=['joint'], left_plan_path=plan,
            left_entity=SimpleNamespace(get_qpos=lambda: np.zeros(1),
                get_active_joints=lambda: [SimpleNamespace(get_name=lambda: 'joint')]))
        executor = SkillExecutor(SimpleNamespace(robot=robot), 'left')
        constraint = [1, 1, 1, 0, 0, 0]
        moves = [SimpleNamespace(target_pose=[], args=args)
                 for args in ({}, {'constraint_pose': constraint})]
        self.assertTrue(executor._grasp_path_available(moves))
        self.assertEqual(calls[1][0][0], .25)
        self.assertEqual(calls[1][1], constraint)

    def test_flat_explicit_nearest_retries_before_motion_only(self):
        q = [2 ** -.5, 0., 2 ** -.5, 0.]
        task = SimpleNamespace(
            box=SimpleNamespace(config={'scale': [.03, .03, .1]},
                get_pose=lambda: SimpleNamespace(p=np.array([0., 0., .77]), q=q),
                get_contact_point=lambda i, mode: [.06 if i == 0 else -.06, 0., .77]),
            robot=SimpleNamespace(get_left_tcp_pose=lambda: [-.3, 0., 1.]),
            table=SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0., 0., .74])),
            grasp_actor=lambda *a, **kw: ('left', [SimpleNamespace(action='move', target_pose=[0, 0, 1, *q])]))
        executor = SkillExecutor(task, 'left')
        action = {'skill': 'grasp', 'target': 'current_target', 'contact': 'nearest'}
        with patch.object(executor, '_grasp_path_available', side_effect=[True, False, True, True]), \
             patch.object(executor, '_search_downward_grasp', side_effect=PlanningFailure()), \
             patch.object(executor, '_move') as move:
            executor.execute(action)
            self.assertEqual(executor.grasp_search_diagnostics['attempted_groups'], ['end'])
            executor.execute(action)
            self.assertEqual(executor.grasp_search_diagnostics['attempted_groups'], ['end', 'side'])
            self.assertEqual(move.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, 'right-side grip'):
                executor.execute({'skill': 'handover_adjust', 'front_angle_deg': 0., 'left_shift_m': 0.})
            move.side_effect = PlanningFailure()
            with self.assertRaises(PlanningFailure):
                executor.execute(action)
            self.assertEqual(move.call_count, 3)

    def test_wrong_end_requires_large_turn_and_failed_execution_is_detected(self):
        for sign in (1, -1):
            task = SimpleNamespace(
                box=SimpleNamespace(get_pose=lambda: SimpleNamespace(p=np.zeros(3),
                    q=[2 ** -.5, 0., sign * 2 ** -.5, 0.])),
                robot=SimpleNamespace(get_left_tcp_pose=lambda: [-.06, 0., 0.],
                    left_entity=fake_entity(), left_arm_joints_name=list('012345'),
                    left_plan_path=lambda *a, **kw: fake_path()),
                left_joint_path=[], take_dense_action=lambda controls: True,
                get_arm_pose=lambda arm: [-.06, 0., .12, 1., 0., 0., 0.])
            executor = SkillExecutor(task, 'left')
            with patch.dict(SkillExecutor.execute.__globals__, {'Action': lambda *a, **kw: kw}), \
                 patch.object(executor, '_move'), self.assertRaisesRegex(RuntimeError, 'right-side grip'):
                executor.execute({'skill': 'align_held_x', 'target': 'current_target'})
            diag = executor.x_alignment_diagnostics
            self.assertGreater(abs(diag['selected_yaw_deg']), 150)
            self.assertLess(diag['grip_x_after_m'], 0)

    def test_alignment_searches_small_center_offsets_before_motion(self):
        class FakeAction:
            def __init__(self, arm, action, target_pose=None):
                self.target_pose = target_pose
        class Robot:
            def get_left_tcp_pose(self): return [0., -.06, 1.]
            left_entity = fake_entity()
            left_arm_joints_name = list("012345")
            def __init__(self): self.targets = []
            def left_plan_path(self, pose, **kwargs):
                self.targets.append(pose)
                return fake_path() if len(self.targets) == 2 else {'status':'Fail'}
        class Task:
            plan_success = True
            robot = Robot()
            box = SimpleNamespace(get_pose=lambda: SimpleNamespace(
                p=np.array([0., 0., 1.]), q=[2 ** -0.5, 2 ** -0.5, 0., 0.]))
            def get_arm_pose(self, arm): return [0.1, 0., 1., 1., 0., 0., 0.]
            left_joint_path = []
            def take_dense_action(self, action):
                self.action = action
                self.box.get_pose = lambda: SimpleNamespace(p=np.array([.02, 0., 1.]),
                    q=[2 ** -.5, 0., 2 ** -.5, 0.])
                self.robot.get_left_tcp_pose = lambda: [.08, 0., 1.]
                return True
        task = Task()
        executor = SkillExecutor(task, 'left')
        with patch.dict(SkillExecutor.execute.__globals__, {'Action': FakeAction}):
            executor.execute({'skill': 'align_held_x', 'target': 'current_target'})
        diagnostics = executor.x_alignment_diagnostics
        self.assertEqual(len(diagnostics['candidates']), 2)
        np.testing.assert_allclose(diagnostics['selected_center_offset_m'], [0.02, 0., 0.], atol=1e-8)
        np.testing.assert_allclose(task.robot.targets[1][:3],
                                   np.asarray(task.robot.targets[0][:3]) + [0.02, 0., 0.])
        np.testing.assert_allclose(task.robot.targets[1][3:], task.robot.targets[0][3:])
        self.assertIs(task.action['left_arm'], task.left_joint_path[0])

    def test_alignment_reports_failure_when_all_offsets_fail(self):
        class Robot:
            def get_left_tcp_pose(self): return [0., -.06, 1.]
            left_entity = fake_entity()
            left_arm_joints_name = list("012345")
            def left_plan_path(self, pose, **kwargs): return {'status': 'Fail'}
        class Task:
            robot = Robot()
            box = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=np.array([0., 0., 1.]),
                                  q=[2 ** -0.5, 2 ** -0.5, 0., 0.]))
            def get_arm_pose(self, arm): return [0.1, 0., 1., 1., 0., 0., 0.]
            def move(self, action): raise AssertionError('must not move after failed searches')
        executor = SkillExecutor(Task(), 'left')
        with self.assertRaises(PlanningFailure):
            executor.execute({'skill': 'align_held_x', 'target': 'current_target'})
        candidates = executor.x_alignment_diagnostics['candidates']
        self.assertEqual(len(candidates), 85)
        self.assertTrue(all(np.linalg.norm(item['center_offset_m']) <= 0.04000001 for item in candidates))
        self.assertTrue(all(item['target_axis_x_angle_deg'] <= 30.0 for item in candidates))
        self.assertTrue(all(item['yaw_deg'] > 0 for item in candidates))

    def test_tabletop_horizontal_grasp_rejects_side_before_motion(self):
        class Task:
            plan_success = True
            box = SimpleNamespace(config={'scale': [0.03, 0.03, 0.1]},
                get_pose=lambda: SimpleNamespace(p=np.array([0., 0., .77]),
                                                  q=[2 ** -0.5, 0., 2 ** -0.5, 0.]))
            table = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0., 0., .74]))
            moved = False
            def grasp_actor(self, *args, **kwargs):
                return ('left', [SimpleNamespace(action='move', target_pose=[0., 0., .77, 1., 0., 0., 0.])])
            def move(self, *args):
                self.moved = True
                return True
        task = Task()
        with patch.object(SkillExecutor, '_search_downward_grasp',
                          side_effect=PlanningFailure('no feasible downward grasp candidate')) as search:
            with self.assertRaisesRegex(PlanningFailure, 'no feasible downward grasp candidate'):
                SkillExecutor(task, 'left').execute({'skill': 'grasp', 'target': 'current_target', 'contact': 'side'})
        search.assert_called_once()
        self.assertFalse(task.moved)

    def test_missing_original_grasp_searches_downward_candidates(self):
        class Task:
            plan_success = True
            box = SimpleNamespace(config={'scale': [0.03, 0.03, 0.1]},
                get_pose=lambda: SimpleNamespace(p=np.array([0., 0., .77]),
                                                  q=[2 ** -0.5, 0., 2 ** -0.5, 0.]))
            table = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0., 0., .74]))
            def grasp_actor(self, *args, **kwargs):
                raise AssertionError('target_pose cannot be None for move action.')
            def move(self, action): self.moved = action; return True
        task = Task()
        q = t3d.quaternions.mat2quat(np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]))
        downward = ('left', [SimpleNamespace(action='move', target_pose=[0., 0., 1., *q])])
        with patch.object(SkillExecutor, '_search_downward_grasp', return_value=downward) as search:
            SkillExecutor(task, 'left').execute({'skill': 'grasp', 'target': 'current_target', 'contact': 'side'})
        search.assert_called_once()
        self.assertEqual(task.moved, downward)

    def test_side_grasp_searches_and_executes_downward_candidate(self):
        class FakeAction:
            def __init__(self, arm, action, target_pose=None, **kwargs):
                self.action, self.target_pose, self.args = action, target_pose, kwargs
        class Joint:
            def __init__(self, name): self.name = name
            def get_name(self): return self.name
        class Entity:
            def get_active_joints(self): return [Joint(f'j{i}') for i in range(6)]
            def get_qpos(self): return np.zeros(6)
        class Robot:
            left_entity = Entity()
            left_arm_joints_name = [f'j{i}' for i in range(6)]
            def __init__(self): self.calls = []
            def create_target_pose_list(self, pre, center, arm):
                q = t3d.quaternions.mat2quat(np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]))
                return [[0., 0., 1., *q]]
            def left_plan_path(self, pose, **kwargs):
                self.calls.append(kwargs)
                return fake_path()
        class Box:
            config = {'scale': [0.03, 0.03, 0.1]}
            def get_pose(self):
                return SimpleNamespace(p=np.array([0., 0., .77]), q=[2 ** -.5, 0., 2 ** -.5, 0.])
            def get_contact_point(self, contact_id, mode):
                return np.eye(4) if mode == 'matrix' else [0., 0., 0., 1., 0., 0., 0.]
        class Task:
            plan_success = True
            box = Box()
            robot = Robot()
            table = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0., 0., .74]))
            moved = None
            def grasp_actor(self, *args, **kwargs):
                return ('left', [SimpleNamespace(action='move', target_pose=[0., 0., .77, 1., 0., 0., 0.])])
            left_joint_path = []
            def take_dense_action(self, controls): return True
            def move(self, action):
                self.moved = action
                return True
        task = Task()
        with patch.dict(SkillExecutor.execute.__globals__, {'Action': FakeAction}):
            executor = SkillExecutor(task, 'left')
            executor.execute({'skill': 'grasp', 'target': 'current_target', 'contact': 'side'})
        self.assertEqual(executor.grasp_search_diagnostics['result'], 'found')
        self.assertEqual(len(task.left_joint_path), 2)
        self.assertEqual(len(task.robot.calls), 2)
        self.assertEqual(task.moved[1][0].action, 'close')
        self.assertIn('constraint_pose', task.robot.calls[1])

    def test_tabletop_horizontal_grasp_allows_top_down(self):
        class Task:
            plan_success = True
            box = SimpleNamespace(config={'scale': [0.03, 0.03, 0.1]},
                get_pose=lambda: SimpleNamespace(p=np.array([0., 0., .77]),
                                                  q=[2 ** -0.5, 0., 2 ** -0.5, 0.]))
            table = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0., 0., .74]))
            moved = False
            def grasp_actor(self, *args, **kwargs):
                q = t3d.quaternions.mat2quat(np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]))
                return ('left', [SimpleNamespace(action='move', target_pose=[0., 0., .77, *q])])
            def move(self, *args):
                self.moved = True
                return True
        task = Task()
        SkillExecutor(task, 'left').execute({'skill': 'grasp', 'target': 'current_target', 'contact': 'side'})
        self.assertTrue(task.moved)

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
        with self.assertRaises(ValueError):
            validate_actions([{'skill': 'pull_toward_camera', 'target': 'current_target'}])

    def test_place_yaw_rotates_both_poses_about_target(self):
        from unittest.mock import Mock
        moves = [SimpleNamespace(action='move', target_pose=[1., 0., z, 1., 0., 0., 0.])
                 for z in (0.8, 0.75)]
        q = np.zeros(1)
        entity = SimpleNamespace(get_qpos=lambda: q.copy(),
            get_active_joints=lambda: [SimpleNamespace(get_name=lambda: 'fr_joint5')])
        plan = Mock()
        task = SimpleNamespace(plan_success=True, box=object(), right_joint_path=[],
            target_box=SimpleNamespace(get_functional_point=lambda *args: SimpleNamespace(p=np.zeros(3))),
            robot=SimpleNamespace(right_entity=entity, right_arm_joints_name=['fr_joint5'], right_plan_path=plan),
            place_actor=Mock(return_value=('right',moves)), back_to_origin=lambda arm: ('left',moves),
            left_move_to_pose=Mock(return_value=dict(status='Success')),
            open_gripper=Mock(return_value='open'), move=Mock(return_value=True))
        def run(controls):
            q[:] = controls['right_arm']['position'][-1]
            return True
        task.take_dense_action = Mock(side_effect=run)
        def path(x):
            return dict(status='Success', position=np.array([[x]]), velocity=np.zeros((1,1)))
        executor = SkillExecutor(task, SimpleNamespace(opposite='right'))
        plan.side_effect = [path(.1),path(.2)]
        executor.execute({'skill': 'place', 'yaw_offset_deg': 90})
        self.assertEqual(plan.call_count, 2)
        for call, z in zip(plan.call_args_list, (0.8, 0.75)):
            pose = call.args[0]
            np.testing.assert_allclose(pose[:3], [0., 1., z], atol=1e-8)
            self.assertAlmostEqual(abs(pose[3]), 2 ** -0.5)
            self.assertAlmostEqual(abs(pose[6]), 2 ** -0.5)
        self.assertAlmostEqual(plan.call_args.kwargs['last_qpos'][0], .1)
        task.place_actor.assert_called_once()
        self.assertEqual(task.place_actor.call_args.kwargs['functional_point_id'], 0)
        fail = dict(status='Fail')
        chosen = [path(.25), path(.3)]
        plan.side_effect = [path(.21),fail,path(1.),path(1.1),*chosen] + [fail]*5
        executor.execute({'skill':'place'})
        self.assertEqual(executor.place_diagnostics['selected_yaw_deg'], -45)
        self.assertIs(task.right_joint_path[-2], chosen[0])
        self.assertIs(task.right_joint_path[-1], chosen[1])
        plan.side_effect = [fail]*8
        with self.assertRaises(PlanningFailure):
            executor.execute({'skill':'place'})
        self.assertEqual(task.take_dense_action.call_count, 4)
        self.assertEqual(task.open_gripper.call_count, 2)
        task.take_dense_action.side_effect = lambda controls: True
        plan.side_effect = [path(.8),path(.9)]
        with self.assertRaisesRegex(RuntimeError, 'tracking error'):
            executor.execute({'skill':'place','yaw_offset_deg':0})
        self.assertEqual(task.open_gripper.call_count, 2)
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
