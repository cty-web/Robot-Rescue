"""CPU tests for in-flight observations and interrupted motion."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_skill_feedback import FakeTask, TransferSteps, controller
from high_level import DeepSeekMonitor
PlanningFailure, SkillExecutor = controller.PlanningFailure, controller.SkillExecutor


class MotionTest(unittest.TestCase):
    def run_motion(self, target='lift', states=('slipping', 'slipping'), every=3,
                   budget=3, fail_lower=False, drop_lower=False):
        calls = []
        task = FakeTask()
        states = iter(states)
        class Executor(TransferSteps):
            def __init__(self, task, arm):
                self.x_alignment_diagnostics = {}
            def execute(self, action):
                name = action['skill']
                calls.append(name)
                for _ in range(10 if name == target and calls.count(name) == 1 else 1):
                    task.scene.step()
                if name == target:
                    calls.append('finished_' + name)
            def finish_handover(self):
                self.handover_transfer_diagnostics = {'phase': 'release'}
                for _ in range(4):
                    task.scene.step()
                self.handover_transfer_diagnostics['phase'] = 'giver_retreat'
                self.execute({'skill': 'handover_transfer'})
            def stop_motion(self):
                calls.append('stop')
            def lower_slipping(self, holder):
                calls.append('lower_' + holder)
                for _ in range(4):
                    task.scene.step()
                if fail_lower:
                    raise PlanningFailure('support unavailable')
            def release_supported(self, holder):
                calls.append('release_' + holder)
                task.scene.step()
            def withdraw_slipping_receiver(self):
                calls.append('withdraw')
                task.scene.step()

        class Monitor:
            def decide(self, frames, stage, action, history):
                result = dict(status='running', actions=[], resume='continue', evidence='test',
                              visible_failure=False)
                if action['type'] == 'skill_in_progress':
                    state = ('dropped' if drop_lower and action['skill'] == 'lower_slipping'
                             else next(states, 'stable'))
                    result.update(slip_state=state, status='uncertain' if state == 'uncertain' else 'running')
                return result

        with tempfile.TemporaryDirectory() as d, patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(d), initial_disturbance=False,
                sample_every=1, continuous=False, slip_every=every, max_recoveries=budget, rotate_after_lift=target=='align_held_x')
            self.assertNotIn('error', result)
            for obs in result['observations']:
                if obs['action']['type'] == 'skill_in_progress':
                    self.assertTrue(all(f.startswith('frame_') for f in obs['frames']))
                    self.assertEqual(len(set(obs['frames'])), 4)
                    self.assertFalse(obs['skill_completed'])
                elif obs['action']['type'] == 'skill_completed':
                    self.assertTrue(obs['frames'][-1].startswith('completed_'))
        return calls, result

    def test_supported_restart_and_no_stale_trajectory(self):
        for name in ('lift', 'align_held_x', 'handover_adjust', 'handover_transfer', 'place'):
            with self.subTest(skill=name):
                calls, result = self.run_motion(name)
                self.assertEqual(result['stop_reason'], 'stages_completed')
                self.assertEqual(result['recoveries'], 1)
                holder = 'right' if name in ('handover_transfer', 'place') else 'left'
                i = calls.index('stop')
                self.assertEqual(calls[i:i+5], ['stop', 'lower_'+holder, 'release_'+holder, 'grasp', 'lift'])
                self.assertEqual(calls.count('finished_'+name), 1)
                interrupted = [x for x in result['skills'] if x['action']['type'] == 'skill_interrupted']
                self.assertEqual([x['action']['skill'] for x in interrupted], [name])

    def test_transfer_keeps_giver_closed(self):
        calls, result = self.run_motion('receiver_closed')
        self.assertEqual(result['stop_reason'], 'stages_completed')
        i = calls.index('stop')
        self.assertEqual(calls[i:i+6], ['stop','withdraw','handover_adjust','receiver_closed',
                                        'finished_receiver_closed','partial_release'])
        self.assertEqual(calls.count('grasp'), 1)

    def test_uncertain_and_stable_reset_confirmation(self):
        for state in ('uncertain', 'stable'):
            calls, result = self.run_motion(states=('slipping', state, 'slipping'))
            self.assertNotIn('stop', calls)
            self.assertEqual([o['slip_count'] for o in result['observations'] if 'slip_count' in o], [1,0,1])
            self.assertEqual(result['stop_reason'], 'stages_completed')
        calls, result = self.run_motion(every=0)
        self.assertFalse(any('slip_count' in o for o in result['observations']))

    def test_drop_preempts_recovery(self):
        for states, lower in [(('dropped',),False), (('slipping','slipping'),True)]:
            calls, result = self.run_motion(states=states, drop_lower=lower)
            self.assertEqual(result['stop_reason'], 'stages_completed')
            self.assertIn('recover_dropped', calls)
            self.assertNotIn('release_left', calls)
            self.assertEqual(result['recoveries'], 2 if lower else 1)

    def test_no_release_on_failure_or_budget(self):
        calls, result = self.run_motion(fail_lower=True)
        self.assertEqual(result['stop_reason'], 'slip_recovery_failed')
        self.assertNotIn('release_left', calls)
        calls, result = self.run_motion(budget=0)
        self.assertEqual(result['stop_reason'], 'recovery_budget_exhausted')
        self.assertEqual(calls[-1], 'stop')

    def test_model_progress_frames_have_correct_roles(self):
        client = Mock()
        client.complete.return_value = (json.dumps(dict(status='running', slip_state='stable',
            evidence='ok', actions=[], resume='continue')), {})
        with tempfile.TemporaryDirectory() as d:
            frame = Path(d) / 'rgb.png'
            frame.write_bytes(b'image')
            DeepSeekMonitor(client=client).decide([frame,frame], 'lift',
                dict(type='skill_in_progress', frame_steps=[50,100]), [])
        content = client.complete.call_args.args[0][1]['content']
        for i in [1,3]:
            self.assertIn('尚未结束', content[i]['text'])
            self.assertNotIn('SKILL COMPLETE', content[i]['text'])

    def test_descent_is_bounded_and_release_rechecks_support(self):
        pose = SimpleNamespace(p=[0, 0, .94], q=[1., 0., 0., 0.])
        task = SimpleNamespace(box=SimpleNamespace(get_pose=lambda: pose, config={'scale':[.03,.03,.10]}),
                               table=SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0,0,.74])),
                               move_by_displacement=lambda holder, z: z)
        executor = SkillExecutor(task, 'left')
        steps = []
        def move(z):
            steps.append(z)
            pose.p[2] += z
        with patch.object(executor, '_finger_contact', return_value=True), \
             patch.object(executor, '_table_support', side_effect=lambda: pose.p[2] <= .84001), \
             patch.object(executor, '_move', side_effect=move):
            executor.lower_slipping('left')
            self.assertTrue(all(-.04 <= z < 0 for z in steps))
            self.assertAlmostEqual(sum(steps), -.1)
            pose.p[2] += .03
            with self.assertRaises(PlanningFailure):
                executor.release_supported('left')

    def test_release_requires_support_and_stop_preserves_gripper(self):
        robot = Mock()
        robot.get_left_arm_real_jointState.return_value = [1.,2.,.1]
        robot.get_right_arm_real_jointState.return_value = [3.,4.,.2]
        task = SimpleNamespace(robot=robot, scene=SimpleNamespace(get_contacts=lambda: []))
        executor = SkillExecutor(task, 'left')
        executor.stop_motion()
        self.assertEqual(robot.set_arm_joints.call_count, 2)
        robot.set_gripper.assert_not_called()
        with self.assertRaises(PlanningFailure):
            executor.release_supported('left')
