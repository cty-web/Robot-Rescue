"""CPU-only checks of skill boundaries and completed-frame feedback."""
import tempfile
import unittest
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

# The controller imports the real robot environment eagerly; replace it here
# so these checks need neither cuRobo initialization nor a GPU.
envs = types.ModuleType('envs')
handover = types.ModuleType('envs.handover_block')
handover.handover_block = object
utils = types.ModuleType('envs.utils')
utils.ArmTag = str
utils.Action = object
with patch.dict(sys.modules, {'envs': envs, 'envs.handover_block': handover, 'envs.utils': utils}):
    import controller


class TransferSteps:
    def retry_adjustment(self, previous, reason):
        return dict(previous)
    def receive_handover(self): self.execute({'skill': 'receiver_closed'})
    def partial_release(self): self.execute({'skill': 'partial_release'})
    def finish_handover(self): self.execute({'skill': 'handover_transfer'})
    def withdraw_receiver(self): self.execute({'skill': 'withdraw_receiver'})


class FakeScene:
    def step(self):
        pass
    def get_contacts(self):
        return []


class FakeTask:
    def __init__(self):
        self.scene = FakeScene()
        self.box = SimpleNamespace(actor=SimpleNamespace(name='box'), get_pose=lambda: SimpleNamespace(p=[-0.1, 0, 0]))
        self.robot = SimpleNamespace(gripper_name=['finger'])
        self.cameras = SimpleNamespace(update_picture=lambda: None,
            get_rgb=lambda: {'head_camera': {'rgb': np.full((60, 320, 3), 128, dtype=np.uint8)}},
            get_observer_rgb=lambda: np.full((60, 320, 3), 200, dtype=np.uint8))

    def _update_render(self):
        pass

    def check_success(self):
        return False

    def close_env(self):
        pass


class FeedbackTest(unittest.TestCase):
    def run_failure_case(self, failed, initial=None, hook=False, anomaly=None, budget=3, drop=None, method='M', direct=False, flat_right=False, pull=False):
        calls=[]
        class Executor(TransferSteps):
            def __init__(self,task,arm):
                self.task=task
                self.small_end_alignment=[]
                self.retreat_diagnostics = {}
                self.hook_diagnostics={}
            def hook_available(self):
                return hook
            def execute(self,action):
                name=action['skill']
                calls.append(name)
                self.direct_right = direct and name == 'recover_dropped'
                if name == 'recover_dropped' and flat_right:
                    self.drop_arm = 'right'
                    self.drop_pull = pull
                self.task.scene.step()
                if hook and name == 'small_end_grasp' and calls.count(name) == 1:
                    raise controller.NoSmallEndPath('no path')
                if name in failed:
                    raise controller.PlanningFailure('mock failure')
        class Monitor:
            def decide(self, frames,stage,action,history):
                if drop and action.get('skill') == drop and 'recover_dropped' not in calls:
                    return dict(status='recover', failure_reason='dropped', actions=[], resume='next_stage',
                                evidence='fell to table', visible_failure=True)
                if anomaly and action.get('handover_checkpoint') == anomaly and calls.count(anomaly) == 1:
                    return dict(status='recover', actions=[], resume='continue', evidence='visible slip', failure_reason='giver_slip')
                if initial and action['type']=='initial_observation':
                    return dict(status='recover',actions=initial,resume='retry_stage',evidence='')
                return dict(status='uncertain',actions=[],resume='continue',evidence='',visible_failure=False)
        with tempfile.TemporaryDirectory() as d, patch.object(controller,'setup',return_value=FakeTask()), \
             patch.object(controller,'SkillExecutor',Executor), patch.object(controller.FrameScene,'capture_video',lambda s:None):
            r=controller.run_episode(3,Monitor(),Path(d),initial_disturbance=False, continuous=False,frame_count=3,
                                     sample_every=1,max_recoveries=budget,method=method)
        if method == 'B2':
            self.assertEqual([o['action']['skill'] for o in r['observations']],calls)
            self.assertEqual([o['frames'] for o in r['observations']],
                             [skill['frames'][-1:] for skill in r['skills']])
        return calls,r['stop_reason']

    def run_compound_case(self, name, trigger=None, fail=None, interrupt=None, budget=1,
                          rotate=False, hook=True):
        calls = []
        class Executor(TransferSteps):
            def __init__(self, task, arm):
                self.task = task
                self.small_end_alignment = []
                self.x_alignment_diagnostics = {}
                self.hook_diagnostics = {}
                self.retreat_diagnostics = {}
            def hook_available(self):
                return hook
            def execute(self, action):
                skill = action['skill']
                calls.append(skill)
                self.task.scene.step()
                if skill == trigger and calls.count(skill) == 1:
                    raise controller.PlanningFailure('no plan')
                if skill == fail:
                    raise RuntimeError('interrupted')

        class Monitor:
            def decide(self, frames, stage, action, history):
                skill = action.get('skill')
                status, actions = 'running', []
                if skill == trigger and (not trigger or calls.count(trigger) == 1):
                    status, actions = 'recover', [dict(skill=name, pull_distance_m=.12)]
                elif interrupt and skill == interrupt:
                    status = 'failed'
                return dict(status=status, actions=actions, evidence='test', resume='continue', visible_failure=False)

        with tempfile.TemporaryDirectory() as d, patch.object(controller, 'setup', return_value=FakeTask()), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(d), initial_disturbance=False, continuous=False,
                max_recoveries=budget, sample_every=1, lift_distance_m=.13, grasp_contact='nearest',
                rotate_before_lift=rotate)
        return calls, result

    def test_compound_grasp_and_hook_resume_after_one_probe(self):
        for name, trigger in [('recover_grasp_unreachable', 'grasp'), ('recover_far_object', None)]:
            with self.subTest(name=name):
                calls, result = self.run_compound_case(name, trigger)
                self.assertEqual(result['stop_reason'], 'stages_completed', result.get('error'))
                self.assertEqual(result['recoveries'], 1)
                self.assertEqual(calls[:7], [trigger or 'single_finger_hook', 'small_end_grasp',
                    'pull_toward_camera', 'retreat_gripper', 'grasp', 'lift', 'handover_adjust'])
                observed = [o['action']['skill'] for o in result['observations']
                            if o['action'].get('compound_recovery') == name]
                self.assertEqual(observed, ([] if trigger else ['single_finger_hook']) +
                                 ['small_end_grasp', 'pull_toward_camera', 'retreat_gripper', 'lift'])
                entry = result['compound_recoveries'][0]
                self.assertTrue(entry['completed'])
                self.assertEqual(entry['steps'][-1]['contact'], 'nearest')
                self.assertEqual(entry['steps'][-3]['distance_m'], .12)

    def test_compound_lift_keeps_distance_and_stage_order(self):
        for rotate in (True, False):
            calls, result = self.run_compound_case('recover_lift_unreachable', 'lift', rotate=rotate)
            self.assertEqual(result['stop_reason'], 'stages_completed', result.get('error'))
            self.assertEqual(calls[:calls.index('handover_adjust')], ['grasp'] +
                             (['align_held_x'] if rotate else []) +
                             ['lift', 'check_grasp', 'pull_toward_camera', 'lift'])
            self.assertEqual(result['compound_recoveries'][0]['steps'][-1]['distance_m'], .13)
            self.assertEqual(result['recoveries'], 1)

    def test_compound_prerequisites_and_interruptions(self):
        calls, result = self.run_compound_case('recover_far_object', hook=False)
        self.assertEqual((calls, result['stop_reason']), ([], 'hook_recovery_unavailable'))
        calls, result = self.run_compound_case('recover_grasp_unreachable', fail='retreat_gripper')
        self.assertEqual(calls[-1], 'retreat_gripper')
        self.assertFalse(result['compound_recoveries'][0]['completed'])
        calls, result = self.run_compound_case('recover_far_object', interrupt='single_finger_hook')
        self.assertEqual(calls, ['single_finger_hook'])
        calls, result = self.run_compound_case('recover_lift_unreachable', 'lift', fail='check_grasp')
        self.assertEqual(calls[-1], 'check_grasp')
        calls, result = self.run_compound_case('recover_grasp_unreachable', budget=0)
        self.assertEqual((calls, result['stop_reason']), ([], 'recovery_budget_exhausted'))

    def test_drop_interrupts_compound_and_discards_remaining_steps(self):
        calls, stop = self.run_failure_case([], [dict(skill='recover_grasp_unreachable')],
                                            drop='small_end_grasp', budget=2)
        self.assertEqual(stop, 'stages_completed')
        self.assertEqual(calls[:4], ['small_end_grasp', 'recover_dropped', 'grasp', 'lift'])
        self.assertNotIn('pull_toward_camera', calls)
        self.assertNotIn('retreat_gripper', calls)

    def test_compound_hook_fallback_is_observed_once(self):
        calls, stop = self.run_failure_case([], [dict(skill='recover_grasp_unreachable')], hook=True)
        self.assertEqual(stop, 'stages_completed')
        self.assertEqual(calls[:6], ['small_end_grasp', 'single_finger_hook', 'small_end_grasp',
                                     'pull_toward_camera', 'retreat_gripper', 'grasp'])

    def test_verified_right_recovery_skips_left_grasp_and_transfer(self):
        for method in ('B2', 'M'):
            for drop in ('lift', 'handover_adjust', 'partial_release', 'place'):
                calls, stop = self.run_failure_case([], drop=drop, method=method, direct=True)
                self.assertEqual(stop, 'stages_completed')
                self.assertEqual(calls[calls.index('recover_dropped'):], ['recover_dropped','place'])

    def test_right_drop_route_and_pull_skip_transfer(self):
        for method in ('B2', 'M'):
            for pull in (True, False):
                calls, stop = self.run_failure_case([], method=method, drop='lift', flat_right=True, pull=pull)
                self.assertEqual(stop, 'stages_completed')
                prefix = ['prepare_right_regrasp', 'small_end_grasp', 'check_grasp',
                          'pull_toward_camera', 'retreat_gripper'] if pull else []
                self.assertEqual(calls[calls.index('recover_dropped') + 1:],
                    prefix + ['grasp', 'lift', 'align_held_x', 'right_upright', 'place'])

    def test_right_upright_failure_blocks_place(self):
        calls, stop = self.run_failure_case(['right_upright'], drop='lift', flat_right=True)
        self.assertEqual(stop, 'right_upright_failed')
        self.assertNotIn('place', calls)

    def test_global_drop_discards_stale_stage(self):
        for drop in ('lift', 'handover_adjust', 'receiver_closed', 'partial_release',
                     'handover_transfer', 'place'):
            with self.subTest(drop=drop):
                calls, stop = self.run_failure_case([], drop=drop)
                self.assertEqual(stop, 'stages_completed')
                self.assertEqual(calls[calls.index('recover_dropped') + 1:],
                                 ['grasp', 'lift', 'handover_adjust', 'receiver_closed',
                                  'partial_release', 'handover_transfer', 'wait', 'place'])

    def test_global_drop_cannot_skip_failed_recovery_or_budget(self):
        calls, stop = self.run_failure_case(['recover_dropped'], drop='partial_release')
        self.assertEqual(stop, 'recover_dropped_failed')
        self.assertEqual(calls[-1], 'recover_dropped')
        calls, stop = self.run_failure_case([], drop='receiver_closed', budget=0)
        self.assertEqual(stop, 'recovery_budget_exhausted')
        self.assertEqual(calls[-1], 'receiver_closed')

    def test_b2_detects_drop_before_automatic_followup_and_observes_recovery(self):
        for drop in ('grasp','handover_transfer'):
            calls,stop = self.run_failure_case([],drop=drop,method='B2')
            self.assertEqual(stop,'stages_completed')
            self.assertEqual(calls[calls.index(drop)+1:calls.index(drop)+3],['recover_dropped','grasp'])

    def test_receiver_retries_before_giver_opens(self):
        calls, stop = self.run_failure_case([], anomaly='receiver_closed')
        self.assertEqual(stop, 'stages_completed')
        self.assertEqual(calls[3:], ['receiver_closed', 'withdraw_receiver', 'handover_adjust',
                                    'receiver_closed', 'partial_release', 'handover_transfer', 'wait', 'place'])

    def test_receiver_failure_does_not_release_giver(self):
        for failed, budget, expected in [
                ([], 0, 'recovery_budget_exhausted'),
                (['withdraw_receiver'], 1, 'withdraw_receiver_failed'),
                (['receiver_closed'], 1, 'receiver_closed_failed')]:
            with self.subTest(expected=expected):
                calls, stop = self.run_failure_case(failed, anomaly='receiver_closed', budget=budget)
                self.assertEqual(stop, expected)
                self.assertNotIn('partial_release', calls)
                self.assertNotIn('handover_transfer', calls)

    def test_partial_release_anomaly_blocks_full_release(self):
        calls, stop = self.run_failure_case([], anomaly='partial_release')
        self.assertEqual(stop, 'partial_release_anomaly')
        self.assertEqual(calls[-1], 'partial_release')

    def test_automatic_hook_retries_before_running_pull(self):
        calls,stop=self.run_failure_case([], [
            dict(skill='small_end_grasp',target='current_target'),
            dict(skill='pull_toward_camera',target='current_target',distance_m=.15)],hook=True)
        self.assertEqual(calls[:5], ['small_end_grasp','single_finger_hook','small_end_grasp',
                                    'pull_toward_camera','grasp'])
        self.assertEqual(stop, 'stages_completed')

    def test_failed_prerequisites_block_uncertain_advance(self):
        self.assertEqual(self.run_failure_case(['grasp']),(['grasp'],'grasp_failed'))
        self.assertEqual(self.run_failure_case(['lift','check_grasp']),
                         (['grasp','lift','check_grasp'],'lift_failed'))
        self.assertEqual(self.run_failure_case(['lift']),
                         (['grasp','lift','check_grasp','pull_toward_camera','lift'],'lift_failed'))
        self.assertEqual(self.run_failure_case(['small_end_grasp'],[
            dict(skill='small_end_grasp',target='current_target'),
            dict(skill='pull_toward_camera',target='current_target',distance_m=.15)]),
            (['small_end_grasp'],'small_end_grasp_failed'))

    def test_scene_a_supplies_actual_axis_angle_after_lift(self):
        task = FakeTask()
        task.box.get_pose = lambda: SimpleNamespace(p=[-0.1, 0, 0],
            q=[2 ** -0.5, 0, 2 ** -0.5, 0])
        observed = []

        class Executor(TransferSteps):
            def __init__(self, task, arm):
                self.task = task
            def execute(self, action):
                self.task.scene.step()

        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                observed.append(action)
                return {'status': 'running', 'evidence': '', 'actions': [],
                        'resume': 'continue', 'visible_failure': False}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1, scene_a=True)
        self.assertEqual(result['stop_reason'], 'stages_completed', result.get('error'))
        lift = next(action for action in observed if action.get('skill') == 'lift')
        self.assertEqual(lift['holding_arm'], 'left')
        self.assertAlmostEqual(lift['block_axis_x_angle_deg'], 0., places=4)

    def run_case(self, fail=False, method='M'):
        events = []

        class Executor(TransferSteps):
            def __init__(self, task, arm):
                self.task = task

            def execute(self, action):
                events.append(('start', action['skill']))
                for _ in range(3):
                    self.task.scene.step()
                    events.append(('step', action['skill']))
                if fail:
                    raise RuntimeError('motion stopped')
                events.append(('returned', action['skill']))

        class Monitor:
            last_usage = {}

            def decide(self, frames, stage, action, history):
                self_test.assertTrue(all(set(h) == {'action','stage'} for h in history))
                if method == 'B2':
                    self_test.assertEqual(len(frames),1)
                    self_test.assertEqual(history,[])
                events.append(('observe', action['type']))
                if action['type'] == 'skill_completed':
                    self_frame = Image.open(frames[-1]).convert('RGB')
                    self_test.assertTrue(frames[-1].name.startswith('completed_'))
                    self_test.assertEqual(self_frame.size, (320, 60))
                    self_test.assertEqual(self_frame.getpixel((10, 30)), (128, 128, 128))
                    self_test.assertEqual(self_frame.getpixel((0, 59)), (0, 0, 0))
                    self_test.assertTrue(any(self_frame.getpixel((x, y)) != (0, 0, 0)
                                             for x in range(160) for y in range(40, 60)))
                    self_test.assertEqual(events[-2], ('returned', action['skill']))
                    return {'status': 'uncertain', 'evidence': '',
                            'actions': [{'skill': 'wait'}], 'resume': 'continue',
                            'visible_failure': False}
                if action['type'] == 'skill_failed':
                    self_test.assertTrue(frames[-1].name.startswith('failed_'))
                    self_test.assertIn('motion stopped', action['error'])
                    return {'status': 'failed', 'evidence': 'motion stopped',
                            'actions': [], 'resume': 'continue'}
                return {'status': 'running', 'evidence': '', 'actions': [], 'resume': 'continue'}

        self_test = self
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=FakeTask()), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1, method=method)
            completed = list((Path(directory) / 'seed_1').glob('completed_*.png'))
        return result, events, completed

    def test_b2_one_request_per_skill_including_grasp_transfer_and_wait(self):
        for fail in (False, True):
            b, events, _ = self.run_case(fail, 'B2')
            m, other, _ = self.run_case(fail, 'M')
            self.assertNotIn(('observe','initial_observation'),events)
            self.assertIn(('observe','initial_observation'),other)
            self.assertEqual(b['physics_steps'], m['physics_steps'])
            self.assertEqual(b['skills'], m['skills'])
            self.assertEqual(b['stages'], m['stages'])
            self.assertEqual(b['slip_every'], 0)
            self.assertEqual(len(b['observations']),len(b['skills']))
            for single, skill in zip(b['observations'],b['skills']):
                self.assertEqual(single['physics_step'],skill['physics_step'])
                self.assertEqual(single['action']['skill'],skill['action']['skill'])
                self.assertEqual(single['frames'],skill['frames'][-1:])
            self.assertEqual(b['stop_reason'],'task_failed' if fail else 'stages_completed',b.get('error'))

    def test_only_after_return_and_uncertain_continues(self):
        result, events, completed = self.run_case()
        self.assertEqual(result['stop_reason'], 'stages_completed', result.get('error'))
        self.assertEqual(result['recoveries'], 0)
        self.assertEqual(len(completed), 8)
        self.assertEqual(sum(e[0] == 'observe' for e in events), 7)
        final = result['observations'][-1]
        self.assertEqual(final['action']['skill'], 'place')
        self.assertTrue(final['action']['final_action'])
        self.assertEqual(final['decision']['status'], 'success')
        self.assertEqual(final['decision']['actions'], [])
        # The independent evaluator can disagree with a visual default.
        self.assertFalse(result['task_success'])
        self.assertNotIn(('observe', 'grasp'), events)

    def test_exception_does_not_report_skill_complete(self):
        result, events, completed = self.run_case(fail=True)
        self.assertEqual(result['stop_reason'], 'task_failed')
        self.assertEqual([e for e in events if e[0] == 'observe'],
                         [('observe', 'initial_observation'), ('observe', 'skill_failed')])
        self.assertEqual(completed, [])

    def test_failed_skill_can_be_replanned(self):
        task = FakeTask()
        task.plan_success = True
        calls = []

        class Executor(TransferSteps):
            def __init__(self, task, arm):
                self.task = task

            def execute(self, action):
                calls.append((action['skill'], self.task.plan_success))
                self.task.scene.step()
                if len(calls) == 1:
                    self.task.plan_success = False
                    raise RuntimeError('plan failed')

        class Monitor:
            last_usage = {}

            def decide(self, frames, stage, action, history):
                if action['type'] == 'skill_failed':
                    self_test.assertIn('plan failed', action['error'])
                    self_test.assertTrue(frames[-1].name.startswith('failed_'))
                    return {'status': 'recover', 'evidence': '',
                            'actions': [{'skill': 'wait'}], 'resume': 'next_stage'}
                return {'status': 'running', 'evidence': '', 'actions': [], 'resume': 'continue',
                        'visible_failure': False}

        self_test = self
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1)
        self.assertEqual(result['stop_reason'], 'stages_completed')
        self.assertEqual(calls[1], ('wait', True))
        self.assertTrue(any(o['action']['type'] == 'skill_failed' for o in result['observations']))

    def test_grasp_then_one_lift_before_observing(self):
        task, calls, decisions = FakeTask(), [], []

        class Executor(TransferSteps):
            def __init__(self, task, arm): self.task = task
            def execute(self, action):
                calls.append(action['skill'])
                self.task.scene.step()

        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                decisions.append(action)
                actions = ([{'skill': 'grasp', 'target': 'current_target'},
                            {'skill': 'lift', 'target': 'current_target'}]
                           if action['type'] == 'initial_observation' else [])
                return {'status': 'running', 'evidence': '', 'actions': actions, 'resume': 'continue',
                        'visible_failure': False}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1)
        self.assertEqual(result['stop_reason'], 'stages_completed')
        self.assertEqual(calls, ['grasp', 'lift', 'handover_adjust', 'receiver_closed', 'partial_release', 'handover_transfer', 'wait', 'place'])
        self.assertEqual([d.get('skill') for d in decisions],
                         [None, 'lift', 'handover_adjust', 'receiver_closed', 'partial_release', 'handover_transfer', 'place'])
        self.assertEqual([d['type'] for d in decisions],
                         ['initial_observation', 'skill_completed', 'skill_completed',
                          'skill_completed', 'skill_completed', 'post_handover_observation', 'skill_completed'])
        self.assertTrue(decisions[1]['grasp_probe'])
        self.assertTrue(decisions[2]['verticality_verified'])
        self.assertNotIn('vertical_angle_deg', decisions[2])
        self.assertNotIn('axis_after', decisions[2])

    def test_configured_lift_distance_applies_to_grasp_probe(self):
        task, calls = FakeTask(), []
        class Executor(TransferSteps):
            def __init__(self, task, arm): self.task = task
            def execute(self, action): calls.append(action.copy()); self.task.scene.step()
        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                return {'status': 'running', 'evidence': '', 'actions': [], 'resume': 'continue',
                        'visible_failure': False}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1, lift_distance_m=0.2)
        self.assertEqual(result['stop_reason'], 'stages_completed')
        self.assertEqual([a['distance_m'] for a in calls if a['skill'] == 'lift'], [0.2])

    def test_rotation_before_lift_experiment_obeys_requested_order(self):
        task, calls = FakeTask(), []
        class Executor(TransferSteps):
            def __init__(self, task, arm): self.task, self.x_alignment_diagnostics = task, {}
            def execute(self, action): calls.append(action.copy()); self.task.scene.step()
        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                return {'status': 'running', 'evidence': '', 'actions': [], 'resume': 'continue'}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1, lift_distance_m=0.15,
                                            rotate_before_lift=True, end_after_adjust=True)
        self.assertEqual(result['stop_reason'], 'stages_completed')
        self.assertEqual([a['skill'] for a in calls], ['grasp', 'align_held_x', 'lift', 'handover_adjust'])
        self.assertEqual(calls[2]['distance_m'], 0.15)

    def test_nearest_grasp_probe_ends_after_lift(self):
        task, calls = FakeTask(), []
        class Executor(TransferSteps):
            def __init__(self, task, arm): self.task, self.grasp_search_diagnostics = task, {}
            def execute(self, action): calls.append(action.copy()); self.task.scene.step()
        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                return {'status': 'running', 'evidence': '', 'actions': [], 'resume': 'continue'}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1, lift_distance_m=.1,
                                            grasp_contact='nearest', end_after_lift=True)
        self.assertEqual(result['stop_reason'], 'stages_completed')
        self.assertEqual([a['skill'] for a in calls], ['grasp', 'lift'])
        self.assertEqual(calls[0]['contact'], 'nearest')

    def test_nearest_grasp_lift_rotate_and_adjust_without_transfer(self):
        task, calls = FakeTask(), []
        class Executor(TransferSteps):
            def __init__(self, task, arm):
                self.task, self.grasp_search_diagnostics, self.x_alignment_diagnostics = task, {}, {}
            def execute(self, action): calls.append(action.copy()); self.task.scene.step()
        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                return {'status': 'running', 'evidence': '', 'actions': [], 'resume': 'continue'}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1, lift_distance_m=.1,
                                            grasp_contact='nearest', rotate_after_lift=True,
                                            end_after_adjust=True)
        self.assertEqual(result['stop_reason'], 'stages_completed')
        self.assertEqual([a['skill'] for a in calls], ['grasp', 'lift', 'align_held_x', 'handover_adjust'])
        self.assertEqual(calls[0]['contact'], 'nearest')

    def test_failed_adjustment_cannot_advance_when_monitor_is_uncertain(self):
        task, calls = FakeTask(), []
        class Executor(TransferSteps):
            def __init__(self, task, arm): self.task = task
            def execute(self, action):
                calls.append(action['skill'])
                self.task.scene.step()
                if action['skill'] == 'handover_adjust':
                    raise RuntimeError('verticality outside tolerance')
        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                return {'status': 'uncertain', 'evidence': '', 'actions': [], 'resume': 'continue'}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=task), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1)
        self.assertEqual(result['stop_reason'], 'handover_adjust_failed')
        self.assertNotIn('handover_transfer', calls)
        self.assertFalse(result['observations'][-1]['action']['verticality_verified'])

    def test_final_policy_requires_actual_no_failure_verdict(self):
        final = {'type': 'skill_completed', 'final_action': True}
        no_failure = {'status': 'uncertain', 'evidence': 'occluded', 'actions': [], 'visible_failure': False}
        self.assertEqual(controller.apply_final_action_policy(final, no_failure)['status'], 'success')
        with self.assertRaises(ValueError):
            controller.apply_final_action_policy(final, {'status': 'uncertain', 'actions': []})
        clear_failure = {'status': 'success', 'actions': [], 'visible_failure': True}
        self.assertEqual(controller.apply_final_action_policy(final, clear_failure)['status'], 'failed')
        recover = {'status': 'recover', 'actions': [{'skill': 'wait'}], 'visible_failure': True}
        self.assertEqual(controller.apply_final_action_policy(final, recover)['status'], 'recover')
        intermediate = {'type': 'skill_completed', 'skill': 'place', 'final_action': False}
        self.assertIs(controller.apply_final_action_policy(intermediate, no_failure), no_failure)
        failed = {'type': 'skill_failed', 'final_action': True}
        self.assertIs(controller.apply_final_action_policy(failed, no_failure), no_failure)
        bad_success = {'status': 'success', 'actions': [], 'visible_failure': False}
        self.assertEqual(controller.apply_final_action_policy(failed, bad_success)['status'], 'failed')

    def test_failed_final_execution_does_not_advance_as_success(self):
        class Executor(TransferSteps):
            def __init__(self, task, arm): self.task = task
            def execute(self, action):
                self.task.scene.step()
                if action['skill'] == 'place':
                    raise RuntimeError('place failed')

        class Monitor:
            last_usage = {}
            def decide(self, frames, stage, action, history):
                return {'status': 'uncertain' if action['type'] == 'skill_failed' else 'running',
                        'evidence': 'execution failed' if action['type'] == 'skill_failed' else '',
                        'actions': [], 'resume': 'continue', 'visible_failure': False}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller, 'setup', return_value=FakeTask()), \
             patch.object(controller, 'SkillExecutor', Executor), \
             patch.object(controller.FrameScene, 'capture_video', lambda self: None):
            result = controller.run_episode(1, Monitor(), Path(directory), initial_disturbance=False, continuous=False,
                                            frame_count=3, sample_every=1)
        self.assertEqual(result['stop_reason'], 'final_skill_failed')
        self.assertEqual(result['observations'][-1]['action']['type'], 'skill_failed')
        self.assertEqual(result['observations'][-1]['decision']['status'], 'uncertain')


if __name__ == '__main__':
    unittest.main()
