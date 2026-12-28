"""Continuous monitoring is independent of the recovery skills and slip branch."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_skill_feedback import FakeTask, TransferSteps, controller
from observation_policy import confirmed_failure, PeriodicRGB, model_frames


class ContinuousTests(unittest.TestCase):
    def test_default_clock_excludes_nonperiodic_images(self):
        clock = PeriodicRGB()
        for step in range(801):
            clock.add(step, step)
            if clock.due(step):
                window = clock.take(step)
                self.assertEqual(model_frames(window, 'M'), list(range(step-300, step+1, 100)))
                self.assertEqual(model_frames(window, 'B2'), [step])
                self.assertFalse(clock.due(step))
        self.assertEqual(clock.last_check, 800)

    def simulate(self, method, interrupt=None, limit=100):
        task = FakeTask()
        calls = []
        class Executor(TransferSteps):
            def __init__(self, task, arm):
                pass
            def execute(self, action):
                name = action['skill']
                calls.append(name)
                for _ in range(14 if name == 'lift' else 4):
                    task.scene.step()
                calls.append('end_' + name)
            def stop_motion(self):
                calls.append('stop')

        class Monitor:
            def decide(self, frames, stage, action, history):
                assert not any(item['action']['type']=='execution_check' for item in history)
                answer = dict(status='running',evidence='test',actions=[],resume='continue')
                if action['type'] == 'execution_check':
                    if (interrupt and action['skill']=='lift' and calls.count('lift')==1
                            and action['physics_step'] == 16):
                        answer.update(status='recover',visible_failure=True,failure_reason=interrupt)
                    else:
                        answer.update(status='uncertain',visible_failure=True,actions=[dict(skill='open_gripper')])
                elif action['type']=='skill_failed' and interrupt != 'dropped':
                    answer.update(status='recover',actions=[dict(skill='lift',target='current_target')])
                return answer
        with tempfile.TemporaryDirectory() as folder, patch.object(controller,'setup',return_value=task), \
             patch.object(controller,'SkillExecutor',Executor), \
             patch.object(controller.FrameScene,'capture_video',lambda self:None):
            result=controller.run_episode(1,Monitor(),Path(folder),initial_disturbance=False,
                sample_every=2,frame_count=4,method=method,continuous=True,end_after_lift=True,max_model_calls=limit)
        return result,calls

    def test_paired_full_window_and_no_duplicate_endpoint(self):
        b, bc = self.simulate('B2')
        m, mc = self.simulate('M')
        self.assertEqual(bc,mc)
        self.assertEqual(mc,['grasp','end_grasp','lift','end_lift'])
        self.assertEqual(m['stop_reason'],'stages_completed')
        self.assertEqual(m['physics_steps'],b['physics_steps'])
        for run, width in ((b, 1), (m, 4)):
            self.assertTrue(run['continuous'])
            self.assertEqual([x['physics_step'] for x in run['observations']], [8, 16, 24])
            steps = {f['image']: f['physics_step'] for f in run['frames']}
            for x in run['observations']:
                tick = x['physics_step']
                self.assertEqual([steps[f] for f in x['frames']],
                                 list(range(tick-6, tick+1, 2))[-width:])
        for single, multi in zip(b['observations'], m['observations']):
            self.assertEqual(single['frames'], multi['frames'][-1:])

    def test_both_interrupt_and_recover_without_repeating_a_tick(self):
        for method in ('B2', 'M'):
            for reason in ('missed', 'dropped'):
                r, calls = self.simulate(method, reason)
                self.assertEqual(r['stop_reason'], 'stages_completed', r.get('error'))
                self.assertEqual(r['recoveries'], 1)
                self.assertEqual(calls.count('end_lift'), 1)
                self.assertEqual(calls[calls.index('stop')+1],
                                 'recover_dropped' if reason == 'dropped' else 'lift')
                ticks = [x['physics_step'] for x in r['observations']]
                self.assertEqual(ticks, list(range(8, ticks[-1]+1, 8)))
                self.assertTrue(r['observations'][1]['intervene'])

    def test_budget_and_ambiguous_status(self):
        result,calls=self.simulate('M',limit=2)
        self.assertEqual(result['stop_reason'],'model_budget_exhausted')
        self.assertEqual(len(result['observations']), 2)
        for item in (dict(status='recover',visible_failure=False,evidence='x'),
                     dict(status='recover',visible_failure=True,evidence=' '),
                     dict(status='uncertain',visible_failure=True,evidence='x')):
            self.assertFalse(confirmed_failure(item))
