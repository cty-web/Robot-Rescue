"""No-GPU protocol and execution-boundary tests."""
import json
import tempfile
import unittest
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image

import multiseed_visual_monitor as m


class Arm(str):
    @property
    def opposite(self): return Arm('right') if self == 'left' else Arm('left')


class Action:
    def __init__(self, arm, kind):
        self.arm_tag, self.action = Arm(arm), kind
        self.target_gripper_pos = 1.0


class Robot:
    def left_plan_path(self, *a, **k): return {}
    def right_plan_path(self, *a, **k): return {}
    def left_plan_multi_path(self, *a, **k): return {}
    def right_plan_multi_path(self, *a, **k): return {}


class Task:
    def __init__(self):
        self.robot, self.scene, self.plan_success = Robot(), object(), True
        self.moves = []
    def move(self, first, second=None, save_freq=-1):
        self.moves.append((first, second))
        self.scene.step()
        return True
    def get_obs(self):
        return {'observation':{'head_camera':{'rgb':np.zeros((4, 4, 3), dtype=np.uint8)},
                               'left_camera':{'rgb':np.full((4,4,3),127,dtype=np.uint8)},
                               'right_camera':{'rgb':np.full((4,4,3),255,dtype=np.uint8)}},
                'qpos':'SECRET_NOT_FOR_MODEL'}
    def check_success(self): return False
    def close_env(self): pass
    def open_gripper(self, arm): return (arm,[Action(arm,'gripper')])


class Scene:
    def __init__(self, scene, task, path):
        self.scene, self.steps, self.budget = scene, 0, None
    def step(self):
        if self.steps >= self.budget: raise m.BudgetExceeded()
        self.steps += 1
    def capture(self): pass
    def close_video(self): pass


class Tests(unittest.TestCase):
    def setUp(self):
        m.expert = SimpleNamespace(STAGES=[])
        m.validation = SimpleNamespace(setup=None, get_actor_arm=None)
    def test_strict_json_and_action_validation(self):
        ok = {'status':'failed','evidence':'object left behind',
              'actions':[{'skill':'open_gripper'}], 'resume':'continue'}
        self.assertEqual(m.parse_decision(json.dumps(ok)), ok)
        for invalid in [{**ok, 'actions':[{'skill':'arbitrary_code'}]},
                        {**ok, 'private_pose':[1,2,3]},
                        {**ok, 'status':'success'}]:
            with self.assertRaises(ValueError): m.parse_decision(json.dumps(invalid))

    def test_each_atomic_action_is_observed_and_truth_not_passed(self):
        task, requests = Task(), []
        def stages(t, left, right):
            t.move((left, [Action('left','move'),Action('left','gripper')]))
        def model(image, stage, action, history, resume_check, camera):
            requests.append((image.name,stage,action,history,resume_check))
            return {'status':'success','evidence':'visible','actions':[], 'resume':'continue'}, {'total_tokens':7}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stages) for name in m.STAGES]):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'stages_completed')
        self.assertEqual(len(task.moves),8)
        self.assertEqual(len(requests),8)
        self.assertEqual(result['physics_steps'],8)
        self.assertNotIn('SECRET_NOT_FOR_MODEL',repr(requests))

    def test_uncertainty_stops_before_next_action(self):
        task, calls = Task(), []
        def stage(t, left, right):
            t.move((left,[Action('left','move'),Action('left','move')]))
        def model(*args):
            calls.append(args)
            return {'status':'uncertain','evidence':'occluded','actions':[], 'resume':'stop'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'uncertain_model_stop')
        self.assertEqual(len(task.moves),1)
        self.assertEqual(len(calls),1)

    def test_requested_camera_is_fixed_and_only_rgb_is_passed(self):
        task, received = Task(), []
        def stage(t, left, right): t.move((left,[Action('left','move')]))
        def model(image, stage_name, action, history, resume_check, camera):
            received.append((camera, Image.open(image).getpixel((0,0))))
            return {'status':'success','evidence':'visible','actions':[], 'resume':'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]):
            result = m.run(40, model, camera='left_camera')
        self.assertEqual(received, [('left_camera',(127,127,127))]*4)
        self.assertEqual(result['camera'],'left_camera')
        self.assertTrue(all(o['camera']=='left_camera' for o in result['observations']))

    def test_uncertain_continue_records_unknown_without_repeating_frame(self):
        task, calls = Task(), []
        def stage(t, left, right): t.move((left,[Action('left','move')]))
        def model(image, stage_name, action, history, resume_check, camera):
            calls.append((image.name,list(history)))
            return {'status':'uncertain' if len(calls)==1 else 'success',
                    'evidence':'not visible','actions':[], 'resume':'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'stages_completed')
        self.assertEqual(len(calls),4)
        self.assertEqual(calls[1][1][0]['monitor_status'],'uncertain')
        self.assertEqual(result['observations'][0]['decision']['status'],'uncertain')

    def test_uncertain_initial_close_can_probe_lift_but_not_handover(self):
        task = Task()
        def grasp(t, left, right):
            close=Action('left','gripper'); close.target_gripper_pos=0.0
            t.move((left,[close]))
        def other(t, left, right): t.move((left,[Action('left','move')]))
        def model(*args):
            return {'status':'uncertain','evidence':'occluded','actions':[], 'resume':'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[('grasp',grasp)]+[(name,other) for name in m.STAGES[1:]]):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'uncertain_dependent_action')
        self.assertEqual(len(task.moves),2)
        self.assertEqual([item['stage'] for item in result['observations']],['grasp','lift'])
        self.assertEqual(result['observations'][0]['decision']['status'],'uncertain')
        self.assertIn('视觉探测', result['observations'][1]['action']['intent'])

    def test_uncertain_handover_close_still_stops(self):
        task = Task()
        def move(t,left,right): t.move((left,[Action('left','move')]))
        def handover(t,left,right):
            close=Action('right','gripper'); close.target_gripper_pos=0.0
            t.move((right,[close,Action('right','move')]))
        def model(image,stage,action,history,resume,camera):
            return {'status':'uncertain' if stage=='handover' else 'success',
                    'evidence':'occluded','actions':[], 'resume':'continue'}, {}
        stages=[('grasp',move),('lift',move),('handover',handover),('place',move)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), patch.object(m.expert,'STAGES',stages):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'uncertain_dependent_action')
        self.assertEqual(len(task.moves),3)

    def test_visual_failure_enters_recovery_and_discards_old_actions(self):
        task, calls = Task(), []
        def stage(t, left, right):
            t.move((left,[Action('left','move'),Action('left','move')]))
        def model(image, stage_name, action, history, resume_check, camera):
            calls.append((action, resume_check))
            if len(calls) == 1:
                return {'status':'failed','evidence':'visible failure',
                        'actions':[{'skill':'open_gripper'}], 'resume':'continue'}, {}
            return {'status':'success','evidence':'visible','actions':[],
                    'resume':'next_stage' if resume_check else 'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]):
            result = m.run(40, model)
        self.assertEqual(result['recoveries'],1)
        self.assertEqual(result['stop_reason'],'stages_completed')
        self.assertEqual(len(task.moves),8)
        self.assertEqual(len(calls),9)  # each action plus recovery review
        self.assertEqual(calls[1][0]['intent'],'张开夹爪')

    def test_initial_disturbance_is_observed_and_recovered_before_stages(self):
        task, calls, order = Task(), [], []
        actor = object()
        def disturb(t, target, scene):
            self.assertIs(t, task)
            self.assertIs(target, actor)
            order.append('disturb')
            return {'evaluator_only': 'SECRET_POSE'}
        def stage(t, left, right):
            order.append('stage')
            t.move((left, [Action('left', 'move')]))
        def model(image, stage_name, action, history, resume_check, camera):
            calls.append((stage_name, action, history, resume_check))
            if len(calls) == 1:
                order.append('initial_observation')
                self.assertEqual(len(task.moves), 0)
                return {'status':'failed', 'evidence':'block horizontal',
                        'actions':[{'skill':'open_gripper'}], 'resume':'continue'}, {}
            return {'status':'success', 'evidence':'visible', 'actions':[],
                    'resume':'retry_stage' if resume_check else 'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, 'ROOT', Path(tmp)), \
             patch.object(m.validation, 'setup', return_value=task), \
             patch.object(m.validation, 'get_actor_arm', return_value=(actor, Arm('left'))), \
             patch.object(m, 'VideoScene', Scene), \
             patch.object(m, 'disturb_initial_block', side_effect=disturb, create=True), \
             patch.object(m.expert, 'STAGES', [(name, stage) for name in m.STAGES]):
            result = m.run(10, model, initial_disturbance=True)
        self.assertEqual(order[:3], ['disturb', 'initial_observation', 'stage'])
        self.assertEqual(result['recoveries'], 1)
        self.assertEqual(result['stop_reason'], 'stages_completed')
        self.assertTrue(any(call[3] for call in calls))
        self.assertNotIn('SECRET_POSE', repr(calls))

    def test_motion_failure_stops_without_blind_continuation(self):
        task, calls = Task(), []
        task.move = lambda *a, **k: False
        def stage(t, left, right):
            t.move((left,[Action('left','move'),Action('left','move')]))
        def model(*args): calls.append(args)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'movement_or_planning_stopped')
        self.assertEqual(len(calls),0)
        self.assertEqual(len(result['stages']),1)

    def test_composite_pull_observes_each_motion_and_wait(self):
        import recovery_pull_fresh as pull
        import recovery_skills
        task, labels, flags = Task(), [], []
        def stage(t, left, right): t.move((left,[Action('left','move')]))
        def fake_pull(t, arm, *, pull_distance, diagnostics, progress_is_diagnostic):
            flags.append(progress_is_diagnostic)
            t.move((arm,[Action('left','gripper')]))
            pull.wait_for_block_stability(t, diagnostics={})
            t.move((arm,[Action('left','move')]))
        def model(image, stage_name, action, history, resume_check, camera):
            labels.append(action)
            if len(labels) == 1:
                return {'status':'failed','evidence':'visible',
                        'actions':[{'skill':'pull_block_closer','target':'current_target','distance_m':0.08}],
                        'resume':'continue'}, {}
            return {'status':'success','evidence':'visible','actions':[],
                    'resume':'next_stage' if resume_check else 'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]), \
             patch.object(pull,'pull_fresh_block_closer',fake_pull), \
             patch.object(recovery_skills,'wait_for_block_stability',return_value=None):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'stages_completed')
        self.assertEqual(flags,[True])
        self.assertEqual([x['type'] for x in labels[1:4]],
                         ['left_gripper_open','wait_stable','left_arm_move'])
        self.assertIn('张开夹爪', labels[1]['intent'])
        self.assertIn('等待', labels[2]['intent'])
        self.assertIn('一步', labels[3]['intent'])
        self.assertIn('尚未完成', labels[3]['intent'])

    def test_visual_failure_interrupts_composite_before_next_motion(self):
        import recovery_pull_fresh as pull
        task, labels, reached = Task(), [], []
        def stage(t, left, right): t.move((left,[Action('left','move')]))
        def fake_pull(t, arm, **kwargs):
            t.move((arm,[Action('left','move')]))
            reached.append('unsafe_second_motion')
            t.move((arm,[Action('left','move')]))
        def model(image, stage_name, action, history, resume_check, camera):
            labels.append(action)
            if len(labels) == 1:
                actions=[{'skill':'pull_block_closer','target':'current_target','distance_m':0.08}]
            elif len(labels) == 2:
                actions=[{'skill':'open_gripper'}]
            else:
                return {'status':'success','evidence':'visible','actions':[],
                        'resume':'next_stage' if resume_check else 'continue'}, {}
            return {'status':'failed','evidence':'visible failure','actions':actions,'resume':'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]), \
             patch.object(pull,'pull_fresh_block_closer',fake_pull):
            result = m.run(40, model)
        self.assertEqual(reached,[])
        self.assertEqual(result['recoveries'],2)
        self.assertEqual(result['stop_reason'],'stages_completed')

    def test_hard_physics_limit_is_not_swallowed_in_composite(self):
        import recovery_pull_fresh as pull
        task, calls = Task(), []
        def stage(t, left, right): t.move((left,[Action('left','move')]))
        def fake_pull(t, arm, **kwargs): raise m.BudgetExceeded()
        def model(*args):
            calls.append(args)
            return {'status':'failed','evidence':'visible failure',
                    'actions':[{'skill':'pull_block_closer','target':'current_target','distance_m':0.08}],
                    'resume':'continue'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]), \
             patch.object(pull,'pull_fresh_block_closer',fake_pull):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'physics_budget_exhausted')
        self.assertEqual(len(calls),1)

    def test_no_plan_requires_new_model_recovery_not_blind_continuation(self):
        from recovery_skills import RecoveryUnavailable
        task, labels = Task(), []
        def stage(t, left, right): t.move((left,[Action('left','move')]))
        def unavailable(*args):
            raise RecoveryUnavailable('No feasible small-end-face pregrasp and approach among finite candidates')
        def model(image, stage_name, action, history, resume_check, camera):
            labels.append(action)
            if len(labels)==1:
                actions=[{'skill':'small_end_grasp','target':'current_target'}]
            elif isinstance(action,dict) and action['type']=='no_feasible_plan':
                actions=[{'skill':'open_gripper'}]
            else:
                return {'status':'success','evidence':'visible','actions':[],
                        'resume':'next_stage' if resume_check else 'continue'}, {}
            return {'status':'failed','evidence':'need alternative','actions':actions,'resume':'continue'}, {}
        fake_end = SimpleNamespace(end_grasp=unavailable)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]), \
             patch.dict(sys.modules, {'loop_end_skill':fake_end}):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'stages_completed')
        self.assertEqual(result['recoveries'],2)
        self.assertEqual(labels[1]['type'],'no_feasible_plan')
        self.assertEqual(labels[2]['intent'],'张开夹爪')

    def test_model_stop_interrupts_composite(self):
        import recovery_pull_fresh as pull
        task, calls, reached = Task(), [], []
        def stage(t, left, right): t.move((left,[Action('left','move')]))
        def fake_pull(t, arm, **kwargs):
            t.move((arm,[Action('left','move')]))
            reached.append('second_motion')
            t.move((arm,[Action('left','move')]))
        def model(*args):
            calls.append(args)
            if len(calls)==1:
                return {'status':'failed','evidence':'visible failure',
                    'actions':[{'skill':'pull_block_closer','target':'current_target','distance_m':0.08}],
                    'resume':'continue'}, {}
            return {'status':'success','evidence':'stop','actions':[], 'resume':'stop'}, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]), \
             patch.object(pull,'pull_fresh_block_closer',fake_pull):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'model_requested_stop')
        self.assertEqual(reached,[])

    def test_api_failure_stops_without_extra_actions(self):
        task = Task()
        def stage(t, left, right): t.move((left,[Action('left','move'),Action('left','move')]))
        def model(*args): raise m.StopEpisode('api_transport_error')
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'ROOT',Path(tmp)), \
             patch.object(m.validation,'setup',return_value=task), \
             patch.object(m.validation,'get_actor_arm',return_value=(object(),Arm('left'))), \
             patch.object(m,'VideoScene',Scene), \
             patch.object(m.expert,'STAGES',[(name,stage) for name in m.STAGES]):
            result = m.run(40, model)
        self.assertEqual(result['stop_reason'],'api_transport_error')
        self.assertEqual(len(task.moves),1)


if __name__ == '__main__': unittest.main()
