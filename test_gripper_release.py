"""Exercise the physics-step boundary without GPU, policies, or network."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from gripper_release import ReleaseConfig, GripperRelease
import run_b2_m


class PairTest(unittest.TestCase):
    def test_frozen_schedule_for_each_method_and_unperturbed_default(self):
        for task in ('handover_block','adjust_bottle'):
            for enabled in (True,False):
                with self.subTest(task=task,enabled=enabled), tempfile.TemporaryDirectory() as root:
                    base = Path(root)/'out'
                    cfg = Path(root)/'source.json'
                    spec = dict(skill='lift',arm='left',trigger_step=[80,150])
                    cfg.write_text(json.dumps(spec))
                    argv = ['run_b2_m.py','--task',task,'--seeds','8','--output',str(base)]
                    if enabled:
                        argv.extend(['--release-config',str(cfg)])

                    def fake(cmd,cwd):
                        self.assertEqual('--release-config' in cmd,enabled)
                        if enabled:
                            path = Path(cmd[cmd.index('--release-config')+1])
                            self.assertEqual(path,base/'release_config.json')
                            loaded = json.loads(path.read_text())
                            self.assertEqual({k:loaded[k] for k in spec},spec)
                            cfg.write_text('{}')
                        folder = Path(cmd[cmd.index('--output')+1])
                        if task=='handover_block':
                            folder /= 'seed_8'
                        folder.mkdir(parents=True)
                        (folder/'result.json').write_text(json.dumps(dict(stop_reason='ok',
                            gripper_release=dict(status='injected'))))
                        return SimpleNamespace(returncode=0)

                    with patch.object(run_b2_m.subprocess,'run',fake), patch.object(sys,'argv',argv):
                        self.assertEqual(run_b2_m.main(),0)
                    runs = json.loads((base/'comparison.json').read_text())['runs']
                    self.assertEqual([r['method'] for r in runs],['B2','M'])
                    for run in runs:
                        self.assertEqual(run.get('release_status'),'injected' if enabled else None)


class Finger:
    def __init__(self,name):
        self.name = name
        self.child_link = self
        self.target, self.velocity = .01, -.2

    def get_name(self):
        return self.name

    def get_drive_target(self):
        return [self.target]

    def get_drive_velocity_target(self):
        return [self.velocity]

    def set_drive_target(self,x):
        self.target = x

    def set_drive_velocity_target(self,x):
        self.velocity = x


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.robot = SimpleNamespace()
        for side in ['left','right']:
            fingers = [Finger(side+str(i)) for i in range(2)]
            entity = SimpleNamespace(get_active_joints=lambda f=fingers:f, get_qpos=lambda:[.03,.03])
            setattr(self.robot,side+'_entity',entity)
            setattr(self.robot,side+'_gripper',[(f,1,0) for f in fingers])
            setattr(self.robot,side+'_gripper_scale',[-.01,.045])
        self.task = SimpleNamespace(robot=self.robot,table=SimpleNamespace(name='table'),
                    box=SimpleNamespace(actor=SimpleNamespace(name='box'),
                                        get_pose=lambda:SimpleNamespace(p=[0,0,.9])),
                    check_actors_contact=lambda _,name:name!='table')

    def test_pulse_and_restore_latest_close_without_touching_other_arm(self):
        release = GripperRelease(ReleaseConfig('lift','left',trigger_step=2,duration_steps=3),5)
        samples=[]
        left = self.robot.left_gripper[0][0]
        for i in range(3):
            start = i*8
            release.begin(self.task, ['grasp','lift','lift'][i],start)
            for step in range(start,start+8):
                left.set_drive_target(step*.001)
                release.step(step,lambda:samples.append(left.target))
                self.assertAlmostEqual(left.target,step*.001)
                self.assertEqual(left.velocity,-.2)
                self.assertEqual(self.robot.right_gripper[0][0].target,.01)
            release.end(start+8)
        self.assertEqual(len(samples),24)
        self.assertEqual([i for i,x in enumerate(samples) if x>.04],[10,11,12])
        self.assertEqual(release.report['triggers'],1)
        self.assertFalse(release.report['attempts'][0]['truncated'])

    def test_guard_skips_wrong_arm_or_unheld_without_retry(self):
        self.task.check_actors_contact = lambda _,name:name=='right0'
        release = GripperRelease(ReleaseConfig('wait','right',trigger_step=0,mode='held'),2)
        seen = []
        for i in range(2):
            release.begin(self.task,'wait',i)
            release.step(i,lambda:seen.append(self.robot.right_gripper[0][0].target))
            release.end(i+1)
        self.assertEqual(release.report['status'],'not_held')
        self.assertEqual(len(release.report['attempts']),1)
        self.assertEqual(seen,[.01,.01])

    def test_occurrence_and_truncation_on_skill_exit(self):
        r = GripperRelease(ReleaseConfig('lift','right',occurrence=2,trigger_step=0),3)
        r.begin(self.task,'lift',0)
        r.end(1)
        self.assertFalse(r.report['attempts'])
        r.begin(self.task,'lift',1)
        r.step(1,lambda:None)
        r.end(2)
        self.assertTrue(r.report['attempts'][0]['truncated'])
        r.begin(self.task,'wait',2)
        r.step(2,lambda:self.assertEqual(self.robot.right_gripper[0][0].target,.01))

    def test_step_not_reached(self):
        r = GripperRelease(ReleaseConfig('lift','left',trigger_ratio=.3,reference_steps=500),3)
        r.begin(self.task,'grasp',0)
        self.assertEqual(r.report['status'],'skill_not_reached')
        r.begin(self.task,'lift',50)
        r.end(150)
        self.assertEqual(r.report['attempts'][0]['trigger_step'],200)
        self.assertEqual(r.report['status'],'step_not_reached')

    def test_restore_even_on_physics_exception(self):
        r = GripperRelease(ReleaseConfig('lift','right',trigger_step=0),3)
        r.begin(self.task,'lift',0)
        with self.assertRaises(ZeroDivisionError):
            r.step(0,lambda:1/0)
        self.assertEqual(self.robot.right_gripper[1][0].target,.01)
        self.assertEqual(r.report['triggers'],0)

    def test_random_schedule_is_local_and_reproducible(self):
        cfg=ReleaseConfig('grasp','left',trigger_step=[2,14],seed=13)
        state=random.getstate()
        steps=[]
        for n in (8,11):
            r=GripperRelease(cfg,n)
            r.begin(self.task,'grasp',100)
            steps.append(r.event['trigger_step'])
        self.assertEqual(steps[0],steps[1])
        self.assertTrue(102<=steps[0]<=114)
        self.assertEqual(state,random.getstate())

    def test_validation(self):
        for values in ({},{'trigger_step':-1},{'trigger_step':True},{'trigger_step':[5,1]},
                       {'trigger_step':0,'duration_steps':0},{'trigger_ratio':1,'reference_steps':50},
                       {'trigger_step':1,'trigger_ratio':.3,'reference_steps':50},
                       {'trigger_step':1,'opening':float('nan')},{'trigger_step':1,'mode':'held','max_triggers':2}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ReleaseConfig('lift','left',**values)
