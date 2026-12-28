"""Seed 3, fixed small-end pull prefix counted as one recovery by the controller. Recover a failed lift once without releasing a held block."""
import json
import sys
from pathlib import Path
from functools import partial
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent.parent/'multiframe_architecture'))
import controller as c
from run_far_retry import far_horizontal
PULL = 0.14

def state(task):
    impulses = {'fl_link7': 0., 'fl_link8': 0.}
    right = {'fr_link7': 0., 'fr_link8': 0.}
    for contact in task.scene.get_contacts():
        pair = [b.entity.name for b in contact.bodies]
        if 'box' not in pair:
            continue
        finger = pair[1-pair.index('box')]
        if finger in right:
            right[finger] += sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
        if finger in impulses:
            impulses[finger] += sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
    return dict(step=task.scene.steps, right_impulses=right, right_tcp=task.robot.get_right_tcp_pose()[:3],
                fp0=task.box.get_functional_point(0,'pose').p.tolist(),
                target=task.target_box.get_functional_point(1,'pose').p.tolist(),
                right_open=bool(task.is_right_gripper_open()), box=task.box.get_pose().p.tolist(),
                left_tcp=task.robot.get_left_tcp_pose()[:3], impulses=impulses,
                bilateral=all(v > 1e-6 for v in impulses.values()))

class Monitor:
    recovered = False
    direct = False
    held = False
    def decide(self, frames, stage, action, history):
        print(stage, action, flush=True)
        d = dict(status='running', actions=[], resume='continue', evidence='固定流程依据技能反馈继续')
        if action['type'] == 'initial_observation':
            d.update(status='recover',resume='retry_stage',evidence='固定前置步骤，小端面抓取后拉近，再松爪撤回并回位',
                     actions=[dict(skill='small_end_grasp',target='current_target',approach_angle_deg=20),
                              dict(skill='pull_toward_camera',target='current_target',distance_m=.15),
                              dict(skill='retreat_gripper',target='current_target'),
                              dict(skill='return_to_start')])
        elif action['type'] == 'skill_failed':
            if (action['skill'] == 'lift' and action.get('error_code') == 'planning_failed'
                    and not self.recovered and stage == 'grasp'):
                self.recovered = True
                self.direct = self.held
                pull = dict(skill='pull_toward_camera', target='current_target', distance_m=PULL)
                if self.direct:
                    d.update(status='recover', actions=[pull],resume='next_stage',
                             evidence='底层检查两指均与方块受力接触，闭爪直接拉近，再抬升一次')
                else:
                    d.update(status='recover',resume='retry_stage',evidence='双指接触未确认，执行小端面拉近恢复',
                             actions=[dict(skill='retreat_gripper',target='current_target'),
                                      dict(skill='return_to_start'),
                                      dict(skill='small_end_grasp',target='current_target',approach_angle_deg=20),
                                      pull,dict(skill='retreat_gripper',target='current_target'),
                                      dict(skill='return_to_start')])
            else:
                d.update(status='failed',evidence='技能失败，单次实验停止')
        elif action.get('skill')=='pull_toward_camera' and self.direct:
            d['resume']='next_stage'
        elif action.get('final_action'):
            d.update(evidence='未进行高层视觉判定，结果采用原生 task_success')
        return d

if __name__ == '__main__':
    angle = int(sys.argv[1])
    assert angle in (0,30,60,90)
    OUT = OUT / f'angle_{angle:03d}'
    OUT.mkdir(exist_ok=False)
    # This fixed benchmark has no visual verdict. Leave the native evaluator intact.
    c.apply_final_action_policy = lambda action, decision: decision
    monitor = Monitor()
    c.disturb = partial(far_horizontal,x=-.20,y=.20,yaw_deg=angle)
    execute = c.SkillExecutor.execute
    events = []
    def observe(self,action):
        t = self.task
        event = dict(action=action,before=state(t))
        if not events:
            import transforms3d as tr
            axis = tr.quaternions.quat2mat(t.box.get_pose().q)[:,2]
            event['initial_axis_world'] = axis.tolist()
            event['x_angle_deg'] = float(np.degrees(np.arccos(np.clip(abs(axis[0]),0,1))))
        step = t.scene.step
        if action['skill'] in ('handover_adjust','handover_transfer','place'):
            event['arm_contacts'] = {}
            def sample():
                step()
                for contact in t.scene.get_contacts():
                    names = sorted(b.entity.name for b in contact.bodies)
                    if not all(n.startswith(('fr_', 'fl_', 'right_camera', 'left_camera')) for n in names):
                        continue
                    impulse = sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
                    if impulse > 1e-6:
                        rec = event['arm_contacts'].setdefault('+'.join(names),
                            dict(first=t.scene.steps, count=0, peak=0.))
                        rec.update(last=t.scene.steps,count=rec['count']+1,peak=max(rec['peak'],impulse))
            t.scene.step = sample
        old_right = t.robot.right_plan_path
        def log_plan(*args, **kwargs):
            result = old_right(*args, **kwargs)
            event.setdefault('right_plans', []).append(dict(step=t.scene.steps,
                status=result.get('status'), detail=result.get('planner_status')))
            return result
        t.robot.right_plan_path = log_plan
        try:
            execute(self,action)
        except c.PlanningFailure:
            if action['skill']=='lift':
                monitor.held = state(t)['bilateral']
                event['held_on_failed_lift'] = monitor.held
            raise
        finally:
            t.scene.step = step
            t.robot.right_plan_path = old_right
            event['after']=state(t)
            events.append(event)
            (t.scene.out/'grip_check.json').write_text(json.dumps(events,indent=2))
            print(action['skill'], event['after']['step'],flush=True)
    c.SkillExecutor.execute=observe
    result=c.run_episode(3,monitor,OUT,grasp_contact='side',lift_distance_m=.10,
                         rotate_after_lift=True,max_recoveries=2,scene_a=False)
    print(result['stop_reason'],result.get('error'),flush=True)
