"""Seed 3, single episode. Recover a failed lift once without releasing a held block."""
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
        if action['type'] == 'skill_failed':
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
            print('FRAMES',*[str(f) for f in frames],flush=True)
            d.update(visible_failure=input('visible_failure? ').strip()=='true',evidence=input('evidence? '))
        return d

if __name__ == '__main__':
    monitor = Monitor()
    c.disturb = partial(far_horizontal,x=-.20,y=.06,yaw_deg=60.)
    execute = c.SkillExecutor.execute
    events = []
    def observe(self,action):
        t = self.task
        event = dict(action=action,before=state(t))
        step = t.scene.step
        if action['skill'] in ('handover_adjust','handover_transfer'):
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
            if action['skill']=='place' and result['status']=='Fail' and 'probe' not in event:
                import transforms3d as tr
                target=t.target_box.get_functional_point(1,'pose')
                moves=t.place_actor(t.box, target_pose=target, arm_tag=self.arm.opposite,
                    functional_point_id=0, pre_dis=.05, dis=0., constrain='align',pre_dis_axis='fp')[1]
                assert np.allclose(args[0],moves[0].target_pose)
                entity=t.robot.right_entity
                names=[j.get_name() for j in entity.get_active_joints()]
                idx=[names.index(n) for n in t.robot.right_arm_joints_name]
                event['probe']=[]
                for deg in [0,45,90,135,180,-135,-90,-45,0]:
                    rot=tr.euler.euler2mat(0,0,np.deg2rad(deg))
                    row=dict(yaw=deg)
                    event['probe'].append(row)
                    q=entity.get_qpos().copy()
                    for key,m in zip(['pre','down'],moves):
                        pose=np.array(m.target_pose)
                        p=target.p+rot@(pose[:3]-target.p)
                        R=rot@tr.quaternions.quat2mat(pose[3:])
                        goal=np.r_[p,tr.quaternions.mat2quat(R)].tolist() if deg else m.target_pose
                        row[key+'_xyz']=p.tolist()
                        row['forward']=R[:,0].tolist()
                        plan=old_right(goal,last_qpos=q)
                        row[key]=plan.get('planner_status') or plan['status']
                        if plan['status']!='Success': break
                        row[key+'_wrist']=float(np.rad2deg(abs(plan['position'][:,4]).max()))
                        q[idx]=plan['position'][-1]
                    print(row,flush=True)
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
                         rotate_after_lift=True,max_recoveries=1,scene_a=False)
    print(result['stop_reason'],result.get('error'),flush=True)
