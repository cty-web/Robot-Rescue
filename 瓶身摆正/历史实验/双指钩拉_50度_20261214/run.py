import sys, json, math, subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent.parent))
levels=dict(near=-.14,mid=0.,far=.14)

def run(level,deg):
    import run_multiframe_fixed as fixed
    from envs.adjust_bottle import adjust_bottle
    from envs.utils import rand_create_actor
    import numpy as np
    out=root/f"{level}_{deg:02}"
    data=json.loads((fixed.ROBOTWIN/'assets/objects/001_bottle/model_data13.json').read_text())
    offset=data["functional_matrix"][0][1][3]*data["scale"][1]
    a=math.radians(deg)
    yaw=a-math.pi/2
    x,y=-.12,levels[level]
    hook_observers=[]
    original_step=[]
    class GridBottle(adjust_bottle):
        def load_actors(self):
            self.model_id,self.qpose_tag=13,0
            self.bottle=rand_create_actor(self,modelname="001_bottle",model_id=13,convex=True,
                xlim=[x-offset*math.cos(a)],ylim=[y-offset*math.sin(a)],zlim=[.776],
                qpos=[math.cos(yaw/2),0,0,math.sin(yaw/2)])
            self.delay(4)
            self.add_prohibit_area(self.bottle,padding=.15)
            self.left_target_pose=[-.25,-.12,.95,0,1,0,0]
            self.right_target_pose=[.25,-.12,.95,0,1,0,0]
        def setup_demo(self,**kw):
            super().setup_demo(**kw)
            scene=self.scene
            step=lambda: original_step[0]()
            fingers=[j.child_link.get_name() for j,_,_ in self.robot.left_gripper]
            def observe():
                step()
                if getattr(self.scene,'stage','') != '01_dual_finger_hook':return
                hit=[]
                for ct in scene.get_contacts():
                    pair=[b.entity.name for b in ct.bodies]
                    if self.bottle.actor.name not in pair:continue
                    for finger in fingers:
                        if finger in pair and any(np.linalg.norm(pt.impulse)>1e-6 for pt in ct.points):
                            hit.append(finger)
                if self.scene.steps:
                    with (out/'contacts.jsonl').open('a') as log:
                        print(json.dumps([self.scene.steps,hit,self.bottle.get_functional_point(0)[:3],self.dual_hook_phase,self.get_arm_pose("left")[:3]]),file=log)
            hook_observers.append((self,observe))
            c=self.cameras
            cam=c.static_camera_list[c.head_camera_id].get_entity_pose().p
            p=np.array(self.bottle.get_functional_point(0)[:3])
            axis=self.bottle.get_pose().to_transformation_matrix()[:3,1]
            info=dict(level=level,model_id=13,xy_m=[x,y],angle_deg=deg,camera_m=cam.tolist(),
                      initial_xyz_m=p.tolist(),distance_m=float(np.linalg.norm(p-cam)),
                      measured_deg=math.degrees(math.atan2(axis[1],axis[0])))
            (out/'initial.json').write_text(json.dumps(info,indent=2))
    from skills import RecoveryFailure
    from rolling_recovery import RollingRecoveryGate
    def program(stage,record):
        def do(name,**kw):
            cmd=dict(skill=name,**kw)
            if name!='wait':cmd['target']='current_target'
            label=f"{len(record['stages'])+1:02d}_{name}"
            if name=='grasp':label+=f"_{kw['approach_angle_deg']}"
            stage(label,skill=cmd)
        def grasp(pitch):
            do('grasp',approach_angle_deg=pitch)
        def pull():
            do('pull_toward_camera',distance_m=.14)
        def lift():
            do('lift',axis='world',distance_m=.10)
        record['branch']='dual_finger_hook'
        task, observe = hook_observers[0]
        original_step.append(task.scene.step)
        task.scene.step=observe
        try:
            do('dual_finger_hook',distance_m=.14,approach_angle_deg=50.,speed_m_s=.025,hold_steps=250)
        finally:
            task.scene.step=original_step[0]
        gate=RollingRecoveryGate()
        gate.start()
        while gate.still_windows<gate.required_still:
            if gate.windows>=gate.max_windows:raise RuntimeError('stationary not confirmed')
            do('wait',steps=125)
            event=record['stages'][-1]
            print('RGB_CHECK',out/event['montage'],flush=True)
            obs=json.loads(input())
            gate.observe(obs,dict(event,index=len(record['stages'])))
            event.update(observation=obs,gate=gate.snapshot())
        grasp(90)
        try:
            lift()
        except RecoveryFailure as err:
            if err.reason!='planning_failed' or err.stage!='lift':raise
            record['branch']=record.get('branch','top')+'_pull_lift'
            pull()
            lift()
        record.setdefault('branch','direct')
        do('adjust_to_target')
    return fixed.main(['--seed','1','--output',str(out),'--sample-every','40'],task_class=GridBottle,skill_program=program)

if __name__=='__main__':
    sys.exit(run('far',int(sys.argv[1])))
