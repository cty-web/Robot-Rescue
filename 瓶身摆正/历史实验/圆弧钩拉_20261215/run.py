import sys, json, math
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
    tasks=[]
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
            tasks.append(self)
            c=self.cameras
            cam=c.static_camera_list[c.head_camera_id].get_entity_pose().p
            p=np.array(self.bottle.get_functional_point(0)[:3])
            axis=self.bottle.get_pose().to_transformation_matrix()[:3,1]
            info=dict(level=level,model_id=13,xy_m=[x,y],angle_deg=deg,camera_m=cam.tolist(),
                      initial_xyz_m=p.tolist(),distance_m=float(np.linalg.norm(p-cam)),
                      measured_deg=math.degrees(math.atan2(axis[1],axis[0])))
            (out/'initial.json').write_text(json.dumps(info,indent=2))
    def program(stage, record):
        task = tasks[0]
        scene = task.scene
        step = scene.step
        record['mode']='arc_hook_only'
        record['goal_yaw_deg']=45
        record['dt']=float(scene.get_timestep())
        fingers = [j.child_link.get_name() for j,_,_ in task.robot.left_gripper]
        def snapshot():
            m=task.bottle.get_pose().to_transformation_matrix()
            axis=m[:3,1]
            center=np.array(task.bottle.get_functional_point(0)[:3])
            hits={}
            for c in scene.get_contacts():
                names={b.entity.name for b in c.bodies}
                if task.bottle.actor.name not in names: continue
                for finger in names.intersection(fingers):
                    for point in c.points:
                        impulse=float(np.linalg.norm(point.impulse))
                        if impulse>1e-6:
                            hits.setdefault(finger,[]).append([impulse,float((point.position-center)@axis)])
            ee=np.asarray(task.robot.get_left_ee_pose(),dtype=float).tolist()
            row=dict(ee=ee,step=scene.steps,phase=getattr(task,'arc_phase','initial'),
                     xyz=center.tolist(),axis=axis.tolist(),yaw=math.degrees(math.atan2(axis[1],axis[0])),
                     bottom=m[:3,3].tolist(),cap=(center+offset*axis).tolist(),contacts=hits)
            log.write(json.dumps(row)+'\n')
        def observe():
            step()
            snapshot()
        with (out/'motion.jsonl').open('x') as log:
            scene.step=observe
            try:
                snapshot()
                stage('rotate_hook',skill=dict(skill='rotate_hook',target='current_target',
                    end='bottom',pivot='cap',offset_fraction=.8,rotation_deg=45.,
                    approach_angle_deg=35.,angular_speed_deg_s=15.))
                task.arc_phase='observe'
                scene.stage='observe'
                scene.frames=[]
                # Passive observation only; no further robot commands.
                for _ in range(500):
                    scene.step()
                scene.capture('observation_end')
            finally:
                record['arc_plan']=getattr(task,'arc_plan',None)
                scene.step=step
    return fixed.main(['--seed','1','--output',str(out),'--sample-every','40'],task_class=GridBottle,skill_program=program)

if __name__=='__main__':
    sys.exit(run('far',0))
