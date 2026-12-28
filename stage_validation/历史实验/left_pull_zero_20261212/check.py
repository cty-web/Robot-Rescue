import sys,json,subprocess
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent.parent/'multiframe_architecture'))
import controller as c
from run_far_retry import far_horizontal
import transforms3d as tr
task=c.setup(3,out)
scene=c.FrameScene(task.scene,task,out,'head_camera',4,50,20000)
task.scene=scene
robot=task.robot
exe=c.SkillExecutor(task,c.ArmTag('left'))
records=[]
def state():
    force=dict(fl_link7=0.,fl_link8=0.)
    for contact in scene.get_contacts():
        pair=[b.entity.name for b in contact.bodies]
        if 'box' not in pair: continue
        for name in pair:
            if name in force: force[name]+=sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
    return dict(box=task.box.get_pose().p.tolist(),left_impulses=force,step=scene.steps)
result={'arm':'left','seed':3,'attempts':records}
try:
    scene.capture_video()
    result['init']=far_horizontal(task,scene,x=-.20,y=.20,yaw_deg=0.)
    for _ in range(50):scene.step()
    result['base']=next(l.get_pose().p.tolist() for l in robot.left_entity.get_links() if l.get_name()=='fl_base_link')
    result['before']=state()
    plan=robot.left_plan_path
    def log(pose,*args,**kw):
        path=plan(pose,*args,**kw)
        rec['plans'].append(dict(xyz=np.asarray(pose[:3]).tolist(),status=path.get('planner_status',path['status'])))
        return path
    robot.left_plan_path=log
    actions=[dict(skill='grasp',contact='nearest')]
    actions.extend(dict(skill='small_end_grasp',approach_angle_deg=pitch,end_offset_fraction=frac)
                   for frac in (.9,.8,.7,.6,.5) for pitch in (60,75,90))
    for action in actions:
        action.update(target='current_target',pre_grasp_distance_m=.02)
        rec=dict(action=action,plans=[],before=state())
        records.append(rec)
        print('Testing',action,flush=True)
        try:
            exe.execute(action)
        except c.PlanningFailure as err:
            rec['error']=str(err)
            print('Failed',err,flush=True)
            if str(err) not in ('no feasible small-end grasp approach','no feasible downward grasp candidate for horizontal block'):break
            continue
        finally:
            rec['after']=state()
            rec['diag']=getattr(exe,'grasp_search_diagnostics' if action['skill']=='grasp' else 'small_end_alignment',None)
        for _ in range(50):scene.step()
        result['after_grasp']=state()
        if min(result['after_grasp']['left_impulses'].values())>1e-6:
            rec=result['pull']=dict(plans=[],distance_m=.15)
            try:
                exe.execute(dict(skill='pull_toward_camera',target='current_target',distance_m=.15))
                for _ in range(50):scene.step()
                result['after_pull']=state()
                p=np.array(result['after_pull']['box'])-result['after_grasp']['box']
                result['displacement_m']=p.tolist()
            except c.PlanningFailure as err:
                rec['error']=str(err)
        break
    result['final']=state()
finally:
    (out/'result.json').write_text(json.dumps(result,indent=2,default=lambda x:np.asarray(x).tolist()))
    scene.capture_video()
    scene.video_writer.release()
    task.scene=scene.scene
    task.close_env()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(out/'raw.mp4'),'-c:v','libx264','-pix_fmt','yuv420p',str(out/'episode.mp4')],check=True)
