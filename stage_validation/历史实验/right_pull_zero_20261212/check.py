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
exe=c.SkillExecutor(task,c.ArmTag('right'))
records=[]
def state():
    force=dict(fr_link7=0.,fr_link8=0.)
    for contact in scene.get_contacts():
        pair=[b.entity.name for b in contact.bodies]
        if 'box' not in pair: continue
        for name in pair:
            if name in force: force[name]+=sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
    return dict(box=task.box.get_pose().p.tolist(),right_impulses=force,step=scene.steps)
result={'arm':'right','seed':3,'attempts':records}
try:
    scene.capture_video()
    result['init']=far_horizontal(task,scene,x=-.20,y=.20,yaw_deg=0.)
    for _ in range(50):scene.step()
    result['base']=next(l.get_pose().p.tolist() for l in robot.right_entity.get_links() if l.get_name()=='fr_base_link')
    result['before']=state()
    plan=robot.right_plan_path
    def log(pose,*args,**kw):
        path=plan(pose,*args,**kw)
        rec['plans'].append(dict(xyz=list(pose[:3]),status=path.get('planner_status',path['status'])))
        return path
    robot.right_plan_path=log
    for pitch,frac in [(20,.7),(0,.9),(20,.9),(30,.9),(60,.9),(90,.9)]:
        rec=dict(pitch=pitch,frac=frac,plans=[])
        records.append(rec)
        try:
            exe.execute(dict(skill='small_end_grasp',target='current_target',approach_angle_deg=pitch,end_offset_fraction=frac))
        except c.PlanningFailure as err:
            rec['error']=str(err)
            if str(err)!='no feasible small-end grasp approach':break
            print(rec,flush=True)
            continue
        result['after_grasp']=state()
        if min(result['after_grasp']['right_impulses'].values())>1e-6:
            exe.execute(dict(skill='pull_toward_camera',target='current_target',distance_m=.15))
            result['after_pull']=state()
        break
    if 'after_grasp' not in result:
        box=task.box.get_pose()
        axis=tr.quaternions.quat2mat(box.q)[:,2]
        axis[2]=0.
        axis/=np.linalg.norm(axis)
        jaw=np.cross([0.,0.,1.],axis)
        result['direct_goal_checks']=[]
        for pitch,frac in [(20,.7),(0,.9)]:
            rec=dict(pitch=pitch,frac=frac,plans=[])
            result['direct_goal_checks'].append(rec)
            r=np.deg2rad(pitch)
            f=-np.cos(r)*axis+np.array([0.,0.,-np.sin(r)])
            for j in (jaw,-jaw):
                q=tr.quaternions.mat2quat(np.column_stack((f,j,np.cross(f,j))))
                log(np.r_[box.p+.10*frac*axis-.12*f,q].tolist())
    result['final']=state()
finally:
    (out/'result.json').write_text(json.dumps(result,indent=2))
    scene.capture_video()
    scene.video_writer.release()
    task.scene=scene.scene
    task.close_env()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(out/'raw.mp4'),'-c:v','libx264','-pix_fmt','yuv420p',str(out/'episode.mp4')],check=True)
