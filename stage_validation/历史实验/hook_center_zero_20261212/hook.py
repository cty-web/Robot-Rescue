from pathlib import Path
import sys, json,subprocess
import numpy as np
import transforms3d as tr
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent.parent/'multiframe_architecture'))
import controller as c
from run_far_retry import far_horizontal
t=c.setup(3,out)
s=c.FrameScene(t.scene,t,out,'head_camera',4,50,20000)
t.scene=s
r=t.robot
e=c.SkillExecutor(t,c.ArmTag('left'))
links={l.get_name():l for l in r.left_entity.get_links()}
names=[j.get_name() for j in r.left_entity.get_active_joints()]
idx=[names.index(n) for n in r.left_arm_joints_name]
def state():
    box=t.box.get_pose()
    tips={}
    for name,sign in [('fl_link7',1),('fl_link8',-1)]:
        p=links[name].get_pose()
        tips[name]=(p.p+tr.quaternions.quat2mat(p.q)@np.array([.071,-sign*.02449,0])).tolist()
    return dict(step=s.steps,box=box.p.tolist(),axis=tr.quaternions.quat2mat(box.q)[:,2].tolist(),tips=tips)
result=dict(seed=3,attempts=[],execution=[])
samples=[]
phase='init'
step=s.step
def observe():
    step()
    hits=[]
    for contact in s.get_contacts():
        a,b=[x.entity.name for x in contact.bodies]
        if not (a.startswith('fl_') or b.startswith('fl_')):continue
        for p in contact.points:
            f=float(np.linalg.norm(p.impulse))
            if f>1e-6:hits.append([a,b,f,p.position.tolist()])
    if hits or s.steps%10==0:samples.append(dict(phase=phase,hits=hits,**state()))
def pose(pitch,sign,x,y,z):
    rad=np.deg2rad(pitch)
    f=np.array([0.,np.cos(rad),-np.sin(rad)])
    j=np.array([sign,0.,0.])
    R=np.column_stack([f,j,np.cross(f,j)])
    return np.r_[np.array([x-.045,y,z])-.15557*f,tr.quaternions.mat2quat(R)].tolist()
def run():
    global phase
    s.capture_video()
    result['init']=far_horizontal(t,s,x=-.20,y=.20,yaw_deg=0.)
    for _ in range(50):s.step()
    e.execute(dict(skill='open_gripper',position=1.))
    result['before']=state()
    s.step=observe
    for x in [-.213,-.22]:
        for pitch in [40,35,45,30,50,25,55,20]:
            for sign in [1,-1]:
                row=dict(x=x,pitch=pitch,sign=sign)
                result['attempts'].append(row)
                q=r.left_entity.get_qpos().copy()
                paths=[]
                for key,deg,y,z in [('over',pitch,.255,.844),('hook',pitch,.264,.789),('engage',pitch,.224,.783),('draw',pitch,.064,.783),('release',pitch,.064,.883)]:
                    goal=pose(deg,sign,x,y,z)
                    path=r.left_plan_path(goal,last_qpos=q,constraint_pose=None if key=='over' else [1,1,1,0,0,0])
                    if not e._check_arm_path(path,q[idx],row,key):break
                    q[idx]=path['position'][-1]
                    paths.append((key,path))
                print(x,pitch,sign,key,row.get(key+'_failure','OK'),flush=True)
                if len(paths)!=5:continue
                result['selected']=row
                for phase,path in paths:
                    t.left_joint_path.append(path)
                    t.take_dense_action(dict(left_arm=path,right_arm=None,left_gripper=None,right_gripper=None))
                    for _ in range(50):s.step()
                    st=state()
                    err=np.max(np.abs(np.rad2deg(r.left_entity.get_qpos()[idx]-path['position'][-1])))
                    print(phase,st,err,flush=True)
                    result['execution'].append(dict(phase=phase,error_deg=float(err),**st))
                    if err>6:return
                phase='return'
                e.execute(dict(skill='return_to_start'))
                for _ in range(125):s.step()
                return
try:
    run()
finally:
    result['final']=state()
    (out/'result.json').write_text(json.dumps(result,indent=2,default=lambda x:np.asarray(x).tolist()))
    (out/'contacts.json').write_text(json.dumps(samples))
    s.capture_video()
    s.video_writer.release()
    t.scene=s.scene
    t.close_env()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(out/'raw.mp4'),'-c:v','libx264','-pix_fmt','yuv420p',str(out/'episode.mp4')],check=True)
