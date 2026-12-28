"""Single live seed-20 episode; policy gets only RGB and allowed command responses.

The caller supplies JSON commands over stdin. Evaluator diagnostics are separate
from stdout and must not be used as model observations. No simulator reset or
planner-failure flag reset occurs. The simulator advances only during actions.
"""
import json, time, traceback, subprocess, sys, argparse
from pathlib import Path
import numpy as np
import transforms3d as t3d
from PIL import Image
import handover_stages as expert
import validate_recovery as validation
from record_failure_cases import VideoScene
from recovery_pull_fresh import pull_fresh_block_closer
from recovery_skills import (_move_checked,
                             wait_for_block_stability, grasp_horizontal_block)

OUT = None
ALLOWED = {'pull_block_closer', 'wait_stable', 'observe', 'vertical_grasp', 'lift', 'handover', 'place', 'finish'}

def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()
    OUT = expert.ROOT / 'stage_validation' / 'seed20_fresh_pull' / f'attempt_{args.attempt}'
    if OUT.exists(): raise SystemExit('Output already exists; refusing to overwrite.')
    OUT.mkdir(parents=True)
    task = scene = None
    eval_log = {'task':'handover_block', 'seed':20, 'reset_during_episode':False,
                'privileged':True, 'stages':[], 'pull_diagnostics':{}, 'wait_diagnostics':{},
                'vertical_grasp_diagnostics':[], 'manual_commands':[]}
    t0=time.monotonic(); obs_index=0
    try:
        task=validation.setup('handover_block',20,OUT)
        actor,arm=validation.get_actor_arm('handover_block',task)
        scene=VideoScene(task.scene,task,OUT/'raw.mp4');task.scene=scene;scene.budget=20000
        scene.capture()
        def stage(label, fn):
            scene.label=label.upper(); before=scene.steps
            rec={'name':label,'start_step':before}
            eval_log['stages'].append(rec)
            try:
                val=fn();rec['returned']=True;return val
            except Exception as exc:
                rec['returned']=False;rec['error']=f'{type(exc).__name__}: {exc}';raise
            finally:
                rec['end_step']=scene.steps;rec['object_position_m']=[float(x) for x in actor.get_pose().p];scene.capture()
        stage('original_grasp',lambda:validation.initial_grasp(task,'handover_block',actor,arm,False))
        stage('original_lift',lambda:validation.lift(task,'handover_block',arm))
        stage('open_gripper',lambda:_move_checked(task,task.open_gripper(arm)))
        # Find a feasible hover with the fingertip above current object center.
        # Different orientations are explored only as an executor motion query.
        p=np.asarray(actor.get_pose().p,dtype=float); quat=t3d.quaternions.quat2mat(actor.get_pose().q)
        xy=quat[:2,2];norm=np.linalg.norm(xy)
        if norm<1e-8: raise RuntimeError('Object long axis vertical; hover geometry unavailable')
        xy/=norm;across=np.array([-xy[1],xy[0],0.]);down=np.array([0.,0.,-1.]);
        candidates=[];chosen=None
        for height in (0.12,0.16,0.20,0.24):
            for tilt_deg in (90,75,60,45,30):
                for direction in (1.,-1.):
                    t=np.deg2rad(tilt_deg); axis=np.cos(t)*np.array([0.,direction,0.])+np.sin(t)*down
                    jaw=across-np.dot(across,axis)*axis
                    if np.linalg.norm(jaw)<1e-8: continue
                    jaw/=np.linalg.norm(jaw)
                    for sign in (1.,-1.):
                        j=sign*jaw;rot=np.column_stack([axis,j,np.cross(axis,j)])
                        fingertip=p+np.array([0.,0.,height]);ee=fingertip-.12*axis
                        pose=ee.tolist()+t3d.quaternions.mat2quat(rot).tolist()
                        trajectory=task.robot.left_plan_path(pose)
                        candidates.append({'height':height,'tilt':tilt_deg,'direction':direction,'status':trajectory.get('status')})
                        if trajectory.get('status')=='Success': chosen=(pose,trajectory,height,tilt_deg);break
                    if chosen:break
                if chosen:break
            if chosen:break
        eval_log['hover_candidates']=candidates
        hover_status='planning_failed'
        if chosen:
            pose,trajectory,height,tilt=chosen
            eval_log['hover_selected']={'pose':pose,'height':height,'tilt':tilt}
            def execute_hover():
                task.take_dense_action({'left_arm':trajectory,'left_gripper':None,'right_arm':None,'right_gripper':None})
            stage('hover_above_block',execute_hover)
            hover_status='motion_returned'
            now=np.asarray(actor.get_pose().p,dtype=float)
            eval_log['hover_object_position_before']=p.tolist();eval_log['hover_object_position_after']=now.tolist()
        eval_log['hover_status']=hover_status
        def snapshot():
            nonlocal obs_index
            obs_index+=1
            path=OUT/f'head_rgb_{obs_index:02}.png'
            Image.fromarray(task.get_obs()['observation']['head_camera']['rgb']).save(path)
            return path
        path=snapshot()
        print(json.dumps({'event':'await_action','image':str(path), 'allowed':sorted(ALLOWED),
                          'pull_block_closer_parameters':{'distance_m':[0.04,0.12]},
                          'history':['original_grasp','original_lift','open_gripper', 'hover_'+hover_status],
                          'physics_step':scene.steps, 'simulation':'paused'}),flush=True)
        for line in sys.stdin:
            try:
                cmd=json.loads(line);name=cmd.get('skill') if isinstance(cmd,dict) else None
                if name not in ALLOWED:raise ValueError('unknown skill')
                if name=='pull_block_closer':
                    if set(cmd)!={'skill','distance_m'} or isinstance(cmd['distance_m'],bool) or not isinstance(cmd['distance_m'],(int,float)) or not 0.04<=cmd['distance_m']<=0.12: raise ValueError('invalid parameters')
                elif set(cmd)!={'skill'}:raise ValueError('invalid parameters')
            except Exception:
                print(json.dumps({'event':'rejected','reason':'invalid command'}),flush=True);continue
            if not task.plan_success and name not in ('observe','finish'):
                print(json.dumps({'event':'rejected','reason':'executor unavailable; only observe or finish allowed'}),flush=True)
                continue
            eval_log['manual_commands'].append(cmd)
            if name=='finish':break
            try:
                if name=='pull_block_closer':
                    stage(name,lambda:pull_fresh_block_closer(task,arm,pull_distance=cmd['distance_m'],diagnostics=eval_log['pull_diagnostics']))
                elif name=='wait_stable': stage(name,lambda:wait_for_block_stability(task,diagnostics=eval_log['wait_diagnostics']))
                elif name=='observe':pass
                elif name=='vertical_grasp': stage(name,lambda:grasp_horizontal_block(task,arm,grasp_mode='vertical_search',diagnostics=eval_log['vertical_grasp_diagnostics']))
                elif name=='lift': stage(name,lambda:validation.lift(task,'handover_block',arm))
                elif name=='handover': stage(name,lambda:expert.handover(task,arm,arm.opposite))
                elif name=='place': stage(name,lambda:expert.place(task,arm,arm.opposite))
                path=snapshot();print(json.dumps({'event':'await_action','last_command':name,'status':'returned',
                                                  'image':str(path),'physics_step':scene.steps,'simulation':'paused'}),flush=True)
            except Exception as exc:
                path=snapshot(); print(json.dumps({'event':'action_stopped','last_command':name,
                                                   'image':str(path),'physics_step':scene.steps,'simulation':'paused'}),flush=True)
                eval_log.setdefault('action_errors',[]).append({'command':name, 'error':f'{type(exc).__name__}: {exc}', 'traceback':traceback.format_exc()})
                continue
    except Exception as exc:
        eval_log['error']=f'{type(exc).__name__}: {exc}';eval_log['traceback']=traceback.format_exc()
        print(json.dumps({'event':'setup_stopped','message':'Unable to reach observation pose or initialize episode'}),flush=True)
    finally:
        eval_log['elapsed_seconds']=round(time.monotonic()-t0,3)
        if task is not None:
            try:eval_log['task_success']=bool(task.check_success())
            except Exception as exc:eval_log['scoring_error']=str(exc)
        if scene is not None:
            scene.label='EPISODE END'
            for _ in range(10):scene.capture()
            eval_log['physics_steps']=scene.steps;eval_log['frames']=scene.frames;scene.close_video();task.scene=scene.scene
        if task is not None:task.close_env()
        (OUT/'evaluator.json').write_text(json.dumps(eval_log,indent=2,ensure_ascii=False)+'\n')
        if (OUT/'raw.mp4').exists():
            subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(OUT/'raw.mp4'),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'episode.mp4')],check=True)
        # Observer-only enlarged crop; never an input to the high-level policy.
        if (OUT/'episode.mp4').exists():
            subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(OUT/'episode.mp4'),
                '-vf','crop=200:150:440:60,scale=800:600', '-c:v','libx264','-pix_fmt','yuv420p',
                str(OUT/'diagnostic_observer_crop.mp4')],check=True)
        print(json.dumps({'event':'episode_finished','video':str(OUT/'episode.mp4')}),flush=True)
if __name__=='__main__':main()
