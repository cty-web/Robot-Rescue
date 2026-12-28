from pathlib import Path
import math,json,subprocess,zipfile
base=Path(__file__).resolve().parent
def read(d):
    p=d/'seed_3'
    r=json.loads((p/'result.json').read_text())
    g=json.loads((p/'grip_check.json').read_text())
    h=r['disturbance']['hook']
    a=g[-1]['after']
    return dict(seed=r['seed'],initial_xyz=r['disturbance']['initial_position'],yaw=r['disturbance']['yaw_deg'],steps=r['physics_steps'],success=r['task_success'],stop=r['stop_reason'],video_frames=r['video_frames'],hook_release=h['execution'][-1]['step'],post_hook_step=g[0]['before']['step'],actions=[(s['action']['skill'],s['physics_step'],s['action'].get('error')) for s in r['skills']],xy_error_mm=1000*math.dist(a['target'][:2],a['fp0'][:2]),z_error_mm=1000*abs(a['target'][2]-a['fp0'][2]),right_open=a['right_open'],reset=r['reset_during_episode'])
old=read(base.parent/'hook_full_zero_20261212')
new=read(base)
assert all(old[k]==new[k] for k in ['seed','initial_xyz','yaw'])
b=base.parents[2]/'.runtime/robotwin/bin'
v=base/'seed_3/episode.mp4'
subprocess.run([b/'ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True)
assert int(subprocess.check_output([b/'ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',v]))==new['video_frames']
delta=old['steps']-new['steps']
summary=dict(previous=old,current=new,step_difference=delta,percent_fewer=100*delta/old['steps'])
print(summary)
(base/'comparison.json').write_text(json.dumps(summary,indent=2))
with zipfile.ZipFile(base/'hook_no_return_zero.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in [base/'run.py',base/'comparison.json',v,*v.parent.glob('*.json')]:z.write(f,f.relative_to(base))
with zipfile.ZipFile(base/'hook_no_return_zero.zip') as z:assert z.testzip() is None
