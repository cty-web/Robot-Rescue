from pathlib import Path
import math, json, csv, subprocess, zipfile
root=Path(__file__).resolve().parent
bin_dir=root.parents[2]/'.runtime/robotwin/bin'
rows=[]
files=[]
for angle in [0,30,60,90]:
    d=root/f'angle_{angle:03d}'/'seed_3'
    if not (d/'result.json').exists(): continue
    r=json.loads((d/'result.json').read_text())
    events=json.loads((d/'grip_check.json').read_text())
    last=r['skills'][-1]
    video=d/'episode.mp4'
    assert r['disturbance']['yaw_deg']==angle
    subprocess.run([bin_dir/'ffmpeg','-v','error','-xerror','-i',video,'-f','null','-'],check=True)
    frames=int(subprocess.check_output([bin_dir/'ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',video]))
    assert frames==r['video_frames'] and frames>0
    assert events[0]['action']['skill']=='small_end_grasp'
    pull=events[1] if len(events)>1 and events[1]['action']['skill']=='pull_toward_camera' else None
    def displacement(e):
        return round(100*math.dist(e['before']['box'][:2],e['after']['box'][:2]),2) if e else None
    grasp=next((e for e in events if e['action']['skill']=='grasp'),None)
    row=dict(small_end_bilateral=events[0]['after']['bilateral'],pull_xy_cm=displacement(pull),
             pull_delta_y_cm=round((pull['after']['box'][1]-pull['before']['box'][1])*100,2) if pull else None,
             grasp_start_xy_m=grasp['before']['box'][:2] if grasp else None,
             angle_deg=angle,measured_deg=round(events[0]['x_angle_deg'],4),seed=r['seed'],task_success=r['task_success'],last_skill=last['action']['skill'],error=last['action'].get('error',''),stop_reason=r['stop_reason'],extra_recoveries=r['recoveries']-1,place_yaw_deg=last.get('place_planning',{}).get('selected_yaw_deg'),physics_steps=r['physics_steps'],video_frames=frames,video=str(video.relative_to(root)))
    print(row)
    rows.append(row)
    files.extend([video,d/'result.json',d/'grip_check.json',root/f'{angle}.log'])
if len(rows)==4:
    with (root/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    data=dict(seed=3,initial_xy_m=[-.20,.20],grasp_contact='side',small_end_pitch_deg=20,pull_m=.15,max_extra_recoveries=1,controller_counts_prefix_as_one_recovery=True,visual_monitor=False,scoring='native task.check_success()',successes=sum(r['task_success'] is True for r in rows),episodes=rows)
    (root/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(root/'far_small_end_sweep.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files+[root/'summary.csv',root/'summary.json',root/'run.py',root/'run.sh',root/'summarize.py']:
            z.write(f,f.relative_to(root))
    with zipfile.ZipFile(root/'far_small_end_sweep.zip') as z: assert z.testzip() is None
