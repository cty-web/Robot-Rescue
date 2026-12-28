from pathlib import Path
import json, csv, subprocess, zipfile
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
    row=dict(angle_deg=angle,measured_deg=round(events[0]['x_angle_deg'],4),seed=r['seed'],task_success=r['task_success'],last_skill=last['action']['skill'],error=last['action'].get('error',''),stop_reason=r['stop_reason'],recoveries=r['recoveries'],place_yaw_deg=last.get('place_planning',{}).get('selected_yaw_deg'),physics_steps=r['physics_steps'],video_frames=frames,video=str(video.relative_to(root)))
    print(row)
    rows.append(row)
    files.extend([video,d/'result.json',d/'grip_check.json',root/f'{angle}.log'])
if len(rows)==4:
    with (root/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    data=dict(seed=3,initial_xy_m=[-.20,.06],grasp_contact='side',max_recoveries=1,visual_monitor=False,scoring='native task.check_success()',successes=sum(r['task_success'] is True for r in rows),episodes=rows)
    (root/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(root/'angle_sweep.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files+[root/'summary.csv',root/'summary.json',root/'run.py',root/'run.sh',root/'summarize.py']:
            z.write(f,f.relative_to(root))
    with zipfile.ZipFile(root/'angle_sweep.zip') as z: assert z.testzip() is None
