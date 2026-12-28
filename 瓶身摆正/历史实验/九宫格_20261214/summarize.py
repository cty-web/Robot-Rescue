import csv,json,subprocess,cv2,numpy as np,imageio_ffmpeg
from pathlib import Path
base=Path(__file__).resolve().parent
rows=[]
clips=[]
for level in ('near','mid','far'):
    for deg in (0,45,90):
        folder=base/f'{level}_{deg:02d}'
        data=json.loads((folder/'result.json').read_text())
        init=json.loads((folder/'initial.json').read_text())
        stages=data['stages']
        filename=folder/'episode.mp4'
        frames=[]
        if filename.exists():
            cap=cv2.VideoCapture(str(filename))
            while True:
                ok,frame=cap.read()
                if not ok: break
                frames.append(cv2.resize(frame,(480,360),interpolation=cv2.INTER_AREA))
            cap.release()
        assert len(frames)==data['physics_steps']//25, folder
        start=cv2.imread(str(folder/stages[0]['frames'][0]['path']))
        end=cv2.imread(str(folder/stages[-1]['frames'][-1]['path']))
        start,end=[cv2.resize(im,(480,360)) for im in (start,end)]
        success=data.get('evaluator',{}).get('task_success')
        state='PASS' if success else ('FAIL' if success is False else 'STOP @ '+stages[-1]['name'])
        dist=init['distance_m']*100
        clips.append((f'{dist:.1f} cm    {deg} deg', [start]+frames+[end], state))
        rows.append(dict(case=folder.name,distance_cm=round(dist,3),target_deg=deg,actual_deg=round(init['measured_deg'],4),
                         **dict(zip(('x_m','y_m','z_m'),init['initial_xyz_m'])),
                         **{s['name']+'_returned':s['returned'] for s in stages},
                         physics_steps=data['physics_steps'],task_success=success,stop_reason=data['stop_reason'],
                         error=data.get('error',''),video_frames=len(frames),video=str(filename.relative_to(base)) if frames else ''))
        print(folder.name,state,len(frames))
with (base/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    w.writeheader()
    w.writerows(rows)
n=max(len(c[1]) for c in clips)
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1440x1188','-r','10','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(base/'comparison.mp4')],stdin=subprocess.PIPE)
for t in range(-6,n+15):
    grid=np.full((1188,1440,3),(33,24,17),np.uint8)
    for i,(label,clip,state) in enumerate(clips):
        y,x=(i//3)*396,(i%3)*480
        grid[y+36:y+396,x:x+480]=clip[max(0,min(t,len(clip)-1))]
        cv2.putText(grid,label,(x+12,y+25),0,.68,(245,245,245),1,cv2.LINE_AA)
        if t>=len(clip)-1:
            cv2.putText(grid,state,(x+280,y+25),0,.60,(135,230,110) if state=='PASS' else (120,140,255),2,cv2.LINE_AA)
    proc.stdin.write(grid.tobytes())
proc.stdin.close()
assert proc.wait()==0
cap=cv2.VideoCapture(str(base/'comparison.mp4'))
assert sum(1 for _ in iter(cap.grab,False))==n+21
cap.release()
