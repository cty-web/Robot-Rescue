import cv2, csv, json, numpy as np, subprocess, imageio_ffmpeg
from pathlib import Path
root=Path(__file__).resolve().parent
baseline=root.parent/'九宫格_20261214'
rows=[]
clips=[]
for folder in [baseline,root]:
    for deg in [0,45,90]:
        name=f'far_{deg:02d}'
        p=folder/name
        assert (p/'initial.json').read_bytes()==(baseline/name/'initial.json').read_bytes()
        d=json.loads((p/'result.json').read_text())
        stages=d['stages']
        score=d.get('evaluator',{}).get('task_success')
        status=('PASS' if score else 'FAIL') if score is not None else 'STOP '+stages[-1]['name'].replace('pull_toward_camera','pull')
        cap=cv2.VideoCapture(str(p/'episode.mp4')) if d['physics_steps'] else None
        def still(item):
            return cv2.imread(str(p/item['path']))
        frames=[still(stages[0]['frames'][0])]
        while cap is not None:
            ok,im=cap.read()
            if not ok:break
            frames.append(im)
        if cap is not None:cap.release()
        assert len(frames)-1==d['physics_steps']//25
        frames.append(still(stages[-1]['frames'][-1]))
        if not d["physics_steps"]:status="NO MOTION"
        clips.append((frames,stages,status,deg))
        row=dict(angle=deg,method='original' if folder==baseline else 'new',status=status,steps=d['physics_steps'])
        if folder==root:
            row['feedback']=' | '.join(k['name']+' '+k.get('error','OK') for k in stages)
            row['branch']=d.get('branch','')
            last=stages[-1]['diagnostics_after']
            row['end_z_cm']=round(last['bottle'][2]*100,2)
            row['end_x_cm']=round(last['bottle'][0]*100,2)
            row['end_tilt_deg']=round(np.degrees(np.arccos(np.clip(last['axis'][2],-1,1))),2)
        rows.append(row)
        print(row)
with (root/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
n=max(len(c[0]) for c in clips)
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1440x800','-r','10','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'comparison.mp4')],stdin=subprocess.PIPE)
for t in range(-5,n+15):
    canvas=np.full((800,1440,3),(33,24,17),np.uint8)
    for i,(frames,stages,status,deg) in enumerate(clips):
        x,y=i%3*480,i//3*400
        canvas[y+40:y+400,x:x+480]=cv2.resize(frames[max(0,min(t,len(frames)-1))],(480,360))
        label=('Original' if i<3 else 'New skills')+f'   /   {deg} deg'
        cv2.putText(canvas,label,(x+10,y+27),0,.64,(245,245,245),1,cv2.LINE_AA)
        done=t>=len(frames)-1
        text=status if done else next(s['name'] for s in stages if s['end_step']>=t*25)
        color=((125,235,135) if status=='PASS' else (110,145,255)) if done else (245,215,110)
        cv2.putText(canvas,text.replace("pull_toward_camera","pull"),(x+270,y+27),0,.49,color,2,cv2.LINE_AA)
    proc.stdin.write(canvas.tobytes())
proc.stdin.close()
assert proc.wait()==0
cap=cv2.VideoCapture(str(root/'comparison.mp4'))
assert sum(1 for _ in iter(cap.grab,False))==n+20
cap.release()
