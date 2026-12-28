from pathlib import Path
import json,itertools,collections,csv,cv2
p=Path(__file__).resolve().parent/'far_00'
rows=list(map(json.loads,(p/'motion.jsonl').read_text().splitlines()))
result=json.loads((p/'result.json').read_text())
assert len(result['stages'])==1
assert (p/'initial.json').read_bytes()==(p.parents[1]/'单指钩拉_20261214/far_00/initial.json').read_bytes()
print(result.get('pivot_plan'),result.get('error'))
print('peak',max(rows,key=lambda a:abs(a['yaw']))['yaw'])
with (p/'summary.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['阶段','结束步数','水平角度','瓶底向相机移动cm','瓶身向相机移动cm','瓶口向相机移动cm','左指7接触步数','左指8接触步数'])
 for k,g in itertools.groupby(rows,key=lambda a:a['phase']):
  group=list(g)
  last=group[-1]
  hits=collections.Counter(j for row in group for j in row['contacts'])
  line=[k,last['step'],round(last['yaw'],3),*[round((rows[0][part][1]-last[part][1])*100,3) for part in ('bottom','xyz','cap')],hits['fl_link7'],hits['fl_link8']]
  print(line)
  w.writerow(line)
if result.get('video'):
 cap=cv2.VideoCapture(str(p/result['video']))
 n=sum(1 for _ in iter(cap.grab,False))
 print('frames',n)
 assert n==result['physics_steps']//25
