import itertools,csv,cv2,json,math,collections
import numpy as np
from pathlib import Path
from transforms3d.quaternions import quat2mat
p=Path(__file__).resolve().parent/'far_00'
result=json.loads((p/'result.json').read_text())
assert len(result['stages'])==1
assert (p/'initial.json').read_bytes()==(p.parents[1]/'端部钩拉_20261215/far_00/initial.json').read_bytes()
rows=list(map(json.loads,(p/'motion.jsonl').read_text().splitlines()))
plan=result['arc_plan']
print(result.get('error'),len(plan['attempts']),plan.get('selected'))
if result.get('video'):
 cap=cv2.VideoCapture(str(p/result['video']))
 n=sum(1 for _ in iter(cap.grab,False))
 print('frames',n)
 assert n==result['physics_steps']//25
if 'selected' not in plan:quit()
def angle(v):return math.degrees(math.atan2(v[1],v[0]))
def delta(a,b):return (a-b+180)%360-180
def angles(row):
 ee=row['ee']
 r=quat2mat(ee[3:])
 tip=ee[:3]+r@np.array([.15557,-.045*plan['selected']['sign'],0.])
 return angle(r[:,0]),angle(tip-plan['pivot_m'])
base=next((angles(row) for row in reversed(rows) if row['phase']=='engage'),(0,0))
print('yaw range',min(r['yaw'] for r in rows),max(r['yaw'] for r in rows))
with (p/'summary.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['阶段','结束步数','末端朝向变化deg','估算指尖绕虚拟支点变化deg','瓶身水平角deg','瓶底向相机移动cm','瓶身向相机移动cm','瓶口向相机移动cm','左指7接触步数','左指8接触步数'])
 for k,g in itertools.groupby(rows,key=lambda a:a['phase']):
  group=list(g)
  last=group[-1]
  hits=collections.Counter(j for row in group for j in row['contacts'])
  line=[k,last['step'],*[round(delta(a,b),2) for a,b in zip(angles(last),base)],round(last['yaw'],3),*[round((rows[0][part][1]-last[part][1])*100,3) for part in ('bottom','xyz','cap')],hits['fl_link7'],hits['fl_link8']]
  print(line)
  w.writerow(line)
