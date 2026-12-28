from pathlib import Path
import json,csv,itertools,sys,cv2
p=Path(sys.argv[1])
base=Path(__file__).resolve().parent.parent/'单指钩拉_20261214/far_00'
assert (base/'initial.json').read_bytes()==(p/'initial.json').read_bytes()
r=list(map(json.loads,open(p/'contacts.jsonl')))
init=r[0][2][1]
data=json.loads((p/'result.json').read_text())
with (p/'contact_summary.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['phase','start','end','both','only7','only8','neither','net_cm_from_start','max_cm_from_start'])
 for k,g in itertools.groupby(r,key=lambda x:x[3]):
  a=list(g)
  row=[k,a[0][0],a[-1][0],sum(len(set(x[1]))==2 for x in a),*[sum(set(x[1])=={'fl_link'+i} for x in a) for i in '78'],sum(not x[1] for x in a),round((init-a[-1][2][1])*100,3),round(max((init-x[2][1])*100 for x in a),3)]
  print(row)
  w.writerow(row)
cap=cv2.VideoCapture(str(p/'episode.mp4'))
assert sum(1 for _ in iter(cap.grab,False))==data['physics_steps']//25
print(data.get('error'),data.get('evaluator'))
