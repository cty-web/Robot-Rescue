import json,math
from pathlib import Path
for p in [Path('hook_zero_20261212'),Path('hook_center_zero_20261212')]:
 if not (p/'result.json').exists(): continue
 r=json.loads((p/'result.json').read_text())
 samples=json.loads((p/'contacts.json').read_text())
 b=r['before']['box']
 f=r['final']
 h=[(s,t) for s in samples for t in s['hits'] if 'box' in t[:2]]
 a=f['axis']
 v=dict(final_yaw_deg=math.degrees(math.atan2(a[1],a[0])),delta_cm=[100*(m-n) for m,n in zip(f['box'],b)],contact_links=sorted(set(t[0] if t[1]=='box' else t[1] for _,t in h)),contact_steps=len(set(s['step'] for s,t in h)),final_contact=samples[-1]['hits'],initial_box=b,final_box=f['box'],final_step=f['step'])
 if h:
  v.update(first_contact=h[0][1],last_contact_step=h[-1][0]['step'])
 print(p,v)
 (p/'metrics.json').write_text(json.dumps(v,indent=2))
