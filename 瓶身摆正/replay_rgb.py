"""Replay public RGB samples only. Historical visual labels are used after inference."""
from pathlib import Path
import json,csv,collections
from rgb_motion import analyze


def replay(root):
    for path in sorted(root.glob('*/result.json'))+sorted(root.glob('*/*/result.json')):
        data=json.loads(path.read_text())
        labels=iter([r['observation']['motion'] for r in data.get('rolling_recovery',[]) if r.get('observation')])
        for i,e in enumerate(data.get('actions',data.get('stages',[])),1):
            skill=e.get('action',{}).get('skill',e.get('name'))
            if skill=='adjust':skill='adjust_to_target'
            if not e.get('frames') or not e.get('returned'):continue
            cue=analyze(path.parent,e['frames'],skill)
            if not cue: continue
            label=e.get('observation',{}).get('motion','')
            if skill=='wait' and not label:label=next(labels,'')
            yield [str(path.parent.relative_to(root)),i,skill,label,cue.get('motion',cue.get('drop')),
                   cue['reason'],cue.get('peak_flow_px',''),cue.get('relative_down_px','')]


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    rows=list(replay(root))
    with (root/'多帧离线复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['实验','动作序号','技能','历史视觉判断','RGB提示','依据','特征位移px','相对下移px'])
        w.writerows(rows)
    print(collections.Counter((s,ref,out) for _,_,s,ref,out,*_ in rows))
    for r in rows:
        if r[3] and r[3]!=r[4] or r[4]=='suspected':print(r)
