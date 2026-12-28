import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[2]/'RoboTwin'))
from envs._base_task import Base_Task, sapien, t3d
def mat(p):
    return t3d.quaternions.quat2mat(p[3:])
def angle(a,b):
    return np.rad2deg(np.arccos(np.clip((np.trace(a.T@b)-1)/2,-1,1)))
def target(d):
    e,b=d['ee'],d['bottle']
    obj=sapien.Pose(b[:3],b[3:])
    actor=SimpleNamespace(get_pose=lambda:obj,get_functional_point=lambda *a:obj)
    task=SimpleNamespace(plan_success=True,robot=SimpleNamespace(get_left_ee_pose=lambda:e))
    return Base_Task.get_place_pose(task,actor,'left',[-.25,-.12,.95,0,1,0,0],functional_point_id=0,pre_dis=0.)
for deg in (45,90):
    m=root/f'mid_{deg}'
    if not (m/'before_adjust.json').exists():continue
    assert (m/'initial.json').read_bytes()==(root.parent/'九宫格_20261214'/m.name/'initial.json').read_bytes()
    mid=json.loads((m/'before_adjust.json').read_text())
    far=json.loads((root.parent/'回撤14cm_20261214'/f'far_{deg}'/'result.json').read_text())['stages'][2]['diagnostics_after']
    print(deg)
    for d in [mid,far]:
        d['target']=target(d)
        print('bottle,ee,target cm',*[np.round(np.array(d[k][:3])*100,2) for k in ('bottle','ee','target')], 'tilt', np.degrees(np.arccos(-mat(d['ee'])[2,0])))
    for k in ['bottle','ee','target']:
        print(k,'cm',np.linalg.norm(np.subtract(mid[k][:3],far[k][:3]))*100,'deg', angle(mat(mid[k]),mat(far[k])))
    print('relative angle',angle(*[mat(d['bottle']).T@mat(d['ee']) for d in (mid,far)]))
