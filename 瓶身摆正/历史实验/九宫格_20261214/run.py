import sys, json, math, subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent.parent))
levels=dict(near=-.14,mid=0.,far=.14)

def run(level,deg):
    import run_multiframe_fixed as fixed
    from envs.adjust_bottle import adjust_bottle
    from envs.utils import rand_create_actor
    import numpy as np
    out=root/f"{level}_{deg:02}"
    data=json.loads((fixed.ROBOTWIN/'assets/objects/001_bottle/model_data13.json').read_text())
    offset=data["functional_matrix"][0][1][3]*data["scale"][1]
    a=math.radians(deg)
    yaw=a-math.pi/2
    x,y=-.12,levels[level]
    class GridBottle(adjust_bottle):
        def load_actors(self):
            self.model_id,self.qpose_tag=13,0
            self.bottle=rand_create_actor(self,modelname="001_bottle",model_id=13,convex=True,
                xlim=[x-offset*math.cos(a)],ylim=[y-offset*math.sin(a)],zlim=[.776],
                qpos=[math.cos(yaw/2),0,0,math.sin(yaw/2)])
            self.delay(4)
            self.add_prohibit_area(self.bottle,padding=.15)
            self.left_target_pose=[-.25,-.12,.95,0,1,0,0]
            self.right_target_pose=[.25,-.12,.95,0,1,0,0]
        def setup_demo(self,**kw):
            super().setup_demo(**kw)
            c=self.cameras
            cam=c.static_camera_list[c.head_camera_id].get_pose().p
            p=np.array(self.bottle.get_functional_point(0)[:3])
            axis=self.bottle.get_pose().to_transformation_matrix()[:3,1]
            info=dict(level=level,model_id=13,xy_m=[x,y],angle_deg=deg,camera_m=cam.tolist(),
                      initial_xyz_m=p.tolist(),distance_m=float(np.linalg.norm(p-cam)),
                      measured_deg=math.degrees(math.atan2(axis[1],axis[0])))
            (out/'initial.json').write_text(json.dumps(info,indent=2))
    import importlib
    importlib.import_module('envs.adjust_bottle').adjust_bottle=GridBottle
    sys.argv=[sys.argv[0],'--seed','1','--output',str(out)]
    return fixed.main()

if __name__=='__main__':
    if len(sys.argv)>1:
        sys.exit(run(sys.argv[1],int(sys.argv[2])))
    for level in levels:
        for deg in (0,45,90):
            name=f"{level}_{deg:02}"
            with (root/(name+'.log')).open('x') as log:
                subprocess.run([sys.executable,str(root/'run.py'),level,str(deg)],stdout=log,stderr=subprocess.STDOUT)
            result=json.loads((root/name/'result.json').read_text())
            print(name,result.get('evaluator'),result.get('error'),flush=True)
            if not result['stages']: break
        else: continue
        break
