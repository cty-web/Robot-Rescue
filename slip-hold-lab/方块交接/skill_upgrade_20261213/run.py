"""Native scoring only. 0 tests automatic hook, 60 tests lift recovery."""
import sys
from pathlib import Path
from functools import partial
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'multiframe_architecture'))
import controller as c
from run_far_retry import far_horizontal
angle=int(sys.argv[1])
class Monitor:
    def decide(self,frames,stage,action,history):
        print(stage,action,flush=True)
        decision=dict(status='running',resume='continue',actions=[],evidence='固定验证')
        if action['type']=='initial_observation' and angle==0:
            decision.update(status='recover',resume='retry_stage',actions=[
                dict(skill='small_end_grasp',target='current_target',approach_angle_deg=20),
                dict(skill='pull_toward_camera',target='current_target',distance_m=.15),
                dict(skill='retreat_gripper',target='current_target')])
        return decision
c.apply_final_action_policy=lambda action,decision:decision
c.disturb=partial(far_horizontal,x=-.20,y=.20 if angle==0 else .06,yaw_deg=angle)
result=c.run_episode(3,Monitor(),out/sys.argv[2])
print(result['stop_reason'],result.get('error'),result.get('task_success'),flush=True)
