"""Replay the earlier high-level drop decision. Test routing, not recognition."""
from block_live import run_episode,root,load_release
from pathlib import Path
import sys

class Replay:
    def decide(self,frames,stage,action,history):
        decision=dict(status='running',resume='continue',actions=[],evidence='fixed recovery validation',
                      visible_failure=False)
        if (action['type']=='execution_check' and action['skill']=='handover_adjust'
            and action['physics_step']==int(sys.argv[2])):
            decision.update(status='recover',visible_failure=True,failure_reason='dropped',
                            evidence='Fixed seed 0 recovery trigger')
        return decision

if __name__=='__main__':
    out=Path(__file__).resolve().parent/sys.argv[1]
    d=run_episode(0,Replay(),out,initial_disturbance=False,continuous=True,max_model_calls=220,
                  release_config=load_release(root/'松爪验证/block.json'))
    print(d['stop_reason'],d.get('task_success'),d.get('error'))
    for row in d['skills']:
        print(row['action']['skill'],row['action'].get('error'),row.get('drop_recovery',{}).get('route'),row.get('drop_recovery',{}).get('fallback'))
