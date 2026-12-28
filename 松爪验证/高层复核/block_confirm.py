"""Extra-budget confirmation. Pause at the suspected loss and all subsequent decision boundaries."""
from block_live import InteractiveMonitor,run_episode,root,load_release
from pathlib import Path

class Review(InteractiveMonitor):
    def __init__(self):
        self.interrupted=False

    def decide(self,frames,stage,action,history):
        if action['type']=='execution_check':
            if self.interrupted or action['skill']!='handover_adjust' or action['physics_step']-action['start_step']<150:
                return dict(status='uncertain',visible_failure=False,evidence='固定回放非干预段，技能边界人工复核。',actions=[],resume='continue')
        if action['type']=='initial_observation' or (not self.interrupted and action.get('skill')=='lift' and action['type']=='skill_completed'):
            return dict(status='running',evidence='按原录像复现抓取与抬升。',actions=[],resume='continue')
        reply=super().decide(frames,stage,action,history)
        if reply.get('failure_reason')=='dropped':
            self.interrupted=True
        return reply

if __name__=='__main__':
    result=run_episode(0,Review(),Path(__file__).resolve().parent/'block_confirm',initial_disturbance=False,
                       release_config=load_release(root/'松爪验证/block.json'),
                       method='M',continuous=True,max_model_calls=220)
    print('FINISH',result['stop_reason'],result.get('task_success'),flush=True)
