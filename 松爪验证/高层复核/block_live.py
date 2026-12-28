"""Run the original seed 0 scene with RGB-only interactive decisions."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'stage_validation/multiframe_architecture'))
from interactive_run import InteractiveMonitor
from controller import run_episode
from gripper_release import load_release

if __name__=='__main__':
    out=Path(__file__).resolve().parent
    method=sys.argv[1]
    result=run_episode(0,InteractiveMonitor(),out/('block_'+method),initial_disturbance=False,
                       release_config=load_release(root/'松爪验证/block.json'),
                       method=method,continuous=True)
    print('FINISH',result['stop_reason'],result.get('task_success'),flush=True)
