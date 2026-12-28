"""Repeat the recorded arm/skills. Interactive loss detection and recovery, no VLM."""
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
root=here.parents[1]
method=sys.argv[1]
out=here/('bottle_'+method)
args=[sys.executable,'-u',str(root/'瓶身摆正/run_interactive.py'),'--method',method,
      '--seed','8','--output',str(out),'--release-config',str(root/'松爪验证/bottle.json')]
proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,cwd=root/'RoboTwin')
interrupted=False
try:
    for line in proc.stdout:
        if line.startswith('OBSERVATION '):
            obs=json.loads(line.split(' ',1)[1])
        elif line.startswith('WAIT_FOR_JSON'):
            kind=obs['type']
            skill=obs.get('action',{}).get('skill')
            if kind=='execution_check' and (skill!='adjust_to_target' or interrupted):
                cmd=dict(status='uncertain',visible_failure=False,evidence='非干预段，等待技能结束时复核。',actions=[])
            elif method=='M' and not interrupted and kind!='execution_check' and (skill is None or (obs.get('returned') and skill in ('grasp','lift'))):
                name={None:'grasp','grasp':'lift','lift':'adjust_to_target'}[skill]
                cmd=dict(arm='right',actions=[dict(skill=name,target='current_target')],evidence='复现固定动作前缀。')
            else:
                print('OBSERVATION '+json.dumps(obs,ensure_ascii=False),flush=True)
                answer=sys.stdin.readline()
                if not answer:
                    break
                cmd=json.loads(answer)
                interrupted |= cmd.get('status')=='recover' or cmd.get('start_rolling_recovery',False)
            proc.stdin.write(json.dumps(cmd)+'\n')
            proc.stdin.flush()
        else:
            print(line.strip(),flush=True)
finally:
    proc.stdin.close()
    proc.wait()
sys.exit(proc.returncode)
