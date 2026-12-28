"""Run each requested seed independently and keep its ACT output and log."""
import json
import subprocess
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
runner = out.parent / 'run_episode.py'

def save_summary():
    episodes = []
    for seed in range(1, 51):
        result_path = out / f'seed_{seed}' / 'result.json'
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        episodes.append({key: result.get(key) for key in
                         ('seed', 'stop_reason', 'task_success', 'action_count',
                          'elapsed_seconds', 'video', 'error')})
    summary = {'task': 'handover_block', 'seeds_requested': list(range(1, 51)),
               'episodes_completed': len(episodes), 'episodes': episodes}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(f'已记录 {len(episodes)}/50 个种子', flush=True)

for seed in range(1, 51):
    episode = out / f'seed_{seed}'
    if (episode / 'result.json').exists():
        continue
    with (out / 'logs' / f'seed_{seed}.log').open('w') as log:
        completed = subprocess.run([sys.executable, str(runner), '--task', 'handover_block',
                                    '--seed', str(seed), '--output', str(episode)],
                                   stdout=log, stderr=subprocess.STDOUT)
    if not (episode / 'result.json').exists():
        episode.mkdir(exist_ok=True)
        (episode / 'result.json').write_text(json.dumps({'seed': seed, 'stop_reason': 'process_error',
                                                          'exit_code': completed.returncode}, indent=2) + '\n')
    save_summary()
save_summary()
