"""Replay local saved observations through both model input paths without an API call."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'stage_validation/multiframe_architecture'))
from high_level import DeepSeekMonitor
from observation_policy import METHODS, model_frames, validate_observation
sys.path.insert(0, str(ROOT/'瓶身摆正'))
from run_interactive import comparison_observation
from run_model import model_request


class Capture:
    def complete(self, messages):
        self.messages = messages
        return json.dumps(dict(status='running',evidence='',actions=[],resume='continue')), {}


def verify(pair):
    b,m = pair
    assert b[0] == m[0]
    single, multi = (p[1]['content'] for p in pair)
    context = json.loads(single[0]['text'])
    assert context['history'] == []
    assert context == dict(json.loads(multi[0]['text']), history=[])
    assert [message['role'] for message in b] == ['system','user']
    def images(content):
        return [part for part in content if part['type']=='image_url']
    assert len(images(multi)) > 1
    assert images(single) == images(multi)[-1:]
    return len(images(multi))


def main():
    block = ROOT/'stage_validation/skill_upgrade_20261213/hook0/seed_3'
    bottle = ROOT/'瓶身摆正/掉落滚动恢复_seed8'
    client = Capture()
    monitor = DeepSeekMonitor(client=client)
    counts = {}
    history = []
    for item in json.loads((block/'result.json').read_text())['skills']:
        pair = []
        action = item['action']
        stage = action['skill']
        for method in METHODS:
            paths = model_frames([block/f for f in item['frames']],method)
            validate_observation(method,action['type'],paths)
            monitor.decide(paths,stage,action,[] if method == 'B2' else history)
            pair.append(client.messages)
        counts.setdefault('handover_block',[]).append(verify(pair))
        history.append(dict(stage=stage,action=action))
    data = json.loads((bottle/'result.json').read_text())
    history = []
    for event in data['actions']:
        selected = event['montage_frames']
        obs = dict(type='skill_completed' if event['returned'] else 'skill_failed',
                   action=event['action'], arm=event['arm'], returned=event['returned'],
                   marked_final=str(bottle/event['marked_final']))
        pair = [model_request(comparison_observation(obs,bottle,selected,method),history,method)
                for method in METHODS]
        counts.setdefault('adjust_bottle',[]).append(verify(pair))
        history.append({k:v for k,v in obs.items() if k!='marked_final'})
    for task, windows in counts.items():
        print(f'{task}: {len(windows)} replayed skill endpoints, {len(windows)} B2 images, {sum(windows)} M images')


if __name__=='__main__':
    main()
