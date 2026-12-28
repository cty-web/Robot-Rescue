"""Local transport smoke check. No inference, no external calls."""
import hashlib
import json


class Probe:
    def complete(self, messages):
        content = messages[1]['content']
        payload = json.loads(content[0]['text'])
        images = [v['image_url']['url'] for v in content if v['type']=='image_url']
        assert all('evidence' not in h for h in payload['history'])
        stats = dict(images=len(images), last=hashlib.sha256(images[-1].encode()).hexdigest(),
                     context=hashlib.sha256((messages[0]['content']+content[0]['text']).encode()).hexdigest())
        if 'observation' in payload:
            if payload['observation']['type']=='initial_observation':
                answer = dict(arm='left', actions=[dict(skill='wait',steps=125)])
            else:
                answer = dict(done=True,status='uncertain',evidence='transport check')
        else:
            answer = dict(status='running' if payload['stage']=='initial' else 'failed',
                          evidence='transport check', actions=[], resume='continue')
        return json.dumps(answer), stats


def create_client(config):
    return Probe()
