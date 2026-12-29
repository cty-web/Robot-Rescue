"""Blind, optional model-output probe; simulator truth stays on the evaluator side."""
import json
from pathlib import Path

PROMPT = '''\n额外独立判断本次图像是否存在外部扰动，在原有 JSON 顶层增加 disturbance 对象：
{"detected":true或false或null,"type":"release|blackout|offset|unknown|none","evidence":"实际可见依据"}。
候选类型：意外松爪 release、图像黑屏 blackout、末端目标偏移 offset。只凭本次可见证据判断，
不得根据动作失败或恢复请求推断外部扰动。检出须提供非空可见证据；原因不明用 true/unknown，
未检出用 false/none，证据不足用 null/unknown。单帧不能推测运动历史。此字段不决定动作。'''


def valid_prediction(value):
    if not isinstance(value, dict) or set(value) != {'detected', 'type', 'evidence'}:
        return False
    d, kind, evidence = value['detected'], value['type'], value['evidence']
    if not isinstance(evidence, str):
        return False
    if d is True:
        return kind in ('release', 'blackout', 'offset', 'unknown') and bool(evidence.strip())
    if d is False:
        return kind == 'none'
    return d is None and kind == 'unknown'


class DisturbanceProbe:
    def __init__(self, client, output, method, sample_every):
        self.client, self.output, self.method, self.sample_every = client, Path(output), method, sample_every

    def complete(self, messages):
        # Copy the system message rather than mutate a caller's reusable message list.
        messages = [dict(m) for m in messages]
        messages[0]['content'] += PROMPT
        payload = json.loads(messages[-1]['content'][0]['text'])
        action = payload.get('last_action', payload.get('observation', {}))
        step = action.get('physics_step')
        periodic = action.get('periodic') is True
        count = sum(part.get('type') == 'image_url' for part in messages[-1]['content'])
        frame_steps = ([step - self.sample_every * i for i in reversed(range(count))]
                       if periodic and type(step) is int else [])
        response, usage = self.client.complete(messages)
        try:
            parsed = json.loads(response)
            if not isinstance(parsed, dict):
                raise ValueError('response must be an object')
            prediction = parsed.pop('disturbance', None)
            filtered = json.dumps(parsed, ensure_ascii=False)
        except (ValueError, TypeError):
            prediction, filtered = None, response
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'step': step, 'periodic': periodic, 'frame_steps': frame_steps,
                                'prediction': prediction, 'valid': valid_prediction(prediction)},
                               ensure_ascii=False) + '\n')
        return filtered, usage
