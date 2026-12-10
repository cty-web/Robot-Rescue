import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from high_level import DeepSeekMonitor


class ModelPolicyTest(unittest.TestCase):
    def test_uncertain_policy_is_opt_in_and_preserves_raw_output(self):
        output = {'status': 'uncertain', 'evidence': 'occluded',
                  'actions': [{'skill': 'lift', 'target': 'current_target'}], 'resume': 'continue'}
        payload = json.dumps({'choices': [{'message': {'content': json.dumps(output)}}]}).encode()
        requests = []

        def urlopen(request, timeout):
            requests.append(json.loads(request.data))
            return io.BytesIO(payload)

        with tempfile.TemporaryDirectory() as directory:
            frame = Path(directory) / 'frame.png'
            frame.write_bytes(b'image')
            with patch('high_level.urllib.request.urlopen', side_effect=urlopen):
                normal = DeepSeekMonitor(api_key='test').decide([frame], 'lift', {}, [])
                model = DeepSeekMonitor(api_key='test', uncertain_log_only=True)
                restricted = model.decide([frame], 'lift', {}, [])
        self.assertEqual(normal['actions'], output['actions'])
        self.assertEqual(restricted['actions'], [])
        self.assertEqual(model.last_raw_decision, output)
        self.assertIn('阴影', requests[1]['messages'][0]['content'])
        self.assertIn('不要判断或推测夹爪是否抓稳', requests[1]['messages'][0]['content'])
        self.assertIn('actions 必须为空数组', requests[1]['messages'][0]['content'])
        self.assertNotIn('actions 必须为空数组', requests[0]['messages'][0]['content'])


if __name__ == '__main__':
    unittest.main()
