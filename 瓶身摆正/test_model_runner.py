import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_model


class BottleModelRunnerTests(unittest.TestCase):
    def test_observation_to_model_and_validated_command_to_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'output'
            image = out / 'initial.png'
            class FakeInput(io.StringIO):
                def close(self):
                    self.saved = self.getvalue()
                    super().close()
            class FakeProcess:
                def __init__(self, *args, **kwargs):
                    out.mkdir()
                    image.write_bytes(b'frame')
                    self.stdin = FakeInput()
                    self.stdout = iter(['OBSERVATION ' + json.dumps({'type':'initial_observation', 'input_frames':[str(image)]}) + '\n',
                                        'WAIT_FOR_JSON\n', 'RESULT {}\n'])
                    self.returncode = 0
                def wait(self, timeout=None): return 0
                def poll(self): return 0
            class Client:
                def complete(self, messages):
                    self.messages = messages
                    return json.dumps({'arm':'right','actions':[{'skill':'lift','target':'current_target'}]}), {}
            client = Client()
            with patch.object(sys, 'argv', ['run_model.py', '--seed','8','--output',str(out)]), \
                 patch.object(run_model, 'client_from_args', return_value=client), \
                 patch.object(run_model.subprocess, 'Popen', side_effect=FakeProcess) as popen, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_model.main(), 0)
            self.assertEqual(client.messages[1]['content'][1]['type'], 'image_url')
            self.assertTrue((out / 'model_decisions.jsonl').is_file())
            self.assertTrue(popen.called)

    def test_invalid_model_command_does_not_reach_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'output'
            image = out / 'initial.png'
            class FakeProcess:
                def __init__(self, *args, **kwargs):
                    out.mkdir(); image.write_bytes(b'frame')
                    self.stdin = io.StringIO()
                    self.stdout = iter(['OBSERVATION ' + json.dumps({'input_frames':[str(image)]}) + '\n','WAIT_FOR_JSON\n'])
                    self.returncode = 0
                def poll(self): return 0
                def wait(self, timeout=None): return 0
            class Client:
                def complete(self, messages): return '{"arm":"right","actions":[{"skill":"unknown"}]}', {}
            with patch.object(sys, 'argv', ['run_model.py','--seed','8','--output',str(out)]), \
                 patch.object(run_model, 'client_from_args', return_value=Client()), \
                 patch.object(run_model.subprocess, 'Popen', side_effect=FakeProcess), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run_model.main(), 1)
            self.assertFalse((out / 'model_decisions.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
