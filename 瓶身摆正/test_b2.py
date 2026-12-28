import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import run_model
import run_interactive
from run_interactive import comparison_observation


class BottlePairTest(unittest.TestCase):
    def test_only_marked_skill_end_images(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            samples = [{'path':f'{i}.png', 'step':i*50} for i in range(4)]
            for i, item in enumerate(samples):
                (d/item['path']).write_bytes(bytes([i]))
            (d/'last.png').write_bytes(b'marked')
            for kind in ('skill_completed','skill_failed'):
                obs = dict(type=kind, montage='hidden.png',frame_steps=[0,50,100,150])
                obs.update(marked_final=str(d/'last.png'), action=dict(skill='wait'))
                requests = []
                for method in ('B2','M'):
                    current = comparison_observation(obs, d, samples, method)
                    self.assertNotIn('montage',current)
                    requests.append(run_model.model_request(current,[],method))
                b,m = requests
                self.assertEqual(b[0],m[0])
                single,multi = b[1]['content'],m[1]['content']
                self.assertEqual(len(multi),5)
                self.assertEqual(single,[multi[0],multi[-1]])
                self.assertNotIn('input_frames',json.loads(single[0]['text'])['observation'])
                self.assertEqual(single[-1],run_model.image_part(d/'last.png'))
                msg = run_model.model_request(dict(type=kind,input_frames=[d/'last.png']),
                                              [{'evidence':'previous'}], 'B2')
                self.assertEqual(json.loads(msg[1]['content'][0]['text'])['history'], [])

    def test_periodic_progress_uses_same_current_frame(self):
        samples = [dict(path=f'{step}.png', step=step) for step in (100,200,300,400)]
        obs = dict(type='execution_check', periodic=True, physics_step=400)
        b, m = [comparison_observation(obs, Path('.'), samples, method)
                for method in ('B2','M')]
        self.assertEqual(b['input_frames'], ['400.png'])
        self.assertEqual(m['input_frames'], [item['path'] for item in samples])

    def test_b2_rejects_multiframe_protocol(self):
        with self.assertRaises(ValueError):
            run_model.model_request(dict(type='skill_completed',input_frames=['a.png','b.png']),[], 'B2')

    def test_b2_controller_emits_one_endpoint_per_skill(self):
        task = MagicMock(qpose_tag=1)
        task.cameras.get_rgb.return_value = {'head_camera': {'rgb': np.zeros((60,120,3),dtype=np.uint8)}}
        task.check_success.return_value = False
        modules = {'envs.adjust_bottle': SimpleNamespace(adjust_bottle=lambda: task),
                   'envs.utils': SimpleNamespace(ArmTag=str)}

        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def execute(self, action):
                for _ in range(8):
                    task.scene.step()
                if action['skill'] == 'lift':
                    raise run_interactive.SkillExecutionError()

        commands = [dict(arm='right',actions=[dict(skill='lift',target='current_target')]),
                    dict(done=True,status='uncertain')]
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)/'result'
            argv = ['run_interactive.py','--boundary-only','--method','B2','--seed','8','--output',str(folder),
                    '--sample-every','2','--max-actions','2']
            with patch.dict(sys.modules, modules), patch.object(run_interactive,'SkillExecutor',Executor), \
                 patch.object(sys,'argv',argv), contextlib.redirect_stdout(output), \
                 patch.object(sys,'stdin',io.StringIO(''.join(json.dumps(x)+'\n' for x in commands))):
                self.assertEqual(run_interactive.main(),0,output.getvalue())
            record = json.loads((folder/'result.json').read_text())
            self.assertFalse(record['continuous'])
            self.assertEqual(record['initial_input_frames'],[])
            self.assertEqual(output.getvalue().count('WAIT_FOR_JSON'),2)
            obs = [json.loads(line.split(' ',1)[1]) for line in output.getvalue().splitlines()
                   if line.startswith('OBSERVATION ')]
            self.assertEqual([(o['type'],o['action']['skill'],o['end_step']) for o in obs],
                             [('skill_completed','grasp',14),('skill_failed','lift',22)])
            for event, request in zip(record['actions'],obs):
                self.assertNotIn('checks',event)
                self.assertEqual(request['input_frames'],[str(folder/event['marked_final'])])
