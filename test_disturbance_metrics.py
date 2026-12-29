import json
from pathlib import Path
import tempfile
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

from disturbance_metrics import read_predictions, score_episode, summarize
from disturbance_probe import DisturbanceProbe


def row(step, detected=False, kind='none', evidence='', frames=None):
    return {'step': step, 'periodic': True, 'frame_steps': frames or [step],
            'prediction': {'detected': detected, 'type': kind, 'evidence': evidence}}


def release(trigger=450):
    return {'stop_reason': 'task_success', 'gripper_release': {'triggers': 1,
        'attempts': [{'trigger_step': trigger, 'applied_steps': 1}]}}


class MetricsTest(unittest.TestCase):
    def test_first_detection_and_shared_denominator(self):
        predictions = [row(400), row(800, True, 'offset', '偏移'), row(1200, True, 'release', '松爪')]
        result = score_episode(release(), predictions, 'G1')
        self.assertEqual((result['detected'], result['type_correct'], result['first_detection_step']), (True, False, 800))
        missed = score_episode(release(), [row(800), row(1200), row(1600, True, 'release', '松爪')], 'G1')
        summary = summarize([{'method': 'M', 'disturbance_metrics': r} for r in (result, missed)])['M']
        self.assertEqual((summary['detection_rate'], summary['type_accuracy'], summary['type_accuracy_given_detection']), (.5, 0, 0))

    def test_blackout_input_frames_define_opportunity(self):
        result = {'stop_reason': 'done', 'block_disturbance': {'triggers': 1, 'masked_samples': [{'step': 500}, {'step': 600}]}}
        self.assertEqual(score_episode(result, [row(800, frames=[800])], 'G2')['status'], 'no_observation')
        scored = score_episode(result, [row(800, True, 'blackout', '黑屏', [500, 600, 700, 800])], 'G2')
        self.assertTrue(scored['type_correct'])

    def test_offset_not_triggered_invalid_and_missing(self):
        block = {'stop_reason': 'done', 'block_disturbance': {'triggers': 1, 'trigger_step': 800}}
        self.assertEqual(score_episode(block, [row(800), row(1200, True, 'offset', '偏移')], 'G3')['first_detection_step'], 1200)
        block['block_disturbance']['triggers'] = 0
        self.assertEqual(score_episode(block, [row(800)], 'G3')['status'], 'not_triggered')
        self.assertEqual(score_episode(release(), [row(800, True, 'release', '')], 'G1')['status'], 'missing_log')
        self.assertEqual(score_episode(release(), None, 'G1')['status'], 'missing_log')

    def test_normal_false_alarms_and_empty_denominators(self):
        r = score_episode({'stop_reason': 'done'}, [row(400, True, 'unknown', '可见异常')])
        summary = summarize([{'method': 'B2', 'disturbance_metrics': r}])['B2']
        self.assertEqual(summary['false_alarm_rate'], 1)
        self.assertIsNone(summary['detection_rate'])
        self.assertIsNone(summary['type_accuracy'])

    def test_probe_filters_prediction_and_logs_actual_window(self):
        class Client:
            def complete(self, messages):
                self.messages = messages
                return json.dumps({'status': 'running', 'disturbance': {'detected': True,
                    'type': 'blackout', 'evidence': '黑屏'}}), {'calls': 1}
        with tempfile.TemporaryDirectory() as tmp:
            client = Client()
            path = Path(tmp) / 'prediction.jsonl'
            probe = DisturbanceProbe(client, path, 'M', 100)
            messages = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': [
                {'type': 'text', 'text': json.dumps({'last_action': {'periodic': True, 'physics_step': 800}})},
                *[{'type': 'image_url', 'image_url': {'url': 'data'}} for _ in range(4)]]}]
            response, usage = probe.complete(messages)
            self.assertNotIn('disturbance', json.loads(response))
            self.assertEqual(messages[0]['content'], 'system')
            self.assertIn('disturbance', client.messages[0]['content'])
            self.assertEqual(read_predictions(path)[0]['frame_steps'], [500, 600, 700, 800])
            self.assertEqual(usage, {'calls': 1})

    def test_corrupt_log_is_not_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad'
            path.write_text('{broken', encoding='utf-8')
            self.assertIsNone(read_predictions(path))

    def test_pair_entry_writes_scores_for_both_methods(self):
        import run_b2_m
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'
            config = Path(tmp) / 'release.json'
            config.write_text(json.dumps({'skill': 'lift', 'arm': 'left', 'trigger_step': 2}))
            argv = ['run_b2_m.py', '--task', 'adjust_bottle', '--seeds', '8', '--output', str(out),
                    '--release-config', str(config), '--disturbance-metrics']
            def fake(command, cwd):
                self.assertIn('--disturbance-metrics', command)
                folder = Path(command[command.index('--output') + 1])
                folder.mkdir(parents=True)
                (folder / 'result.json').write_text(json.dumps(release()))
                (folder / 'disturbance_predictions.jsonl').write_text(
                    json.dumps(row(800, True, 'release', '松爪')) + '\n')
                return SimpleNamespace(returncode=0)
            with patch.object(run_b2_m.subprocess, 'run', fake), patch.object(sys, 'argv', argv):
                self.assertEqual(run_b2_m.main(), 0)
            manifest = json.loads((out / 'comparison.json').read_text())
            for method in ('B2', 'M'):
                self.assertEqual(manifest['disturbance_summary'][method]['detection_rate'], 1)
                self.assertEqual(manifest['disturbance_summary'][method]['type_accuracy'], 1)


if __name__ == '__main__':
    unittest.main()
