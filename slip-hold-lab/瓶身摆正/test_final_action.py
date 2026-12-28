import json
import unittest

from run_interactive import apply_final_command_rule, decode_command, final_action_judgment


class FinalActionTests(unittest.TestCase):
    def setUp(self):
        self.final = {'action': {'skill': 'adjust_to_target'}, 'returned': True}

    def test_requires_observer_evidence_and_applies_final_action_rule(self):
        with self.assertRaises(ValueError):
            final_action_judgment(self.final, None)
        report = {'obvious_failure': False, 'evidence': '瓶子离开画面，未见掉落'}
        result = final_action_judgment(self.final, report)
        self.assertEqual(result['status'], 'success')
        report = {'obvious_failure': True, 'evidence': '瓶子掉落桌面'}
        self.assertEqual(final_action_judgment(self.final, report)['status'], 'failed')

    def test_failed_executor_never_becomes_success(self):
        event = {'action': {'skill': 'adjust_to_target'}, 'returned': False}
        report = {'obvious_failure': False, 'evidence': '没有看到掉落'}
        self.assertEqual(final_action_judgment(event, report)['status'], 'failed')
        self.assertEqual(final_action_judgment(event, None)['status'], 'failed')

    def test_done_cannot_override_already_recorded_execution_failure(self):
        event = {'action': {'skill': 'adjust_to_target'}, 'returned': False}
        event['final_visual_judgment'] = final_action_judgment(event, None)
        command = decode_command(json.dumps({'done': True, 'status': 'success',
                                             'evidence': '试图标记成功'}))
        self.assertEqual(apply_final_command_rule(command, [event]), (event, None))
        self.assertEqual(command['status'], 'failed')

    def test_later_wait_or_observation_does_not_erase_failure(self):
        final = {'action': {'skill': 'adjust_to_target'}, 'returned': False}
        final['final_visual_judgment'] = final_action_judgment(final, None)
        for name in ('wait', 'move_by'):
            later = {'action': {'skill': name}, 'returned': True}
            command = {'done': True, 'status': 'success'}
            self.assertEqual(apply_final_command_rule(command, [final, later]), (final, None))
            self.assertEqual(command['status'], 'failed')

    def test_later_observation_preserves_success_without_rescoring(self):
        final = {'action': {'skill': 'adjust_to_target'}, 'returned': True}
        final['final_visual_judgment'] = final_action_judgment(
            final, {'obvious_failure': False, 'evidence': '未见掉落'})
        later = {'action': {'skill': 'wait'}, 'returned': True}
        command = {'done': True, 'status': 'uncertain'}
        self.assertEqual(apply_final_command_rule(command, [final, later]), (final, None))
        self.assertEqual(command['status'], 'success')

    def test_no_final_action_cannot_claim_success(self):
        command = {'done': True, 'status': 'success'}
        with self.assertRaises(ValueError):
            apply_final_command_rule(command, [{'action': {'skill': 'wait'}, 'returned': True}])
        command = {'done': True}
        self.assertEqual(apply_final_command_rule(command, []), (None, None))
        self.assertEqual(command['status'], 'uncertain')

    def test_new_adjust_action_replaces_earlier_failure(self):
        old = {'action': {'skill': 'adjust_to_target'}, 'returned': False}
        old['final_visual_judgment'] = final_action_judgment(old, None)
        new = {'action': {'skill': 'adjust_to_target'}, 'returned': True}
        command = {'done': True, 'final_visual_observation':
                   {'obvious_failure': False, 'evidence': '未见掉落'}}
        event, judgment = apply_final_command_rule(command, [old, new])
        self.assertIs(event, new)
        self.assertEqual(judgment['status'], 'success')
        self.assertEqual(command['status'], 'success')

    def test_rule_does_not_apply_to_other_skills(self):
        lift = {'action': {'skill': 'lift'}, 'returned': True}
        self.assertIsNone(final_action_judgment(lift, None))
        with self.assertRaises(ValueError):
            final_action_judgment(lift, {'obvious_failure': False, 'evidence': '没有掉落'})

    def test_rejects_non_boolean_or_missing_visual_evidence(self):
        for report in ({'obvious_failure': None, 'evidence': '没看清'},
                       {'obvious_failure': False, 'evidence': ''},
                       {'evidence': '未见掉落'}):
            with self.subTest(report=report), self.assertRaises(ValueError):
                final_action_judgment(self.final, report)

    def test_final_report_can_be_sent_with_stop_or_next_skill(self):
        report = {'obvious_failure': False, 'evidence': '未见明显掉落'}
        done = decode_command(json.dumps({'done': True, 'final_visual_observation': report}))
        self.assertEqual(done['final_visual_observation'], report)
        action = decode_command(json.dumps({'arm': 'left', 'actions': [{'skill': 'wait'}],
                                            'final_visual_observation': report}))
        self.assertEqual(action['final_visual_observation'], report)


if __name__ == '__main__':
    unittest.main()
