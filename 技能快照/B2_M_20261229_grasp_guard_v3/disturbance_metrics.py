"""Post-episode scoring of blind disturbance judgments, never model input."""
import json
from pathlib import Path
from disturbance_probe import valid_prediction

GROUPS = {'G1': 'release', 'G2': 'blackout', 'G3': 'offset'}


def read_predictions(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if any(not isinstance(row, dict) or row.get('periodic') is not True
               or type(row.get('step')) is not int or not isinstance(row.get('frame_steps'), list)
               or any(type(s) is not int for s in row['frame_steps']) for row in rows):
            return None
        if any(a['step'] >= b['step'] for a, b in zip(rows, rows[1:])):
            return None
        return rows
    except (OSError, ValueError, TypeError):
        return None


def score_episode(result, predictions, group=None):
    """Return explicit nulls for ineligible or unverifiable episodes."""
    base = {'status': None, 'detected': None, 'type_correct': None, 'first_detection_step': None}
    if (not isinstance(result, dict) or not result.get('stop_reason') or predictions is None
            or result['stop_reason'] in ('executor_error', 'initialization_or_runner_error')):
        return dict(base, status='missing_log')
    block = result.get('block_disturbance')
    release = result.get('gripper_release')
    if group is None and not release and not block:
        if not predictions or any(not valid_prediction(p.get('prediction')) for p in predictions):
            return dict(base, status='missing_log')
        return dict(base, status='normal', false_alarm=any(p['prediction']['detected'] is True for p in predictions))
    if group is None:
        group = 'G1' if release else (block or {}).get('case', {}).get('group')
    if group not in GROUPS:
        return dict(base, status='missing_log')
    report = release if group == 'G1' else block
    if not isinstance(report, dict) or type(report.get('triggers')) is not int:
        return dict(base, status='missing_log')
    if report['triggers'] == 0:
        return dict(base, status='not_triggered')
    if group == 'G1':
        attempts = report.get('attempts')
        if not isinstance(attempts, list):
            return dict(base, status='missing_log')
        actual = [a for a in attempts if isinstance(a, dict) and a.get('applied_steps', 0) > 0]
        if not actual or type(actual[0].get('trigger_step')) is not int:
            return dict(base, status='missing_log')
        trigger = actual[0]['trigger_step']
        # Release is applied while advancing from trigger to trigger+1.
        eligible = [p for p in predictions if p['step'] > trigger][:2]
    elif group == 'G3':
        trigger = report.get('trigger_step')
        if type(trigger) is not int:
            return dict(base, status='missing_log')
        eligible = [p for p in predictions if p['step'] > trigger][:2]
    else:
        masked = report.get('masked_samples')
        if not isinstance(masked, list) or any(not isinstance(x, dict) or type(x.get('step')) is not int for x in masked):
            return dict(base, status='missing_log')
        steps = {x['step'] for x in masked}
        eligible = [p for p in predictions if steps.intersection(p['frame_steps'])]
    if not eligible:
        return dict(base, status='no_observation')
    if any(not valid_prediction(p.get('prediction')) for p in eligible):
        return dict(base, status='missing_log')
    detected = next((p for p in eligible if p['prediction']['detected'] is True), None)
    return dict(base, status='scored', detected=detected is not None,
                type_correct=bool(detected and detected['prediction']['type'] == GROUPS[group]),
                first_detection_step=detected['step'] if detected else None)


def summarize(runs):
    summary = {}
    for method in ('B2', 'M'):
        rows = [r['disturbance_metrics'] for r in runs if r.get('method') == method and 'disturbance_metrics' in r]
        scored = [r for r in rows if r['status'] == 'scored']
        normal = [r for r in rows if r['status'] == 'normal']
        detected = sum(r['detected'] for r in scored)
        correct = sum(r['type_correct'] for r in scored)
        ratio = lambda n, d: n / d if d else None
        summary[method] = dict(scored=len(scored), detected=detected, type_correct=correct,
            detection_rate=ratio(detected, len(scored)), type_accuracy=ratio(correct, len(scored)),
            type_accuracy_given_detection=ratio(correct, detected), normal=len(normal),
            false_alarm_rate=ratio(sum(r['false_alarm'] for r in normal), len(normal)),
            not_triggered=sum(r['status'] == 'not_triggered' for r in rows),
            no_observation=sum(r['status'] == 'no_observation' for r in rows),
            missing_log=sum(r['status'] == 'missing_log' for r in rows))
    return summary
