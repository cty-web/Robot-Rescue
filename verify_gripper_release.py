"""Fixed-action GPU probes. No model requests or visual recovery decisions."""
import argparse
import json
import os
from pathlib import Path
import sys

from gripper_release import load_release

ROOT = Path(__file__).resolve().parent


def run_block(config, out):
    sys.path.insert(0, str(ROOT/'stage_validation/multiframe_architecture'))
    import controller
    from run_rotation_before_lift_scripted import FeedbackOnlyMonitor

    # Use the native scene without a second disturbance to the initial pose.
    controller.run_episode(0, FeedbackOnlyMonitor(), out, end_after_adjust=True,
                           initial_disturbance=False, release_config=load_release(config))
    return out/'seed_0'


def run_bottle(config, out):
    sys.path.insert(0, str(ROOT/'瓶身摆正'))
    import run_multiframe_fixed

    def program(stage, record):
        for skill in ('grasp','lift','adjust_to_target'):
            stage(skill, skill=dict(skill=skill, target='current_target'))

    run_multiframe_fixed.main(['--seed','8','--output',str(out),'--release-config',str(config)],
                              skill_program=program)
    return out


def verify(folder):
    data = json.loads((folder/'result.json').read_text())
    release = data['gripper_release']
    event = next((a for a in release['attempts'] if a['applied_steps']), None)
    if not event:
        raise RuntimeError(f"No release: {release['status']}, {data.get('error',data['stop_reason'])}")
    start = event['trigger_step']
    end = start + event['applied_steps']
    samples = event['samples']
    before = samples[0]
    pulse = [s for s in samples if start < s['step'] <= end]
    peak = max(pulse,key=lambda s:s['opening'])
    passed = (release['triggers']==1 and not event['truncated']
              and start-event['start_step']==release['config']['trigger_step']
              and event['applied_steps']==release['config']['duration_steps']
              and all(x > y for x,y in zip(event['override_targets'],event['nominal_targets']))
              and all(before['contacts']) and peak['opening']-before['opening'] >= .1
              and any(not any(s['contacts']) for s in pulse))
    summary = dict(passed=passed, status=release['status'], skill=release['config']['skill'],
                   arm=release['config']['arm'], start_step=event['start_step'], trigger_step=start,
                   applied_steps=event['applied_steps'], end_step=event['end_step'],
                   before=before, peak=peak, final=samples[-1],
                   first_no_contact=next((s['step'] for s in samples if not any(s['contacts'])),None),
                   first_table_contact=next((s['step'] for s in samples if s['table_contact']),None),
                   stop_reason=data['stop_reason'])
    (folder/'release_check.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
    return 0 if passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['block','bottle'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true',help='复核已有仿真记录，不启动 GPU')
    args = parser.parse_args()
    path = args.output.resolve()
    if args.check_only:
        sys.exit(verify(path/'seed_0' if args.task=='block' else path))
    os.chdir(ROOT/'RoboTwin')
    runner = run_block if args.task=='block' else run_bottle
    sys.exit(verify(runner(ROOT/'松爪验证'/f'{args.task}.json',path)))
