"""Run the existing seed-20 video harness with the horizontal-block skill."""
import argparse
import hashlib
import json

import record_seed20_natural_recovery as harness
from recovery_skills import grasp_horizontal_block, handover_horizontal_block, restage_upright_then_handover


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, default=2)
    parser.add_argument("--horizontal-handover", action="store_true")
    parser.add_argument("--restage", action="store_true")
    parser.add_argument("--elevated-first", action="store_true")
    parser.add_argument("--standoff", type=float, default=0.0)
    args = parser.parse_args()
    if args.elevated_first and not args.restage:
        parser.error("--elevated-first requires --restage")
    if args.horizontal_handover and args.restage:
        parser.error("choose only one handover bridge")
    if not 0.0 <= args.standoff < 0.07:
        parser.error("--standoff must be at least 0 and below 0.07 m")
    diagnostics = []
    bridge_diagnostics = []
    harness.OUT = harness.expert.ROOT / "stage_validation" / "horizontal_grasp" / f"seed20_attempt{args.attempt}"
    # This is an external development safety stop, not a high-level decision.
    harness.STOP_IF_RECOVERY_LIFT_FAILED = True
    harness.regrasp_after_miss = lambda task, task_name, arm: grasp_horizontal_block(task, arm, approach_standoff=args.standoff, diagnostics=diagnostics)
    if args.restage:
        original_handover = harness.expert.handover
        harness.expert.handover = lambda task, arm, other: restage_upright_then_handover(task, arm, other, handover_fn=original_handover, rotate_elevated_first=args.elevated_first, diagnostics=bridge_diagnostics)
        harness.HANDOVER_LABEL = "5. PHYSICAL RESTAGE AND HANDOVER"
    elif args.horizontal_handover:
        harness.expert.handover = lambda task, arm, other: handover_horizontal_block(task, arm, other, diagnostics=bridge_diagnostics)
        harness.HANDOVER_LABEL = "5. HORIZONTAL HANDOVER BRIDGE"
    status = harness.main()
    path = harness.OUT / "result.json"
    result = json.loads(path.read_text())
    result["recovery_skill"] = "grasp_horizontal_block"
    result["recovery_skill_version"] = "top-down/inclined/side candidates with pre-to-grasp path validation"
    result["horizontal_handover_bridge"] = args.horizontal_handover
    result["physical_restage"] = args.restage
    result["rotate_elevated_first"] = args.elevated_first
    result["approach_standoff_m"] = args.standoff
    result["recovery_skills_sha256"] = hashlib.sha256((harness.OUT.parents[1] / "recovery_skills.py").read_bytes()).hexdigest()
    result["candidate_planning_diagnostics"] = diagnostics
    result["handover_diagnostics"] = bridge_diagnostics
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    # A completed video is not the same as a successful task.
    return 0 if status == 0 and result.get("task_success") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
