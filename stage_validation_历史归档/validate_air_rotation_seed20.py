"""Single prescribed trial: grasp horizontally, rotate in air, original handover."""
import json

import record_seed20_natural_recovery as harness
from recovery_skills import grasp_horizontal_block, rotate_held_block_upright


def main():
    out = harness.expert.ROOT / "stage_validation" / "air_rotation_seed20"
    if out.exists() and (out / "result.json").exists():
        raise SystemExit("Result already exists; do not overwrite a previous trial")
    harness.OUT = out
    harness.STOP_IF_RECOVERY_LIFT_FAILED = True
    grasp_diagnostics = []
    rotation_diagnostics = {}
    harness.regrasp_after_miss = lambda task, name, arm: grasp_horizontal_block(task, arm, diagnostics=grasp_diagnostics)
    original_handover = harness.expert.handover

    def air_rotation_then_original(task, arm, other):
        task.scene.label = "5. ROTATE UPRIGHT - MONITOR GRIP"
        rotate_held_block_upright(task, arm, diagnostics=rotation_diagnostics)
        task.scene.label = "6. ORIGINAL HANDOVER"
        original_handover(task, arm, other)

    harness.expert.handover = air_rotation_then_original
    harness.HANDOVER_LABEL = "5. ROTATE UPRIGHT - MONITOR GRIP"
    status = harness.main()
    path = out / "result.json"
    data = json.loads(path.read_text())
    data.update({"strategy": "one grasp, monitored in-air upright rotation, original handover and place",
                 "grasp_diagnostics": grasp_diagnostics, "rotation_diagnostics": rotation_diagnostics,
                 "code_assistance": "DeepSeek generated relative-pose checks, reviewed and tested locally"})
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return 0 if status == 0 and data.get("task_success") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
