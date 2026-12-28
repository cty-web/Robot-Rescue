"""Run one original fixed adjust_bottle episode with RGB-only observation points.

Use a new output directory for each seed. The optional interactive pause only
waits for Enter after recording a stage; no visual judgement enters the robot.
"""
import argparse
import json
import random
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROBOTWIN = ROOT / "RoboTwin"
sys.path.insert(0, str(ROOT))
from gripper_release import GripperRelease, add_release_argument, load_release
sys.path.insert(0, str(ROBOTWIN))


@contextmanager
def permit_unstable_initialization(task, record, enabled):
    """Keep the original check and physics steps, but allow its result once.

    Only the returned stability flag is overridden. Exceptions from the check
    itself still propagate, and the original method is restored immediately
    after setup, including when setup fails for an unrelated reason.
    """
    if not enabled:
        yield
        return
    old_instance_value = task.__dict__.get("check_stable")
    had_instance_value = "check_stable" in task.__dict__
    original = task.check_stable

    def check_and_record():
        stable, unstable_objects = original()
        record["initial_stability"] = {
            "stable": bool(stable),
            "unstable_objects": list(unstable_objects),
            "unstable_allowed": not bool(stable),
        }
        return True, unstable_objects

    task.check_stable = check_and_record
    try:
        yield
    finally:
        if had_instance_value:
            task.check_stable = old_instance_value
        else:
            del task.check_stable


def main(argv=None, *, task_class=None, skill_program=None, frame_callback=None):
    parser = argparse.ArgumentParser()
    add_release_argument(parser)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--allow-unstable-init", action="store_true",
                        help="record the original stability result but continue if unstable")
    parser.add_argument("--sample-every", type=int, default=50,
                        help="save RGB every N physics steps")
    parser.add_argument("--retract-m", type=float, help="Insert retract_held after lift")
    args = parser.parse_args(argv)
    config = load_release(args.release_config)
    release = GripperRelease(config, args.seed) if config else None
    if args.retract_m is not None:
        from skills import SkillExecutor, validate_actions
        retract = {"skill": "retract_held", "target": "current_target", "distance_m": args.retract_m}
        validate_actions([retract])
    if args.sample_every < 1:
        parser.error("--sample-every must be positive")
    out = args.output.resolve()
    # A batch can set a maximum seed without affecting an in-progress episode.
    limit_path = out.parent / "max_seed.txt"
    if limit_path.exists() and args.seed > int(limit_path.read_text().strip()):
        print(f"SKIPPED seed {args.seed}: batch seed limit reached", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=False)
    frame_dir = out / "frames"
    frame_dir.mkdir()
    record = {"task": "adjust_bottle", "seed": args.seed,
              "mode": "fixed_original_observe_only", "sample_every_physics_steps": args.sample_every,
              "interactive": args.interactive, "allow_unstable_init": args.allow_unstable_init,
              "stages": []}
    if release:
        record["gripper_release"] = release.report
    if skill_program:
        from skills import SkillExecutor
        record["mode"] = "skill_program"
    task = scene = writer = None
    started = time.monotonic()
    try:
        import cv2
        import imageio_ffmpeg
        from PIL import Image, ImageDraw
        import yaml
        from envs.adjust_bottle import adjust_bottle
        from envs.utils import ArmTag

        cfg = yaml.safe_load((ROBOTWIN / "env_cfg/task_config/demo_clean.yml").read_text())
        robot_dir = ROBOTWIN / "assets/embodiments/aloha-agilex"
        robot_cfg = yaml.safe_load((robot_dir / "config.yml").read_text())
        cfg.update(task_name="adjust_bottle", task_config="fixed_multiframe_observe",
                   left_robot_file=str(robot_dir), right_robot_file=str(robot_dir),
                   left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
                   dual_arm_embodied=True, render_freq=0, collect_data=False,
                   save_data=False, need_plan=True, save_path=str(out))
        random.seed(args.seed)
        task = (task_class or adjust_bottle)()
        with permit_unstable_initialization(task, record, args.allow_unstable_init):
            task.setup_demo(now_ep_num=0, seed=args.seed, **cfg)

        class RecordingScene:
            def __init__(self, original):
                self.original, self.steps = original, 0
                self.stage = None
                self.frames = []
                self.count = 0

            def __getattr__(self, name):
                return getattr(self.original, name)

            def rgb(self):
                task._update_render()
                task.cameras.update_picture()
                return task.cameras.get_rgb()["head_camera"]["rgb"]

            def capture(self, kind, rgb=None):
                if rgb is None:
                    rgb = self.rgb()
                self.count += 1
                name = f"{self.stage}_{self.count:05d}_step{self.steps:06d}_{kind}.png"
                Image.fromarray(rgb).save(frame_dir / name)
                entry = {"path": f"frames/{name}", "physics_step": self.steps, "kind": kind}
                self.frames.append(entry)
                if frame_callback is not None:
                    frame_callback(out, entry)
                return entry

            def step(self):
                nonlocal writer
                if release:
                    release.step(self.steps, self.original.step)
                else:
                    self.original.step()
                self.steps += 1
                sample = self.steps % args.sample_every == 0
                video = self.steps % 25 == 0
                if not (sample or video):
                    return
                rgb = self.rgb()
                if sample and self.stage:
                    self.capture("during", rgb)
                if video:
                    if writer is None:
                        height, width = rgb.shape[:2]
                        writer = cv2.VideoWriter(str(out / "episode_raw.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                                 10.0, (width, height))
                        if not writer.isOpened():
                            raise RuntimeError("video writer could not be opened")
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        scene = RecordingScene(task.scene)
        task.scene = scene
        arm = ArmTag("right" if task.qpose_tag == 1 else "left")
        record["arm"] = str(arm)

        def diagnostics():
            pose = getattr(task.robot, f"get_{arm}_ee_pose")()
            return {"ee": list(map(float, pose)), "bottle": task.bottle.get_functional_point(0),
                    "axis": task.bottle.get_pose().to_transformation_matrix()[:3, 1].tolist()}

        def stage(name, make_action=None, *, skill=None):
            scene.stage, scene.frames = name, []
            entry = {"name": name, "start_step": scene.steps}
            record["stages"].append(entry)
            scene.capture("before")
            error = None
            if release:
                release.begin(task, skill["skill"] if skill else ("adjust_to_target" if name == "adjust" else name),
                              scene.steps)
            try:
                if skill is not None:
                    entry["action"] = skill
                    SkillExecutor(task, arm).execute(skill)
                elif task.move(make_action()) is not True or not task.plan_success:
                    raise RuntimeError("motion planning or execution failed")
                entry["returned"] = True
            except Exception as exc:
                entry["returned"] = False
                error = exc
                entry["error"] = f"{type(exc).__name__}: {exc}"
                if skill_program and exc.__context__ is not None:
                    (out / "internal_error.txt").write_text("".join(traceback.format_exception(exc.__context__)))
            finally:
                if release:
                    release.end(scene.steps)
            entry["end_step"] = scene.steps
            if skill_program or args.retract_m is not None:
                entry["diagnostics_after"] = diagnostics()
            final = scene.capture("after")
            entry["frames"] = list(scene.frames)
            label = "SKILL COMPLETE" if error is None else "SKILL FAILED"
            # Preserve unmodified end frame; write a separate marked copy.
            with Image.open(out / final["path"]) as im:
                marked = im.convert("RGB")
            draw = ImageDraw.Draw(marked)
            draw.rectangle((0, marked.height - 22, marked.width, marked.height), fill="black")
            draw.text((4, marked.height - 19), f"{label}: {name}", fill="white")
            marked_path = f"{name}_marked.png"
            marked.save(out / marked_path)
            entry["marked_final"] = marked_path

            # Four ordered panels: before, up to two evenly spaced intermediate
            # frames, and marked end. All originals remain available separately.
            middle = scene.frames[1:-1]
            if len(middle) > 2:
                middle = [middle[(len(middle)-1)//3], middle[2*(len(middle)-1)//3]]
            selected = [scene.frames[0], *middle, final]
            pictures = []
            for index, item in enumerate(selected):
                path = out / (marked_path if index == len(selected)-1 else item["path"])
                with Image.open(path) as src:
                    picture = src.convert("RGB")
                pictures.append((picture, item))
            width, height = pictures[0][0].size
            sheet = Image.new("RGB", (width * 2, (height + 25) * 2), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (picture, item) in enumerate(pictures):
                x, y = (index % 2) * width, (index // 2) * (height + 25)
                sheet.paste(picture, (x, y + 25))
                draw.text((x + 4, y + 5), f'{name} {item["kind"]} step {item["physics_step"]}', fill="black")
            sheet_path = f"{name}_multiframe.png"
            sheet.save(out / sheet_path)
            entry["montage"] = sheet_path
            entry["montage_frames"] = selected
            (out / "progress.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            print("OBSERVATION " + json.dumps({"seed": args.seed, "stage": name,
                "returned": entry["returned"], "montage": str(out / sheet_path),
                "marked_final": str(out / marked_path), "start_step": entry["start_step"],
                "end_step": entry["end_step"]}, ensure_ascii=False), flush=True)
            if args.interactive:
                print("WAIT_FOR_ENTER", flush=True)
                if sys.stdin.readline() == "":
                    raise EOFError("interactive input closed before next stage")
            if error is not None:
                raise error

        if skill_program:
            skill_program(stage, record)
        else:
            stage("grasp", lambda: task.grasp_actor(task.bottle, arm_tag=arm, pre_grasp_dis=0.1))
            stage("lift", lambda: task.move_by_displacement(arm, z=0.1, move_axis="arm"))
            if args.retract_m is not None:
                stage("retract_held", skill=retract)
            target = task.right_target_pose if str(arm) == "right" else task.left_target_pose
            stage("adjust", lambda: task.place_actor(task.bottle, target_pose=target, arm_tag=arm,
                                                    functional_point_id=0, pre_dis=0.0, is_open=False))
        record["stop_reason"] = "fixed_sequence_completed"
        # Evaluation is stored separately and must never be used for visual judgement.
        record["evaluator"] = {"task_success": bool(task.check_success())}
    except Exception as exc:
        record["stop_reason"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    finally:
        record["elapsed_seconds_including_observation_wait"] = round(time.monotonic() - started, 3)
        if scene is not None:
            record["physics_steps"] = scene.steps
            task.scene = scene.original
        if writer is not None:
            writer.release()
        if task is not None and hasattr(task, "scene"):
            try:
                task.close_env()
            except Exception as exc:
                record["close_error"] = f"{type(exc).__name__}: {exc}"
        raw = out / "episode_raw.mp4"
        if raw.exists():
            try:
                transcode = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(raw),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out / "episode.mp4")], check=True, capture_output=True, timeout=120)
                record["video"] = "episode.mp4"
                record["video_sampling"] = "one frame per 25 physics steps; playback 10 fps; excludes observation waits"
            except Exception as exc:
                record["video_error"] = f"{type(exc).__name__}: {exc}"
                record["video"] = "episode_raw.mp4"
        (out / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print("RESULT " + json.dumps({"seed": args.seed, "stop_reason": record["stop_reason"],
              "result": str(out / "result.json")}, ensure_ascii=False), flush=True)
    return 0 if record["stop_reason"] == "fixed_sequence_completed" else 1


if __name__ == "__main__":
    sys.exit(main())
