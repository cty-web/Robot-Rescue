"""Explicit-angle motions for horizontal bottles in the ALOHA adjust_bottle task."""
import math

import numpy as np
from transforms3d.quaternions import mat2quat, quat2mat

from skills import RecoveryFailure

HOLD_ROTATION = [1, 1, 1, 0, 0, 0]


def grasp_candidates(center, axis, angle, pre, gap, wrist):
    """Try both wrist rolls and approach ends, never an alternative pitch."""
    along = np.array([axis[0], axis[1], 0.], dtype=float)
    if not np.isfinite(along).all() or np.linalg.norm(along) < 1e-6:
        raise RecoveryFailure("grasp", "invalid_bottle_axis")
    along /= np.linalg.norm(along)
    jaw = np.cross([0., 0., 1.], along)
    if np.dot(center - wrist, along) < 0:
        along = -along
    pitch = math.radians(angle)
    for direction in ([along] if angle == 90 else [along, -along]):
        tool = math.cos(pitch) * direction - np.array([0., 0., math.sin(pitch)])
        for finger in (jaw, -jaw):
            q = mat2quat(np.column_stack((tool, finger, np.cross(tool, finger)))).tolist()
            # Same wrist-to-contact offset as RoboTwin's get_grasp_pose.
            yield [(center - (.12 + d) * tool).tolist() + q for d in (pre, gap)]


class BottleMotion:
    def __init__(self, task, arm):
        self.task, self.arm, self.side = task, arm, str(arm)
        self.robot = task.robot

    def _pose(self):
        return np.array(self.task.get_arm_pose(self.arm), dtype=float, copy=True)

    def _center(self):
        return np.array(self.task.bottle.get_functional_point(0)[:3], dtype=float)

    def _on_table(self):
        return self.task.check_actors_contact(self.task.bottle.actor.name, self.task.table.name)

    def _held(self):
        fingers = getattr(self.robot, self.side + "_gripper")
        return (getattr(self.task, f"is_{self.side}_gripper_close")()
                and len(fingers) >= 2 and all(self.task.check_actors_contact(
                    self.task.bottle.actor.name, joint.child_link.get_name())
                    for joint, _, _ in fingers))

    def _gripper(self, command, stage):
        if self.task.move(command(self.arm)) is not True or not self.task.plan_success:
            raise RecoveryFailure(stage, "execution_failed")

    def _arm(self):
        entity = getattr(self.robot, self.side + "_entity")
        names = [j.get_name() for j in entity.get_active_joints()]
        indices = [names.index(n) for n in getattr(self.robot, self.side + "_arm_joints_name")]
        return entity, indices

    def _plan(self, goals):
        """Plan the entire chain without moving or changing task.plan_success."""
        entity, idx = self._arm()
        q = np.asarray(entity.get_qpos(), dtype=np.float32).copy()  # CuRobo CUDA input
        paths = []
        for stage, pose, constraint in goals:
            if not np.isfinite(pose).all() or not np.isfinite(q).all():
                raise RecoveryFailure(stage, "invalid_pose")
            path = getattr(self.robot, self.side + "_plan_path")(
                pose, last_qpos=q.copy(), constraint_pose=constraint)
            if path.get("status") != "Success":
                raise RecoveryFailure(stage, "planning_failed")
            p, v = np.asarray(path.get("position")), np.asarray(path.get("velocity"))
            if (p.ndim != 2 or not len(p) or p.shape[1] != len(idx) or v.shape != p.shape
                    or not np.isfinite(p).all() or not np.isfinite(v).all()):
                raise RecoveryFailure(stage, "invalid_trajectory")
            paths.append((stage, q[idx].copy(), path))
            q[idx] = p[-1]
        return paths

    def _run(self, paths):
        entity, idx = self._arm()
        for stage, start, path in paths:
            def matches(goal):
                return np.allclose(np.asarray(entity.get_qpos())[idx], goal,
                                   atol=math.radians(2), rtol=0)
            if not matches(start):
                raise RecoveryFailure(stage, "stale_path")
            controls = dict(left_arm=None, right_arm=None, left_gripper=None, right_gripper=None)
            controls[self.side + "_arm"] = path
            getattr(self.task, self.side + "_joint_path").append(path)
            if self.task.take_dense_action(controls) is not True or not self.task.plan_success:
                raise RecoveryFailure(stage, "execution_failed")
            if not matches(path["position"][-1]):
                raise RecoveryFailure(stage, "tracking_failed")

    def grasp(self, pre_grasp_distance_m, grasp_distance_m, approach_angle_deg):
        if not self._on_table():
            raise RecoveryFailure("grasp", "table_support_required")
        if not getattr(self.task, f"is_{self.side}_gripper_open")():
            raise RecoveryFailure("grasp", "open_gripper_required")
        axis = self.task.bottle.get_pose().to_transformation_matrix()[:3, 1]
        failed_stage = "pregrasp"
        for pre, goal in grasp_candidates(self._center(), axis, approach_angle_deg,
                                         pre_grasp_distance_m, grasp_distance_m, self._pose()[:3]):
            try:
                paths = self._plan([("pregrasp", pre, None), ("approach", goal, HOLD_ROTATION)])
            except RecoveryFailure as exc:
                if exc.reason != "planning_failed":
                    raise
                if exc.stage == "approach":
                    failed_stage = "approach"
                continue
            self._run(paths)
            actual = self._pose()
            alignment = np.dot(quat2mat(actual[3:])[:, 0], quat2mat(goal[3:])[:, 0])
            if not alignment >= math.cos(math.radians(2)):
                raise RecoveryFailure("approach", "angle_mismatch")
            self._gripper(self.task.close_gripper, "close")
            if not self._held():
                raise RecoveryFailure("close", "grip_unconfirmed")
            return
        raise RecoveryFailure(failed_stage, "planning_failed")

    def lift(self, distance_m):
        if not self._held():
            raise RecoveryFailure("lift", "grip_unconfirmed")
        goal = self._pose()
        goal[2] += distance_m
        self._run(self._plan([("lift", goal.tolist(), HOLD_ROTATION)]))
        if not self._held() or self._on_table():
            raise RecoveryFailure("lift", "lift_unconfirmed")

    def pull_toward_camera(self, distance_m):
        if not self._on_table():
            raise RecoveryFailure("pull", "table_support_required")
        if not self._held():
            raise RecoveryFailure("pull", "grip_unconfirmed")
        cameras = self.task.cameras
        camera = cameras.static_camera_list[cameras.head_camera_id].get_entity_pose().p
        delta = np.asarray(camera[:2]) - self._center()[:2]
        length = np.linalg.norm(delta)
        if not np.isfinite(length) or length < distance_m:
            raise RecoveryFailure("pull", "invalid_pull_direction")
        # Short, level waypoints limit drift. Finish all planning before dragging.
        goal = self._pose()
        n = math.ceil(distance_m / .03)
        goals = []
        for _ in range(n):
            goal[:2] += delta * (distance_m / (length * n))
            goals.append(("pull", goal.tolist(), HOLD_ROTATION))
        paths = self._plan(goals)
        for path in paths:
            self._run([path])
            if not self._held() or not self._on_table():
                raise RecoveryFailure("pull", "pull_contact_lost")

    def retreat_gripper(self, distance_m):
        if not self._on_table():
            raise RecoveryFailure("release", "table_support_required")
        self._gripper(self.task.open_gripper, "release")
        if not getattr(self.task, f"is_{self.side}_gripper_open")():
            raise RecoveryFailure("release", "open_unconfirmed")
        pose = self._pose()
        pose[:3] -= distance_m * quat2mat(pose[3:])[:, 0]
        self._run(self._plan([("retreat", pose.tolist(), HOLD_ROTATION)]))

    @staticmethod
    def _hook_goals(center, far, radius, pitch, roll, sign, distance, idle_direction=None):
        # ALOHA inner fingertip: 155.57 mm ahead and 45 mm off the open midline.
        up = np.array([0., 0., 1.])
        a, b = np.radians([pitch, roll])
        forward = np.cos(a)*far - np.sin(a)*up
        outward = np.cross(up, far)
        if idle_direction is not None:
            outward = idle_direction
        # Place the idle finger higher and farther away than the working tip.
        idle = np.cos(b)*outward + np.sin(b)*(np.sin(a)*far + np.cos(a)*up)
        jaw = sign*idle
        quat = mat2quat(np.column_stack((forward, jaw, np.cross(forward, jaw))))
        wrist = center + radius*far + .045*idle - .15557*forward
        height = .40*radius
        for phase, dy, dz in [('over', .026, radius+.048), ('hook', .033, height+.006),
                              ('engage', -.005, height), ('draw', -.005-distance, height),
                              ('release', -.005-distance, height+.10)]:
            pose = np.r_[wrist + dy*far + dz*up, quat].tolist()
            yield phase, pose, None if phase == 'over' else HOLD_ROTATION

    def _hook_setup(self):
        task = self.task
        if not self._on_table():
            raise RecoveryFailure('hook', 'table_support_required')
        if not getattr(task, f'is_{self.side}_gripper_open')():
            raise RecoveryFailure('hook', 'open_gripper_required')
        center = self._center()
        axis = task.bottle.get_pose().to_transformation_matrix()[:3, 1]
        if abs(axis[2]) > .2 or abs(axis[0]) < math.cos(math.radians(30)):
            raise RecoveryFailure('hook', 'unsupported_orientation')
        far = np.array([-axis[1], axis[0], 0.])
        far /= np.linalg.norm(far)
        cameras = task.cameras
        camera = cameras.static_camera_list[cameras.head_camera_id].get_entity_pose().p
        if np.dot(far, center - camera) < 0:
            far = -far
        cfg = task.bottle.config
        radius = max(cfg['extents'][i]*cfg['scale'][i] for i in (0, 2)) / 2
        return center, far, radius

    def single_finger_hook(self, distance_m, approach_angle_deg):
        task = self.task
        center, far, radius = self._hook_setup()
        # Search only in planning. Once execution starts, do not retry the pull.
        for pitch in dict.fromkeys([approach_angle_deg, 40., 45., 35., 30., 50., 25., 55., 20.]):
            for roll in (22., 30., 16.):
                for sign in (1, -1):
                    goals = self._hook_goals(center, far, radius, pitch, roll, sign, distance_m)
                    try:
                        paths = self._plan(goals)
                    except RecoveryFailure as exc:
                        if exc.reason != 'planning_failed':
                            raise
                        continue
                    for stage, start, path in paths:
                        if stage in ('engage', 'draw'):
                            # Slow contact without changing the planned joint curve.
                            points = path['position']
                            t = np.arange(3*(len(points)-1)+1)/3.
                            def stretch(values):
                                return np.column_stack([np.interp(t, np.arange(len(points)), col)
                                                        for col in values.T]).astype(values.dtype)
                            path = dict(path, position=stretch(points), velocity=stretch(path['velocity'])/3)
                        self._run([(stage, start, path)])
                        for _ in range(50):
                            task.scene.step()
                    if np.dot(center-self._center(), far) < distance_m*.5:
                        raise RecoveryFailure('draw', 'insufficient_pull')
                    return
        raise RecoveryFailure('hook', 'planning_failed')

    @staticmethod
    def _dual_goals(center, far, radius, pitch, sign, distance):
        up = np.array([0., 0., 1.])
        a = math.radians(pitch)
        forward = np.cos(a)*far - np.sin(a)*up
        jaw = sign*np.cross(up, far)
        quat = mat2quat(np.column_stack((forward, jaw, np.cross(forward, jaw))))
        # Symmetric open fingertips, centered on the cylindrical label region.
        wrist = center - .15557*forward
        # At steeper pitches, keep the fingertip lower and account for the
        # reduced horizontal projection of the finger pad.
        h = .35*radius
        y = radius + .029
        if pitch >= 50:
            h = .15*radius
            y = radius + .010
        for key, dy, dz in [('over', y+.025, radius+.055), ('hook', y+.025, h),
                            ('engage', y, h), ('draw', y-distance, h),
                            ('clear', y-distance+.04, h), ('release', y-distance+.04, h+.10)]:
            yield key, np.r_[wrist + dy*far + dz*up, quat].tolist(), None if key=='over' else HOLD_ROTATION

    @staticmethod
    def _slow_path(path, duration, dt):
        # Preserve joint geometry, spread the samples over at least duration seconds.
        q = path['position']
        n = max(len(q), math.ceil(duration/dt)+1)
        u = np.linspace(0., 1., n)
        # Resample by joint-space arc length to avoid compounding the
        # planner's easing with the acceleration/deceleration ramps.
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        ramp = .15
        progress = np.where(u<ramp, u*u/(2*ramp),
                            np.where(u>1-ramp, 1-ramp-(1-u)**2/(2*ramp), u-ramp/2))/(1-ramp)
        t = np.interp(progress*arc[-1],arc,np.arange(len(q)))
        pos = np.column_stack([np.interp(t, np.arange(len(q)), col) for col in q.T])
        vel = np.gradient(pos, dt, axis=0)
        vel[[0,-1]] = 0.
        return dict(path, position=pos.astype(q.dtype), velocity=vel.astype(q.dtype))

    def dual_finger_hook(self, distance_m, approach_angle_deg, speed_m_s, hold_steps):
        center, far, radius = self._hook_setup()
        task = self.task
        dt = task.scene.get_timestep()
        fingers = {j.child_link.get_name() for j,_,_ in getattr(self.robot,self.side+'_gripper')}
        if len(fingers) != 2:
            raise RecoveryFailure('hook','two_fingers_required')
        for sign in (1, -1):
            try:
                paths = self._plan(self._dual_goals(center,far,radius,approach_angle_deg,sign,distance_m))
                break
            except RecoveryFailure as exc:
                if exc.reason != 'planning_failed' or sign == -1:
                    raise
        durations = {'hook': 1., 'engage': .025/speed_m_s, 'draw': distance_m/speed_m_s,
                     'clear': .04/speed_m_s, 'release': 1.}
        for stage, start, path in paths:
            task.dual_hook_phase = stage
            if stage in durations:
                path = self._slow_path(path, durations[stage], dt)
            self._run([(stage,start,path)])
            if stage == 'engage':
                # Require forces on both fingers in the same physics step.
                for _ in range(25):
                    task.scene.step()
                    hits = set()
                    for contact in task.scene.get_contacts():
                        names = {b.entity.name for b in contact.bodies}
                        if task.bottle.actor.name in names and any(
                                np.linalg.norm(p.impulse)>1e-6 for p in contact.points):
                            hits.update(names & fingers)
                    if hits == fingers:
                        break
                else:
                    raise RecoveryFailure(stage, 'dual_contact_unconfirmed')
            if stage == 'draw':
                task.dual_hook_phase = 'hold'
                for _ in range(hold_steps):
                    task.scene.step()
        if np.dot(center-self._center(), far) < distance_m*.5:
            raise RecoveryFailure('draw','insufficient_pull')

    @staticmethod
    def _pivot_site(center, axis, half_length, fraction, end):
        # Local +Y points towards the cap. The idle finger extends past the end.
        outward = np.array([axis[0], axis[1], 0.], dtype=float)
        outward /= np.linalg.norm(outward)
        if end == "bottom":
            outward *= -1
        return center + fraction*half_length*outward, outward

    def pivot_bottle(self, end, offset_fraction, distance_m, approach_angle_deg):
        """One eccentric pull. Measure the yaw separately after release."""
        task = self.task
        center, far, radius = self._hook_setup()
        cfg = task.bottle.config
        half = .5*cfg["extents"][1]*cfg["scale"][1]
        axis = task.bottle.get_pose().to_transformation_matrix()[:3, 1]
        site, outward = self._pivot_site(center, axis, half, offset_fraction, end)
        dt = task.scene.get_timestep()
        for roll in (22., 30., 16.):
            for sign in (1, -1):
                goals = self._hook_goals(site, far, radius, approach_angle_deg,
                                         roll, sign, distance_m, idle_direction=outward)
                try:
                    paths = self._plan(goals)
                except RecoveryFailure as exc:
                    if exc.reason != 'planning_failed':
                        raise
                    continue
                task.pivot_plan = dict(site_m=site.tolist(), roll_deg=roll, sign=sign,
                                       pitch_deg=approach_angle_deg, half_length_m=float(half))
                durations = {'hook': .8, 'engage': .038/.04, 'draw': distance_m/.04,
                             'release': 1.}
                for stage, start, path in paths:
                    task.pivot_phase = stage
                    if stage in durations:
                        path = self._slow_path(path, durations[stage], dt)
                    self._run([(stage, start, path)])
                return
        raise RecoveryFailure('pivot', 'planning_failed')

    @staticmethod
    def _arc_goals(engage_pose, pivot, sweep):
        """Rotate position and tool frame together about the vertical through pivot."""
        wrist = np.asarray(engage_pose[:3])
        orientation = quat2mat(engage_pose[3:])
        count = math.ceil(abs(sweep) / 5.)
        for i in range(1, count+1):
            a = math.radians(sweep*i/count)
            c, s = math.cos(a), math.sin(a)
            rz = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            target = pivot + rz @ (wrist - pivot)
            pose = np.r_[target, mat2quat(rz @ orientation)].tolist()
            # A fixed-orientation constraint would suppress the yaw change.
            yield f'arc_{i:02}', pose, None
        release = pose.copy()
        release[2] += .10
        yield 'release', release, HOLD_ROTATION

    def rotate_hook(self, end, offset_fraction, rotation_deg, approach_angle_deg,
                    angular_speed_deg_s):
        """One open-finger sweep toward the camera about the initial opposite end."""
        task = self.task
        center, far, radius = self._hook_setup()
        cfg = task.bottle.config
        half = .5*cfg['extents'][1]*cfg['scale'][1]
        m = task.bottle.get_pose().to_transformation_matrix()
        site, outward = self._pivot_site(center, m[:3, 1], half, offset_fraction, end)
        # The bottle origin is at the base. The functional point is halfway to the cap.
        pivot = m[:3, 3].astype(float)
        if end == 'bottom':
            pivot = 2*center - pivot
        tangent = np.cross([0.,0.,1.], site-pivot)
        sweep = math.copysign(rotation_deg, float(tangent @ (-far)))
        dt = task.scene.get_timestep()
        task.arc_plan = dict(pivot_m=pivot.tolist(), site_m=site.tolist(),
                             sweep_deg=sweep, attempts=[])
        for pitch in dict.fromkeys([approach_angle_deg, 40., 45., 50., 55., 30.]):
            for roll in (22., 30., 16.):
                for sign in (1, -1):
                    entry = list(self._hook_goals(site, far, radius, pitch, roll, sign,
                                                  0., idle_direction=outward))[:3]
                    arc = list(self._arc_goals(entry[-1][1], pivot, sweep))
                    attempt = dict(pitch_deg=pitch, roll_deg=roll, sign=sign)
                    task.arc_plan['attempts'].append(attempt)
                    try:
                        paths = self._plan(entry + arc)
                    except RecoveryFailure as exc:
                        if exc.reason != 'planning_failed':
                            raise
                        attempt['failed_stage'] = exc.stage
                        continue
                    task.arc_plan.update(selected=attempt, goals=entry+arc)
                    times = {'hook': .8, 'engage': .95, 'release': 1.}
                    segment_s = rotation_deg / (len(arc)-1) / angular_speed_deg_s
                    for stage, start, path in paths:
                        task.arc_phase = stage
                        if stage != 'over':
                            path = self._slow_path(path, times.get(stage, segment_s), dt)
                        self._run([(stage,start,path)])
                    return
        raise RecoveryFailure('rotate_hook','planning_failed')
