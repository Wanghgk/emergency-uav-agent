"""Local primitive adapter. Strategy belongs to the visual planner."""

import json
import math
import time
from pathlib import Path

import numpy as np

from backend.cerebellum.person_detector import estimate
from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints
from backend.simulation.evidence import evidence_image
from backend.simulation.observation_collector import load_observation, vector
from backend.simulation.review_geometry import orbit_path, path_length, view_angle_deg


class ReviewAdapter:
    def __init__(
        self,
        candidates,
        observe,
        *,
        observations=Path("data/observations"),
        client=None,
        api=None,
        vehicle=None,
        offset=(0, 0, 0),
        terrain=None,
        detector=None,
        active_motion=False,
        imaging=False,
        collision_stamp=0,
        allow_reset=False,
        bootstrap_viewpoints=None,
        camera_mount=(0.5, 0, -0.1),
    ):
        self.candidates, self.observe = candidates, observe
        self.observations, self.client, self.api = Path(observations), client, api
        self.vehicle, self.offset, self.terrain = vehicle, offset, terrain
        self.detector = detector
        self.active_motion, self.imaging = active_motion, imaging
        self.collision_stamp = collision_stamp
        self.search_fov = None
        self.allow_reset = allow_reset
        self.camera_mount = camera_mount
        self.bootstrap_viewpoints = bootstrap_viewpoints or (
            BootstrapViewpoints() if allow_reset else None
        )

    def capabilities(self):
        return dict(
            actions=[
                "OBSERVE",
                "RECHECK_REGION",
                "REQUEST_EVIDENCE",
                "UPDATE_CANDIDATE",
                "RESUME_SEARCH",
            ]
            + (
                ["AIM_CAMERA", "MOVE_TO_VIEWPOINT", "SCAN_LOCAL_REGION"]
                if self.active_motion
                else []
            )
            + (["SET_IMAGING"] if self.imaging else [])
            + (["RESET"] if self.allow_reset else []),
            imaging=["fov_deg"] if self.imaging else [],
            coordinate_frame="map_AirSim_NED_m",
            camera_angles="body-relative degrees",
            reset_available=self.allow_reset,
            target_orbit_available=self.bootstrap_viewpoints is not None
            and self.active_motion,
            movement_limits=dict(
                absolute_or_relative_max_m=15,
                orbit_total_max_m=120,
                orbit_segment_max_m=6,
            ),
            confirmation_capture_count=1
            if self.bootstrap_viewpoints is not None
            else 6,
            confirmation_viewpoint_policy=self.bootstrap_viewpoints.policy()
            if self.bootstrap_viewpoints is not None
            else dict(enabled=False),
        )

    def frame(self, command):
        candidate = self.candidates.items[command.candidate_id]
        if command.based_on_observation not in candidate.get(
            "inspections", []
        ) and not any(
            e["frame_id"] == command.based_on_observation for e in candidate["evidence"]
        ):
            raise ValueError("reference observation does not belong to candidate")
        observation, rgb, depth = load_observation(
            self.observations / command.based_on_observation / "observation.json"
        )
        if observation.vehicle_name != command.vehicle_id:
            raise ValueError("observation belongs to another vehicle")
        return observation, rgb, depth

    def seed_viewpoints(self, candidate_id):
        guard = self.bootstrap_viewpoints
        if guard is None:
            return
        candidate = self.candidates.items[candidate_id]
        frames = {e["frame_id"] for e in candidate["evidence"]}
        frames.update(candidate.get("inspections", []))
        for frame_id in sorted(frames):
            if guard.contains(frame_id, candidate_id):
                continue
            metadata = json.loads(
                (self.observations / frame_id / "observation.json").read_text(
                    encoding="utf-8"
                )
            )
            guard.remember(
                frame_id,
                metadata["drone_position"],
                metadata["vehicle_name"],
                candidate_id,
            )

    def observed_focus(self, candidate_id):
        candidate = self.candidates.items[candidate_id]
        return candidate["ned_m"] if candidate["localization"] == "valid" else None

    def viewpoint_plan(self, candidate_id):
        guard = self.bootstrap_viewpoints
        focus = self.observed_focus(candidate_id)
        plan = dict(
            observed_target_ned_m=focus,
            localization=self.candidates.items[candidate_id]["localization"],
            orbit_options=[],
            localization_refinement_options=[],
        )
        coarse = self.candidates.items[candidate_id]["ned_m"]
        if (
            self.client is not None
            and self.active_motion
            and self.terrain is not None
            and coarse is not None
        ):
            current = self.current()
            delta = np.subtract(coarse[:2], current[:2])
            length = float(np.linalg.norm(delta))
            perpendicular = (
                np.array([-delta[1], delta[0]]) / length
                if length > 1e-6
                else np.array([1.0, 0.0])
            )
            for sign in (1, -1):
                xy = np.array(current[:2]) + sign * 13 * perpendicular
                target = (float(xy[0]), float(xy[1]), current[2])
                try:
                    surface = self.terrain.highest(current[:2], target[:2])
                    safe = math.isfinite(surface) and current[2] <= surface - 8
                    with guard.reserve(lambda: target, candidate_id, focus) as (
                        _,
                        rejected,
                    ):
                        independent = rejected is None
                    plan["localization_refinement_options"].append(
                        dict(
                            ned_m=target,
                            predicted_view_angle_deg=view_angle_deg(
                                current, target, coarse
                            ),
                            terrain_clearance_ok=safe,
                            passes_recorded_viewpoint_geometry=independent,
                            limits=dict(max_move_m=15, timeout_s=40),
                            count=1,
                        )
                    )
                except ValueError:
                    continue
        if (
            focus is None
            or self.client is None
            or not self.active_motion
            or self.terrain is None
        ):
            plan["reason"] = (
                "valid observed localization and a live platform are required for an orbit"
            )
            return plan
        current = self.current()
        for delta in (60, -60, 120, -120):
            try:
                path = orbit_path(current, focus, delta)
                length = path_length(current, path)
                if length > 120:
                    continue
                with guard.reserve(lambda: path[-1], candidate_id, focus) as (
                    _,
                    rejected,
                ):
                    independent = rejected is None
                clearance = [
                    self.terrain.highest(a[:2], b[:2]) - max(a[2], b[2])
                    for a, b in zip([current] + path[:-1], path, strict=True)
                ]
                terrain_safe = all(math.isfinite(c) and c >= 8 for c in clearance)
                plan["orbit_options"].append(
                    dict(
                        orbit_delta_deg=delta,
                        destination_ned_m=path[-1],
                        horizontal_radius_m=math.dist(current[:2], focus[:2]),
                        path_length_m=length,
                        segments=len(path),
                        predicted_view_angle_deg=view_angle_deg(
                            current, path[-1], focus
                        ),
                        passes_recorded_viewpoint_geometry=independent,
                        terrain_clearance_ok=terrain_safe,
                        minimum_clearance_m=min(clearance),
                        limits=dict(max_move_m=120, timeout_s=60),
                        terrain_check="performed before and during execution",
                    )
                )
            except ValueError as exc:
                plan["reason"] = str(exc)
        return plan

    def confirmation_geometry(self, command):
        guard = self.bootstrap_viewpoints
        if guard is None:
            return None
        self.seed_viewpoints(command.candidate_id)
        candidate = self.candidates.items[command.candidate_id]
        evidence = {
            e["frame_id"]: e
            for e in candidate["evidence"]
            if e["evidence_id"] in command.args.evidence_ids
        }
        frames = list(evidence)
        focus = self.observed_focus(command.candidate_id)
        conflicts = []
        for i, frame_id in enumerate(frames):
            for other in frames[i + 1 :]:
                a, b = guard.positions[frame_id], guard.positions[other]
                distance = math.dist(a["position_ned_m"], b["position_ned_m"])
                angle = (
                    view_angle_deg(a["position_ned_m"], b["position_ned_m"], focus)
                    if focus is not None
                    else None
                )
                if distance < guard.min_distance_m or (
                    focus is not None
                    and (angle is None or angle < guard.min_view_angle_deg)
                ):
                    conflicts.append(
                        dict(
                            first=a, second=b, distance_m=distance, view_angle_deg=angle
                        )
                    )
        return (
            dict(
                code="confirmation_views_not_independent",
                conflicts=conflicts,
                observed_target_ned_m=focus,
                **guard.policy(),
            )
            if conflicts
            else None
        )

    def capture(self, command, context):
        self.seed_viewpoints(command.candidate_id)
        frames = []
        for _ in range(command.args.count):
            context.check()
            guard = self.bootstrap_viewpoints
            if guard is None:
                item = self.observe()
            else:
                with guard.reserve(
                    self.current,
                    command.candidate_id,
                    self.observed_focus(command.candidate_id),
                ) as (current, rejection):
                    context.check()
                    if rejection is not None:
                        return dict(
                            status="partial" if frames else "failed",
                            reason="confirmation capture skipped: insufficient position or target-centered view-angle separation",
                            capture_skipped=True,
                            capture_rejection=rejection,
                            observations=frames,
                            new_physical_observation=bool(frames),
                        )
                    item = self.observe()
                    if item.get("frame_id"):
                        # Keep the checked RPC position even if the sensor callback
                        # fails to return an aircraft position alongside its image.
                        guard.remember(
                            item["frame_id"],
                            guard.position(item["drone_ned_m"])
                            if "drone_ned_m" in item
                            else current,
                            command.vehicle_id,
                            command.candidate_id,
                        )
            if not item.get("frame_id"):
                raise ValueError(item.get("reason", "capture failed"))
            self.candidates.ingest(
                item["frame_id"], item["detections"], observation=item
            )
            self.candidates.items[command.candidate_id].setdefault(
                "inspections", []
            ).append(item["frame_id"])
            frames.append(item)
            context.wait(command.args.interval_s)
        return dict(observations=frames, new_physical_observation=True)

    def current(self):
        p = vector(self.client.simGetVehiclePose(vehicle_name=self.vehicle).position)
        return tuple(a + b for a, b in zip(p, self.offset, strict=True))

    def stabilize(self, context):
        if self.client is None:
            raise NotImplementedError("a holding/stability adapter is required")
        self.client.hoverAsync(vehicle_name=self.vehicle)
        previous = self.current()
        stable = 0
        while stable < 3:
            context.wait(0.2)
            current = self.current()
            state = self.client.getMultirotorState(vehicle_name=self.vehicle)
            speed = math.sqrt(
                sum(v * v for v in vector(state.kinematics_estimated.linear_velocity))
            )
            stable = (
                stable + 1 if math.dist(previous, current) < 0.15 and speed < 0.4 else 0
            )
            previous = current

    def aim(self, yaw, pitch, context):
        if not self.active_motion:
            raise NotImplementedError(
                "active observation requires explicit P1 enablement"
            )
        self.client.simSetCameraPose(
            "front_camera",
            self.api.Pose(
                self.api.Vector3r(*self.camera_mount),
                self.api.to_quaternion(math.radians(pitch), 0, math.radians(yaw)),
            ),
            vehicle_name=self.vehicle,
        )
        context.wait(0.3)
        from backend.simulation.coordinate_transform import rotate

        state = self.client.getMultirotorState(vehicle_name=self.vehicle)
        body = state.kinematics_estimated.orientation
        relative = self.api.to_quaternion(math.radians(pitch), 0, math.radians(yaw))
        expected = rotate(
            rotate(np.array([1.0, 0.0, 0.0]), (*vector(relative), relative.w_val)),
            (*vector(body), body.w_val),
        )
        actual = self.client.simGetCameraInfo(
            "front_camera", vehicle_name=self.vehicle
        ).pose.orientation
        direction = rotate(np.array([1.0, 0.0, 0.0]), (*vector(actual), actual.w_val))
        if float(np.dot(expected, direction)) < 0.995:
            raise ValueError("camera orientation readback mismatch")

    def restore_search_camera(self):
        """Operational cleanup, without claiming a candidate review was completed."""
        if self.client:
            self.client.simSetCameraPose(
                "front_camera",
                self.api.Pose(
                    self.api.Vector3r(*self.camera_mount),
                    self.api.to_quaternion(math.radians(-74), 0, 0),
                ),
                vehicle_name=self.vehicle,
            )
            if self.search_fov is not None:
                self.client.simSetCameraFov(
                    "front_camera", self.search_fov, vehicle_name=self.vehicle
                )

    def point_at_focus(self, focus, context):
        from backend.simulation.coordinate_transform import rotate

        delta = np.subtract(focus, self.current())
        state = self.client.getMultirotorState(vehicle_name=self.vehicle)
        q = state.kinematics_estimated.orientation
        body_direction = rotate(np.array([1.0, 0.0, 0.0]), (*vector(q), q.w_val))
        yaw = math.degrees(
            math.atan2(delta[1], delta[0])
            - math.atan2(body_direction[1], body_direction[0])
        )
        yaw = (yaw + 180) % 360 - 180
        pitch = -math.degrees(math.atan2(delta[2], np.linalg.norm(delta[:2])))
        if not -90 <= pitch <= 30:
            raise ValueError("focus outside supported camera pitch")
        self.aim(yaw, pitch, context)

    def orbit(self, command, context):
        if (
            self.bootstrap_viewpoints is None
            or not self.active_motion
            or self.terrain is None
        ):
            raise NotImplementedError(
                "checked target orbit is available only in active bootstrap review"
            )
        focus = self.observed_focus(command.candidate_id)
        if focus is None:
            raise ValueError(
                "orbit requires valid localization from actual candidate observations"
            )
        start = self.current()
        path = orbit_path(start, focus, command.args.orbit_delta_deg)
        length = path_length(start, path)
        if length > command.limits.max_move_m:
            raise ValueError("orbit path exceeds total movement budget")
        if length / 3 + len(path) * 0.4 + 3 > command.limits.timeout_s:
            raise ValueError("orbit needs a larger time budget or a smaller arc")

        def clearance(a, b):
            surface = self.terrain.highest(a[:2], b[:2])
            if not math.isfinite(surface) or max(a[2], b[2]) > surface - 8:
                raise ValueError("insufficient terrain clearance along orbit")

        for a, b in zip([start] + path[:-1], path, strict=True):
            clearance(a, b)
        completed = []

        def check_collision():
            collision = self.client.simGetCollisionInfo(vehicle_name=self.vehicle)
            if collision.has_collided and collision.time_stamp > self.collision_stamp:
                raise ValueError("collision during target orbit")

        try:
            for point in path:
                context.check()
                check_collision()
                actual = self.current()
                if math.dist(actual, point) > 8:
                    raise ValueError("orbit drift exceeds checked segment length")
                clearance(actual, point)
                self.client.moveToPositionAsync(
                    *np.subtract(point, self.offset).tolist(),
                    3,
                    timeout_sec=max(0.1, context.deadline - time.monotonic()),
                    vehicle_name=self.vehicle,
                )
                while math.dist(self.current(), point) > 0.75:
                    context.wait(0.2)
                    check_collision()
                check_collision()
                completed.append(point)
                self.point_at_focus(focus, context)
        except (TimeoutError, InterruptedError, ValueError) as exc:
            return dict(
                status="partial"
                if completed and isinstance(exc, (TimeoutError, InterruptedError))
                else "failed",
                reason=str(exc),
                orbit_completed=False,
                completed_waypoints_ned_m=completed,
                remaining_waypoints_ned_m=path[len(completed) :],
                new_physical_observation=False,
            )
        finally:
            self.client.cancelLastTask(vehicle_name=self.vehicle)
            self.client.hoverAsync(vehicle_name=self.vehicle)
        self.stabilize(context)
        result = self.capture(command, context)
        return dict(
            result,
            orbit_completed=True,
            observed_target_ned_m=focus,
            orbit_delta_deg=command.args.orbit_delta_deg,
            path_length_m=length,
            completed_waypoints_ned_m=completed,
        )

    def execute(self, command, context):
        action, args = command.action, command.args
        if action == "RESET":
            if not self.allow_reset:
                raise NotImplementedError(
                    "RESET is available only in supervised bootstrapping"
                )
            self.frame(command)
            return dict(
                status="reset_requested",
                reason=args.reason or command.rationale,
                scope="whole_mission",
                reset_completed=False,
                new_physical_observation=False,
            )
        frame, rgb, depth = self.frame(command)
        if self.search_fov is None:
            self.search_fov = math.degrees(
                2
                * math.atan(
                    frame.camera_intrinsics.width / (2 * frame.camera_intrinsics.fx)
                )
            )
        if action in {
            "AIM_CAMERA",
            "SET_IMAGING",
            "MOVE_TO_VIEWPOINT",
            "SCAN_LOCAL_REGION",
        }:
            if time.time() - frame.timestamp.timestamp() > 120:
                raise ValueError("stale observation; acquire fresh evidence")
        if action == "UPDATE_CANDIDATE":
            if args.identity in {"confirmed_person", "rejected_nonperson"}:
                rejection = self.confirmation_geometry(command)
                if rejection is not None:
                    return dict(
                        status="failed",
                        reason="selected confirmation frames lack independent viewpoint geometry",
                        confirmation_rejection=rejection,
                        new_physical_observation=False,
                    )
            candidate = self.candidates.update(
                command.candidate_id, args.identity, args.evidence_ids, args.reason
            )
            return dict(candidate=candidate, new_physical_observation=False)
        if action == "RESUME_SEARCH":
            candidate = self.candidates.items[command.candidate_id]
            if candidate["identity"] not in {"confirmed_person", "rejected_nonperson"}:
                raise ValueError(
                    "RESUME_SEARCH requires a completed review: confirmed_person or rejected_nonperson; "
                    "unresolved evidence requires further review or RESET"
                )
            self.restore_search_camera()
            return dict(
                checkpoint="next_uncompleted_waypoint",
                review_completed=True,
                identity=candidate["identity"],
                new_physical_observation=False,
            )
        if action == "REQUEST_EVIDENCE":
            evidence = evidence_image(
                self.observations,
                frame.frame_id,
                args.roi,
                max_bytes=command.limits.max_upload_bytes,
            )
            return dict(evidence=[evidence], new_physical_observation=False)
        if action == "RECHECK_REGION":
            if self.detector is None:
                raise NotImplementedError("no recheck detector registered")
            left, top, right, bottom = args.roi
            if not (0 <= left < right <= rgb.width and 0 <= top < bottom <= rgb.height):
                raise ValueError("ROI outside original image")
            detections, latency = self.detector.predict(rgb.crop(args.roi))
            mapped = []
            for d in detections:
                box = d.bbox
                d = d.model_copy(
                    update={
                        "bbox": (
                            box[0] + left,
                            box[1] + top,
                            box[2] + left,
                            box[3] + top,
                        )
                    }
                )
                mapped.append(estimate(d, frame, depth).model_dump())
            self.candidates.ingest(frame.frame_id, mapped)
            return dict(
                detections=mapped,
                inference_ms=latency,
                observation_id=frame.frame_id,
                new_physical_observation=False,
            )
        if action == "OBSERVE":
            self.stabilize(context)
            return self.capture(command, context)
        if action == "AIM_CAMERA":
            self.aim(args.yaw_deg, args.pitch_deg, context)
        elif action == "SET_IMAGING":
            if not self.imaging or args.fov_deg is None:
                raise NotImplementedError(
                    "dynamic imaging disabled; only verified FOV is supported"
                )
            self.client.simSetCameraFov(
                "front_camera", args.fov_deg, vehicle_name=self.vehicle
            )
            actual = self.client.simGetCameraInfo(
                "front_camera", vehicle_name=self.vehicle
            ).fov
            if abs(actual - args.fov_deg) > 0.1:
                raise ValueError("camera FOV readback mismatch")
        elif action == "MOVE_TO_VIEWPOINT":
            if args.orbit_delta_deg is not None:
                return self.orbit(command, context)
            if not self.active_motion or self.terrain is None:
                raise NotImplementedError("checked short-range movement disabled")
            focus = self.candidates.items[command.candidate_id]["ned_m"]
            if focus is None and (args.yaw_deg is None or args.pitch_deg is None):
                raise ValueError(
                    "unlocalized candidate requires explicit post-move camera yaw/pitch"
                )
            target = args.ned_m
            if target is None:
                from backend.simulation.coordinate_transform import rotate

                forward, right, up = args.offset_forward_right_up_m
                direction = rotate(
                    np.array([1.0, 0.0, 0.0]), frame.camera_pose.orientation_xyzw
                )
                yaw = math.atan2(direction[1], direction[0])
                target = np.add(
                    frame.drone_position,
                    (
                        forward * math.cos(yaw) - right * math.sin(yaw),
                        forward * math.sin(yaw) + right * math.cos(yaw),
                        -up,
                    ),
                ).tolist()
            start = self.current()
            if math.dist(start, target) > command.limits.max_move_m:
                raise ValueError("movement budget exceeded")
            surface = self.terrain.highest(start[:2], target[:2])
            if max(start[2], target[2]) > surface - 8:
                raise ValueError("insufficient terrain clearance")
            local = np.subtract(target, self.offset).tolist()
            self.client.moveToPositionAsync(
                *local,
                2,
                timeout_sec=command.limits.timeout_s,
                vehicle_name=self.vehicle,
            )
            try:
                while math.dist(self.current(), target) > 1:
                    context.wait(0.2)
                    collision = self.client.simGetCollisionInfo(
                        vehicle_name=self.vehicle
                    )
                    if (
                        collision.has_collided
                        and collision.time_stamp > self.collision_stamp
                    ):
                        raise ValueError("collision during review movement")
            finally:
                self.client.cancelLastTask(vehicle_name=self.vehicle)
                self.client.hoverAsync(vehicle_name=self.vehicle)
            if focus is not None:
                from backend.simulation.coordinate_transform import rotate

                delta = np.subtract(focus, self.current())
                state = self.client.getMultirotorState(vehicle_name=self.vehicle)
                q = state.kinematics_estimated.orientation
                body_direction = rotate(
                    np.array([1.0, 0.0, 0.0]), (*vector(q), q.w_val)
                )
                body_yaw = math.atan2(body_direction[1], body_direction[0])
                yaw = math.degrees(math.atan2(delta[1], delta[0]) - body_yaw)
                yaw = (yaw + 180) % 360 - 180
                pitch = -math.degrees(math.atan2(delta[2], np.linalg.norm(delta[:2])))
                if not -90 <= pitch <= 30:
                    raise ValueError("focus outside supported camera pitch")
                self.aim(yaw, pitch, context)
            else:
                self.aim(args.yaw_deg, args.pitch_deg, context)
        elif action == "SCAN_LOCAL_REGION":
            results = []
            covered = []
            try:
                for yaw in args.yaw_offsets_deg:
                    context.check()
                    self.aim(
                        yaw,
                        args.pitch_deg if args.pitch_deg is not None else -74,
                        context,
                    )
                    self.stabilize(context)
                    result = self.capture(command, context)
                    results.append(result)
                    if result.get("capture_skipped"):
                        captured = any(
                            r.get("new_physical_observation") for r in results
                        )
                        return dict(
                            result,
                            scan=results,
                            status="partial" if captured else "failed",
                            covered_yaw_deg=covered,
                            remaining_yaw_deg=args.yaw_offsets_deg[len(covered) :],
                            new_physical_observation=captured,
                        )
                    covered.append(yaw)
            except (TimeoutError, InterruptedError) as exc:
                return dict(
                    scan=results,
                    status="partial",
                    reason=str(exc),
                    covered_yaw_deg=covered,
                    remaining_yaw_deg=args.yaw_offsets_deg[len(covered) :],
                    new_physical_observation=bool(results),
                )
            return dict(
                scan=results,
                covered_yaw_deg=covered,
                new_physical_observation=True,
            )
        else:
            raise NotImplementedError(action)
        self.stabilize(context)
        return self.capture(command, context)
