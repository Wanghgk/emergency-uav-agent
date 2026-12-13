"""V2 UAV/camera primitives with separate diagnostic and confirmation captures."""

import json
import math

from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints
from backend.simulation.mission_manifest import write_manifest
from backend.simulation.primitive_protocol import V2_CAPTURE_ACTIONS, V2_MODEL_ACTIONS

from .primitives import ReviewAdapter


class ActiveReviewAdapter(ReviewAdapter):
    protocol_version = 2

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.bootstrap_viewpoints is None:
            self.bootstrap_viewpoints = BootstrapViewpoints()
        self.presented_evidence_ids = set()

    def register_presented_evidence(self, images, candidate_id):
        for evidence in self.candidates.items[candidate_id]["evidence"]:
            left, top, right, bottom = evidence["bbox"]
            if any(
                image["frame_id"] == evidence["frame_id"]
                and image["crop_origin"][0] <= left
                and image["crop_origin"][1] <= top
                and image["crop_origin"][0] + image["size"][0] / image["scale"] >= right
                and image["crop_origin"][1] + image["size"][1] / image["scale"]
                >= bottom
                for image in images
            ):
                self.presented_evidence_ids.add(evidence["evidence_id"])

    def review_update(self, command):
        candidate = self.candidates.items[command.candidate_id]
        owned = {e["evidence_id"]: e for e in candidate["evidence"]}
        catalog = [
            dict(
                evidence_id=e["evidence_id"],
                frame_id=e["frame_id"],
                confirmation_eligible=e.get("confirmation_eligible", True),
                review_support=e.get("review_support"),
                was_presented=e["evidence_id"] in self.presented_evidence_ids,
            )
            for e in owned.values()
        ]

        def reject(code, reason, **details):
            return dict(
                status="failed",
                reason=reason,
                update_rejection=dict(
                    code=code,
                    candidate_id=command.candidate_id,
                    evidence_catalog=catalog,
                    **details,
                ),
                new_physical_observation=False,
            )

        unknown = sorted(set(command.args.evidence_ids) - owned.keys())
        if unknown:
            return reject(
                "foreign_evidence",
                "Evidence IDs do not belong to this candidate; copy exact IDs from evidence_catalog",
                unknown_evidence_ids=unknown,
            )
        if command.args.identity not in {"confirmed_person", "rejected_nonperson"}:
            return None
        selected = [owned[eid] for eid in set(command.args.evidence_ids)]
        if len({e["frame_id"] for e in selected}) < 2:
            return reject(
                "insufficient_distinct_frames",
                "Terminal identity requires evidence from at least two distinct physical confirmation frames",
            )
        geometry = self.confirmation_geometry(command)
        if geometry:
            return dict(
                status="failed",
                reason="selected evidence includes diagnostic frames, not confirmation frames",
                confirmation_rejection=geometry,
                new_physical_observation=False,
            )
        reviews = command.args.visual_reviews
        review_ids = [r.evidence_id for r in reviews]
        if len(review_ids) != len(set(review_ids)):
            return reject(
                "duplicate_visual_review", "Supply one visual review per evidence ID"
            )
        for review in reviews:
            if (
                review.evidence_id not in command.args.evidence_ids
                or review.evidence_id not in self.presented_evidence_ids
            ):
                return reject(
                    "unseen_visual_review",
                    "Visual reviews must reference selected candidate evidence actually shown to the planner",
                )
            if review.identity != command.args.identity:
                return reject(
                    "contradictory_visual_review",
                    "Per-frame identity must agree with the proposed terminal identity",
                )
        supported = {
            e["frame_id"]
            for e in selected
            if e.get("review_support") == command.args.identity
        }
        supported.update(owned[r.evidence_id]["frame_id"] for r in reviews)
        if len(supported) < 2:
            return reject(
                "visual_review_required",
                "Detector proposals are not identity reviews. Add args.visual_reviews for two shown confirmation frames: evidence_id, identity, reason describing actual visible features. Pose support is not required.",
            )
        for review in reviews:
            evidence = owned[review.evidence_id]
            evidence["review_support"] = review.identity
            evidence.setdefault("audits", []).append(
                dict(
                    reviewer="visual_planner",
                    source="shown_actual_images",
                    independent=False,
                    identity=review.identity,
                    reason=review.reason,
                )
            )
        return None

    def capabilities(self):
        info = super().capabilities()
        actions = {"UPDATE_CANDIDATE"}
        if self.active_motion and self.client is not None:
            actions |= {"AIM_AND_CAPTURE", "SCAN_LOCAL_REGION"}
            if self.terrain is not None:
                actions |= {"MOVE_TO_VIEWPOINT", "CHANGE_ALTITUDE"}
                if self.bootstrap_viewpoints is not None:
                    actions.add("ORBIT_TARGET")
        if self.imaging and self.active_motion and self.client is not None:
            actions.add("SET_FOV_AND_CAPTURE")
        if self.allow_reset:
            actions.add("RESET")
        info.update(
            protocol_version=2,
            actions=sorted(actions),
            diagnostic_capture_at_same_position=True,
            stationary_actions_confirmation_eligible=False,
            fov_limits_deg=[30, 100],
            horizontal_move_holds_altitude=True,
            altitude_change_holds_xy=True,
        )
        policy = info["confirmation_viewpoint_policy"]
        policy.update(
            enabled=False,
            enforcement="advisory_only",
            recommended_distance_m=policy.pop("min_distance_m"),
            recommended_view_angle_deg=policy.pop("min_view_angle_deg"),
            guidance="Prefer informative spatial and angular separation when planning; neither capture nor identity update is rejected for insufficient separation.",
        )
        return info

    def seed_viewpoints(self, candidate_id):
        guard = self.bootstrap_viewpoints
        if guard is None:
            return
        candidate = self.candidates.items[candidate_id]
        frames = {e["frame_id"] for e in candidate["evidence"]} | set(
            candidate.get("inspections", [])
        )
        for frame_id in sorted(frames):
            if guard.contains(frame_id, candidate_id):
                continue
            metadata = json.loads(
                (self.observations / frame_id / "observation.json").read_text(
                    encoding="utf-8"
                )
            )
            if metadata.get("capture_purpose") == "diagnostic":
                continue
            for evidence in candidate["evidence"]:
                if evidence["frame_id"] == frame_id:
                    evidence.update(
                        capture_purpose="confirmation", confirmation_eligible=True
                    )
            guard.remember(
                frame_id,
                metadata["drone_position"],
                metadata["vehicle_name"],
                candidate_id,
            )

    def viewpoint_plan(self, candidate_id):
        plan = super().viewpoint_plan(candidate_id)
        plan["geometry_enforcement"] = "advisory_only"
        for options in plan.values():
            if isinstance(options, list):
                for option in options:
                    if (
                        isinstance(option, dict)
                        and "passes_recorded_viewpoint_geometry" in option
                    ):
                        option["meets_viewpoint_recommendation"] = option.pop(
                            "passes_recorded_viewpoint_geometry"
                        )
        if self.client is None:
            return plan
        info = self.client.simGetCameraInfo("front_camera", vehicle_name=self.vehicle)
        body = self.client.getMultirotorState(
            vehicle_name=self.vehicle
        ).kinematics_estimated.orientation
        camera_angles = self.api.to_eularian_angles(info.pose.orientation)
        body_angles = self.api.to_eularian_angles(body)
        yaw = (math.degrees(camera_angles[2] - body_angles[2]) + 180) % 360 - 180
        pitch = max(-90, min(30, math.degrees(camera_angles[0] - body_angles[0])))
        plan["camera_state"] = dict(yaw_deg=yaw, pitch_deg=pitch, fov_deg=info.fov)
        focus = self.candidates.items[candidate_id]["ned_m"]
        if focus is not None:
            position = self.current()
            delta = [a - b for a, b in zip(focus, position)]
            aim_yaw = (
                math.degrees(math.atan2(delta[1], delta[0]) - body_angles[2]) + 180
            ) % 360 - 180
            aim_pitch = -math.degrees(
                math.atan2(delta[2], math.hypot(*delta[:2]))
            ) - math.degrees(body_angles[0])
            if -90 <= aim_pitch <= 30:
                plan["aim_option"] = dict(
                    yaw_deg=aim_yaw,
                    pitch_deg=aim_pitch,
                    purpose="diagnostic",
                    source="actual observed candidate estimate",
                )
        plan["scan_option"] = dict(
            yaw_offsets_deg=[-30, -15, 0, 15, 30],
            pitch_deg=pitch,
            stop_on_candidate_reacquired=True,
            purpose="diagnostic",
        )
        plan["fov_options"] = [
            dict(fov_deg=fov, purpose="diagnostic")
            for fov in (30, 45, 60, 90)
            if self.imaging and abs(fov - info.fov) >= 1
        ]
        plan["altitude_options"] = []
        if self.terrain is not None:
            current = self.current()
            for change in (3, -3, 6, -6):
                target_down = current[2] - change
                surface = self.terrain.highest(current[:2], current[:2])
                safe = (
                    math.isfinite(surface)
                    and max(current[2], target_down) <= surface - 8
                )
                plan["altitude_options"].append(
                    dict(
                        delta_up_m=change,
                        terrain_clearance_ok=safe,
                        purpose="diagnostic",
                    )
                )
        return plan

    def confirmation_geometry(self, command):
        candidate = self.candidates.items[command.candidate_id]
        selected = [
            e
            for e in candidate["evidence"]
            if e["evidence_id"] in command.args.evidence_ids
        ]
        for evidence in selected:
            metadata = json.loads(
                (
                    self.observations / evidence["frame_id"] / "observation.json"
                ).read_text(encoding="utf-8")
            )
            if metadata.get("capture_purpose") == "diagnostic":
                return dict(
                    code="diagnostic_frame_not_confirmation_evidence",
                    frame_id=evidence["frame_id"],
                )
        # Separation guides the next action; real reviewed evidence is accepted
        # even if the requested viewpoint did not meet that recommendation.
        return None

    def capture(self, command, context):
        self.seed_viewpoints(command.candidate_id)
        diagnostic = command.args.purpose == "diagnostic"
        guard = self.bootstrap_viewpoints
        previous = self.candidates.items[command.candidate_id]
        before = previous["localization"]
        previous_frame = previous.get(
            "inspections", [previous["evidence"][-1]["frame_id"]]
        )[-1]
        was_visible = any(e["frame_id"] == previous_frame for e in previous["evidence"])
        advisory = None
        if diagnostic:
            context.check()
            item = self.observe()
        elif guard is not None:
            with guard.reserve(
                self.current,
                command.candidate_id,
                self.observed_focus(command.candidate_id),
            ) as (_, advice):
                if advice:
                    advisory = dict(
                        advice,
                        enabled=False,
                        enforcement="advisory_only",
                        next_action="Prefer more informative separation when another view is needed. This actual frame remains eligible for visual identity review; sufficient evidence can be submitted now.",
                    )
                context.check()
                item = self.observe()
                if item.get("frame_id"):
                    guard.remember(
                        item["frame_id"],
                        item["drone_ned_m"],
                        command.vehicle_id,
                        command.candidate_id,
                    )
        else:
            item = self.observe()
        if not item.get("frame_id"):
            raise ValueError("capture returned no actual frame")
        path = self.observations / item["frame_id"] / "observation.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata.update(capture_purpose=command.args.purpose, primitive_version=2)
        write_manifest(path, metadata)
        self.candidates.ingest(item["frame_id"], item["detections"], observation=item)
        candidate = self.candidates.items[command.candidate_id]
        candidate.setdefault("inspections", []).append(item["frame_id"])
        for evidence in candidate["evidence"]:
            if evidence["frame_id"] == item["frame_id"]:
                evidence.update(
                    capture_purpose=command.args.purpose,
                    confirmation_eligible=not diagnostic,
                )
        reacquired = any(
            e["frame_id"] == item["frame_id"] for e in candidate["evidence"]
        )
        item.update(
            capture_purpose=command.args.purpose, confirmation_eligible=not diagnostic
        )
        progress = dict(
            candidate_reacquired=reacquired and not was_visible,
            confirmation_evidence_added=reacquired and not diagnostic,
            independent_evidence_added=reacquired
            and not diagnostic
            and advisory is None,
            localization_improved=before != "valid"
            and candidate["localization"] == "valid",
        )
        return dict(
            observations=[item],
            new_physical_observation=True,
            task_progress=progress,
            candidate_visible=reacquired,
            viewpoint_advisory=advisory,
        )

    def execute(self, command, context):
        if command.schema_version != 2:
            raise ValueError("v2 adapter requires schema_version=2")
        if command.action not in V2_MODEL_ACTIONS | {"RESUME_SEARCH"}:
            raise ValueError("legacy action is not executable in v2")
        if (
            command.action not in self.capabilities()["actions"]
            and command.action != "RESUME_SEARCH"
        ):
            raise NotImplementedError("primitive unavailable on this platform")
        action = command.action
        if action == "UPDATE_CANDIDATE":
            rejected = self.review_update(command)
            if rejected is not None:
                return rejected
        if action in V2_CAPTURE_ACTIONS:
            frame, _, _ = self.frame(command)
            if action == "MOVE_TO_VIEWPOINT":
                if (
                    command.args.ned_m
                    and abs(command.args.ned_m[2] - self.current()[2]) > 1.0
                ):
                    raise ValueError(
                        "horizontal movement must hold live altitude; use CHANGE_ALTITUDE"
                    )
                if command.args.ned_m:
                    target = (*command.args.ned_m[:2], self.current()[2])
                else:
                    import numpy as np

                    from backend.simulation.coordinate_transform import rotate

                    forward, right, _ = command.args.offset_forward_right_up_m
                    direction = rotate(
                        np.array([1.0, 0.0, 0.0]), frame.camera_pose.orientation_xyzw
                    )
                    yaw = math.atan2(direction[1], direction[0])
                    target = (
                        frame.drone_position[0]
                        + forward * math.cos(yaw)
                        - right * math.sin(yaw),
                        frame.drone_position[1]
                        + forward * math.sin(yaw)
                        + right * math.cos(yaw),
                        self.current()[2],
                    )
                translated_args = command.args.model_copy(
                    update={"ned_m": target, "offset_forward_right_up_m": None}
                )
                return super().execute(
                    command.model_copy(update={"args": translated_args}), context
                )
            if action == "ORBIT_TARGET":
                return self.orbit(command, context)
            if action == "CHANGE_ALTITUDE":
                position = self.current()
                translated_args = command.args.model_copy(
                    update={
                        "ned_m": (
                            position[0],
                            position[1],
                            position[2] - command.args.delta_up_m,
                        )
                    }
                )
                return super().execute(
                    command.model_copy(
                        update={"action": "MOVE_TO_VIEWPOINT", "args": translated_args}
                    ),
                    context,
                )
            if action == "SCAN_LOCAL_REGION":
                candidate_id = command.candidate_id
                info = self.client.simGetCameraInfo(
                    "front_camera", vehicle_name=self.vehicle
                )
                # Convert actual world camera yaw to body-relative yaw before scanning.
                camera_yaw = math.degrees(
                    self.api.to_eularian_angles(info.pose.orientation)[2]
                )
                body = self.client.getMultirotorState(
                    vehicle_name=self.vehicle
                ).kinematics_estimated.orientation
                body_yaw = math.degrees(self.api.to_eularian_angles(body)[2])
                center = camera_yaw - body_yaw
                results = []
                interrupted = None
                try:
                    for offset in command.args.yaw_offsets_deg:
                        context.check()
                        yaw = (center + offset + 180) % 360 - 180
                        pitch = command.args.pitch_deg
                        if pitch is None:
                            pitch = math.degrees(
                                self.api.to_eularian_angles(info.pose.orientation)[0]
                            )
                        self.aim(yaw, pitch, context)
                        self.stabilize(context)
                        result = self.capture(command, context)
                        results.append(result)
                        if (
                            result.get("candidate_visible", False)
                            and command.args.stop_on_candidate_reacquired
                        ):
                            break
                except (TimeoutError, InterruptedError) as exc:
                    interrupted = str(exc)
                frames = [f for r in results for f in r.get("observations", [])]
                progress = {
                    k: any(r.get("task_progress", {}).get(k, False) for r in results)
                    for k in ("candidate_reacquired", "localization_improved")
                }
                progress["independent_evidence_added"] = False
                return dict(
                    observations=frames,
                    scan=results,
                    status="partial" if interrupted else "success",
                    reason=interrupted or "",
                    new_physical_observation=bool(frames),
                    task_progress=progress,
                    candidate_visible=results[-1].get("candidate_visible", False)
                    if results
                    else False,
                    candidate_id=candidate_id,
                )
            aliases = {
                "AIM_AND_CAPTURE": "AIM_CAMERA",
                "SET_FOV_AND_CAPTURE": "SET_IMAGING",
            }
            if action == "SET_FOV_AND_CAPTURE":
                actual = self.client.simGetCameraInfo(
                    "front_camera", vehicle_name=self.vehicle
                ).fov
                if abs(actual - command.args.fov_deg) < 0.1:
                    return dict(
                        status="no_change",
                        reason="FOV already at requested value",
                        new_physical_observation=False,
                    )
            return super().execute(
                command.model_copy(update={"action": aliases.get(action, action)}),
                context,
            )
        return super().execute(command, context)
