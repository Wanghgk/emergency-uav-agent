"""Single-turn multimodal planning; no hidden task fields are accepted."""

import json
import os
from copy import deepcopy
from itertools import count
from uuid import uuid4

from backend.simulation.primitive_runtime import ActiveCommand, Command, ResetRequested

from .planning import (
    DeepSeekProvider,
    ModelResponseValidationError,
    OpenAICompatibleProvider,
)
from .primitive_prompt import V2_PROMPT
from .review_history import ReviewHistory


class VisualPrimitiveProvider(OpenAICompatibleProvider):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.repair_validation_in_review = True
        self.max_tokens = int(os.getenv("ESAR_VLM_MAX_TOKENS", "1200"))

    def decide(self, context, images):
        if not images or any(
            not i["image_url"].startswith("data:image/") for i in images
        ):
            raise ValueError("visual decision requires actual encoded image content")
        if context.get("capabilities", {}).get("protocol_version") == 2:
            return self._request(context, V2_PROMPT, ActiveCommand, images=images)
        return self._request(
            context,
            "Review a simulated UAV candidate using only actual observations. "
            "Choose exactly one available primitive. Failed detection does not prove absence. "
            "Memory is a structural prior; bind all arguments from current observations. "
            "Do not infer a reliable location from identity. Respect the review budget; unfinished reviews remain incomplete. "
            "Supply ONLY arguments belonging to the selected action; omit all other args fields. "
            "OBSERVE: count,interval_s. AIM_CAMERA: yaw_deg,pitch_deg,count,interval_s. "
            "SET_IMAGING: fov_deg,count,interval_s. MOVE_TO_VIEWPOINT: ned_m OR offset_forward_right_up_m,"
            "yaw_deg,pitch_deg,count,interval_s; alternatively orbit_delta_deg for a target-centered bootstrap orbit. "
            "Orbit delta is signed 10..120 degrees (positive turns North toward East around the observed target); "
            "Absolute and relative moves require limits.max_move_m <= 15, including climbs. Never use 20 or 25 for these moves. "
            "use limits.max_move_m up to 120 and timeout_s up to 60 for a checked multi-segment arc. "
            "SCAN_LOCAL_REGION: yaw_offsets_deg,pitch_deg,count,interval_s. "
            "RECHECK_REGION: roi,mode. REQUEST_EVIDENCE: roi. "
            "RECHECK_REGION only reanalyzes an OLD image; it NEVER supplies a new physical observation. "
            "Copy context.command_id; bootstrap_note must refer to context.last_executed_command_id, never a non-dispatched invalid decision. "
            "ROI coordinates must be in the ORIGINAL image, never crop-local coordinates. Use image_metadata.crop_origin and scale. "
            "UPDATE_CANDIDATE: identity,evidence_ids,reason. RESUME_SEARCH: reason. "
            "A terminal identity needs two distinct physical frames with review_support for that identity. "
            "For a single-hit pending candidate acquire a fresh physical observation before a conclusion. "
            "Pose review_support is corroboration, not proof: inspect visible human morphology before confirming. "
            "Do not repeat an already successful UPDATE_CANDIDATE; after a terminal update resume search. "
            "RESUME_SEARCH is permitted ONLY after confirmed_person or rejected_nonperson. "
            "An unresolved candidate needs more evidence; absence of a detection is not rejection. "
            "During bootstrapping a successful RESUME_SEARCH ends the entire current scene attempt immediately. "
            "If the attempt cannot recover, request RESET when available; never use RESUME_SEARCH as an early exit. "
            "In bootstrap mode inspect capabilities.confirmation_viewpoint_policy: all physical review captures are "
            "checked against recorded viewpoints in this fleet scene attempt. If previous_result.capture_rejection "
            "reports viewpoint_too_close, no rejected frame was taken. Use its current_position_ned_m and "
            "conflicting_viewpoints (map AirSim NED metres) to choose a safe different position beyond min_distance_m "
            "from ALL earlier review viewpoints. Camera rotation, zoom, batch capture or scanning in place do not bypass this check. "
            "Read the COMPLETE review_history and all supplied image_metadata before deciding; all earlier shown images are supplied again. "
            "The order of image_metadata matches the attached images; the current view is first. "
            "In bootstrap mode set count=1 for physical capture actions; count=2 at one position retains the first shot but rejects the second. "
            "A partial capture with nonempty observations already acquired valid new evidence; inspect those frames before requesting more motion. "
            "Prefer viewpoint_plan.localization_refinement_options for a first coarse hit. These are ABSOLUTE map positions with a 13m margin-aware lateral shift; do not copy them into relative offsets. "
            "Each history entry includes its full non-recursive input snapshot, issued command, rationale, diagnosis and execution feedback. "
            "Reason about the whole review, including contradictions, failed movements and captures. "
            "In bootstrap mode with valid observed localization and target_orbit_available, prefer target-centered orbit arcs (e.g. successive +60 degree arcs for three sectors) "
            "rather than tiny translations. New captures need both min_distance_m AND min_view_angle_deg separation. "
            "The view angle is between rays from the observed target to the aircraft, NOT camera yaw. "
            "Consult orbit_options for reachable examples and budgets. Select only options with terrain_clearance_ok=true AND passes_recorded_viewpoint_geometry=true. The runtime checks terrain/segments again and points the camera at the estimate. "
            "Never invent target coordinates; without valid observed localization acquire localization first and do not request an orbit.",
            Command,
            images=images,
        )


class FixedReviewProvider:
    name = "fixed-review"

    def decide(self, context, images):
        if context.get("capabilities", {}).get("protocol_version") == 2:
            # Local diagnostics never pretend a scripted decision is identity proof.
            return Command(
                schema_version=2,
                command_id=context["command_id"],
                vehicle_id=context["vehicle_id"],
                candidate_id=context["candidate"]["candidate_id"],
                based_on_observation=context["reference_frame"],
                action="RESET"
                if "RESET" in context["capabilities"]["actions"]
                else "UPDATE_CANDIDATE",
                args={
                    "reason": "local fixed-provider diagnostic completed",
                    "identity": "unresolved",
                },
            )
        step = context["turn"]
        action = (
            "RESUME_SEARCH"
            if context["candidate"]["identity"]
            in {"confirmed_person", "rejected_nonperson"}
            else "OBSERVE"
            if step == 0
            else "REQUEST_EVIDENCE"
        )
        return Command(
            command_id=uuid4().hex,
            vehicle_id=context["vehicle_id"],
            candidate_id=context["candidate"]["candidate_id"],
            based_on_observation=context["reference_frame"],
            action=action,
        )


class DeepSeekVisualProvider(VisualPrimitiveProvider):
    """Reuse the existing dedicated DeepSeek configuration for image decisions."""

    def __init__(self):
        configured = DeepSeekProvider()
        super().__init__(
            base_url=configured.base_url,
            model=configured.name,
            api_key=configured.key,
            request_options=configured.request_options,
        )


class OpenRouterVisualProvider(VisualPrimitiveProvider):
    def __init__(self):
        from .llm_services import service_credentials

        super().__init__(**service_credentials("openrouter"))


def primitive_provider(mode, *, deepseek=False):
    if mode == "openrouter":
        return OpenRouterVisualProvider()
    if mode == "deepseek" or (mode == "vlm" and deepseek):
        return DeepSeekVisualProvider()
    if mode == "vlm":
        return VisualPrimitiveProvider()
    return FixedReviewProvider()


def review_loop(
    runtime,
    planner,
    candidate_id,
    *,
    memory=None,
    max_turns=None,
    max_model_bytes=None,
    max_request_bytes=12000000,
    max_seconds=90,
    connected=lambda: True,
    bootstrap_memory=None,
    case_group=None,
    scenario_context=None,
):
    import time

    from backend.simulation.evidence import evidence_image

    adapter = runtime.adapter
    protocol_version = getattr(adapter, "protocol_version", 1)
    if max_turns is None and protocol_version == 1:
        max_turns = 4  # Explicit legacy callers retain their historical default.
    if max_turns == 0:
        max_turns = None
    if max_turns is not None and max_turns < 1:
        raise ValueError("max_turns must be positive or 0/None for no action limit")
    if max_model_bytes is None:
        max_model_bytes = 48000000 if protocol_version == 2 else 4000000
    candidate = adapter.candidates.items[candidate_id]
    adapter.seed_viewpoints(candidate_id)
    initial = candidate["evidence"][-1]
    from backend.simulation.observation_collector import load_observation

    reference, _, _ = load_observation(
        adapter.observations / initial["frame_id"] / "observation.json"
    )
    deadline, used, results = time.monotonic() + max_seconds, 0, []
    requested_images = []
    decision_keys = set()
    previous_model_id = None
    history = ReviewHistory(runtime)
    for evidence in candidate["evidence"]:
        if protocol_version == 2:
            history.images([evidence_image(adapter.observations, evidence["frame_id"])])
        history.images(
            [
                evidence_image(
                    adapter.observations, evidence["frame_id"], evidence["bbox"]
                )
            ]
        )
    resetting = False
    executed_turns, validation_failures = 0, 0
    repair_limit = 3 if protocol_version == 2 else 0
    exit_reason = "review_ended_without_terminal_identity"
    try:
        for turn in count():
            if (
                max_turns is not None
                and (executed_turns if protocol_version == 2 else turn) >= max_turns
            ):
                exit_reason = "action_limit"
                break
            if runtime.stop.is_set() or time.monotonic() >= deadline or not connected():
                exit_reason = (
                    "stopped"
                    if runtime.stop.is_set()
                    else "review_time_budget"
                    if time.monotonic() >= deadline
                    else "disconnected"
                )
                break
            latest = candidate["evidence"][-1]
            current_frame = candidate.get("inspections", [latest["frame_id"]])[-1]
            image = evidence_image(
                adapter.observations,
                current_frame,
                latest["bbox"] if current_frame == latest["frame_id"] else None,
            )
            current_observation, _, _ = load_observation(
                adapter.observations / current_frame / "observation.json"
            )
            public_candidate = {
                k: candidate[k]
                for k in (
                    "candidate_id",
                    "identity",
                    "localization",
                    "ned_m",
                    "visibility",
                    "evidence",
                )
            }
            public_candidate["evidence"] = candidate["evidence"]
            public_candidate["total_evidence_count"] = len(candidate["evidence"])
            context = dict(
                schema_version=protocol_version,
                command_id=uuid4().hex,
                vehicle_id=reference.vehicle_name,
                candidate=public_candidate,
                reference_frame=current_frame,
                platform=dict(
                    position_ned_m=current_observation.drone_position,
                    current_position_ned_m=adapter.current()
                    if adapter.client is not None
                    else current_observation.drone_position,
                    camera_pose=current_observation.camera_pose.model_dump(),
                    drone_orientation_xyzw=current_observation.drone_orientation,
                    camera_intrinsics=current_observation.camera_intrinsics.model_dump(),
                    captured_at=current_observation.timestamp.isoformat(),
                ),
                turn=turn,
                capabilities=adapter.capabilities(),
                previous_result=results[-1] if results else None,
                last_executed_command_id=next(
                    (
                        r["command_id"]
                        for r in reversed(results)
                        if r.get("command_id") in runtime.commands
                    ),
                    None,
                ),
                review_history=history.steps,
                memory=memory or {},
                scenario_context=scenario_context or {},
                remaining_turns=None
                if max_turns is None
                else max_turns - (executed_turns if protocol_version == 2 else turn),
                action_limit=max_turns,
                remaining_seconds=max(0, deadline - time.monotonic()),
                remaining_protocol_repairs=max(0, repair_limit - validation_failures),
                communication_budget=dict(
                    cumulative_limit_bytes=max_model_bytes,
                    cumulative_used_bytes=used,
                    per_request_limit_bytes=max_request_bytes,
                ),
                review_progress=dict(
                    new_physical_frames=len(candidate.get("inspections", [])),
                    old_image_recheck_is_not_new_observation=True,
                    resume_search_allowed=candidate["identity"]
                    in {"confirmed_person", "rejected_nonperson"},
                    resume_search_ends_attempt=bootstrap_memory is not None,
                ),
                coordinate_help="original_pixel = crop_origin + displayed_pixel / scale; relative movement binds to reference_frame, not the current aircraft pose",
            )
            if protocol_version == 2:
                if candidate["localization"] != "valid":
                    context["capabilities"]["actions"] = [
                        a
                        for a in context["capabilities"]["actions"]
                        if a != "ORBIT_TARGET"
                    ]
                no_information = 0
                action_counts = {}
                for step in reversed(history.steps):
                    issued = step.get("command") or {}
                    action = issued.get("action")
                    if action:
                        action_counts[action] = action_counts.get(action, 0) + 1
                for result in reversed(results):
                    progress = result.get("task_progress", {})
                    if any(progress.values()):
                        break
                    no_information += 1
                context["action_feedback"] = dict(
                    executed_action_counts=action_counts,
                    consecutive_no_information=no_information,
                    instruction="Choose by the current perceptual problem; successful motion is not task progress.",
                )
            if not context["review_progress"]["resume_search_allowed"]:
                context["capabilities"]["actions"] = [
                    action
                    for action in context["capabilities"]["actions"]
                    if action != "RESUME_SEARCH"
                ]
            if adapter.bootstrap_viewpoints is not None:
                context["viewpoint_plan"] = adapter.viewpoint_plan(candidate_id)
            if bootstrap_memory is not None:
                context["exploration_memory"] = bootstrap_memory.context(case_group)
                context["bootstrap_instructions"] = (
                    "Update bootstrap_note with a diagnosis of the previous executed command: progress, recoverable_failure, "
                    "or unrecoverable_failure; propose a revised rule_hypothesis when useful. These are unverified hypotheses. "
                    "Use retract_rule_ids to withdraw contradicted draft rules, based on an actually executed command. "
                    "RESET with args.reason is allowed only when capabilities.reset_available is true. It restarts the WHOLE "
                    "fleet and official scene from the frozen initial configuration after the supervisor stops current workers. "
                    "Use RESET when the attempt cannot recover locally. Do not reset to erase contradictory evidence."
                )
            images = history.images([image] + requested_images)
            if protocol_version == 2:
                adapter.register_presented_evidence(images, candidate_id)
            context["image_metadata"] = [
                {k: v for k, v in item.items() if k != "image_url"} for item in images
            ]
            context = deepcopy(context)
            request_bytes = sum(i["wire_image_bytes"] for i in images) + len(
                json.dumps(context).encode()
            )
            used += request_bytes
            if request_bytes > max_request_bytes:
                exit_reason = "complete_request_exceeds_byte_budget"
                runtime.log(
                    "review-exits",
                    dict(
                        candidate_id=candidate_id,
                        reason="complete_request_exceeds_byte_budget",
                        required_bytes=request_bytes,
                    ),
                )
                break
            if used > max_model_bytes:
                exit_reason = "complete_history_exceeds_byte_budget"
                runtime.log(
                    "review-exits",
                    dict(
                        candidate_id=candidate_id,
                        reason="complete_history_exceeds_byte_budget",
                        history_truncated=False,
                        required_cumulative_bytes=used,
                        max_model_bytes=max_model_bytes,
                    ),
                )
                break
            requested_images = []
            if (
                bootstrap_memory is not None
                and isinstance(planner, VisualPrimitiveProvider)
                and not bootstrap_memory.claim_model_call()
            ):
                exit_reason = "model_call_budget"
                break
            try:
                if isinstance(planner, VisualPrimitiveProvider):
                    planner.last_validation_response = None
                command = planner.decide(context, images)
                if protocol_version == 2 and (
                    command.schema_version != 2
                    or command.action not in context["capabilities"]["actions"]
                ):
                    planner.last_validation_response = command.model_dump(mode="json")
                    raise ValueError(
                        "choose schema_version=2 and an actually available v2 action"
                    )
            except Exception as exc:
                invalid_response = (
                    getattr(planner, "last_validation_response", None)
                    if isinstance(planner, VisualPrimitiveProvider)
                    else None
                )
                failure = dict(
                    command_id=context["command_id"],
                    status="failed",
                    reason=str(exc),
                    dispatched=False,
                    new_physical_observation=False,
                    validation_errors=getattr(exc, "validation_errors", []),
                )
                if invalid_response is not None:
                    failure.update(
                        validation_response=invalid_response,
                        correction="Correct the recorded validation errors. No primitive was dispatched. Keep rationale <=500 characters, bootstrap_note.summary and rule_hypothesis <=400 characters; prefer <=200 characters each. Keep valid action arguments/evidence unchanged. Respect capabilities and action-specific limits.",
                    )
                history.record(
                    context,
                    None,
                    failure,
                    source="model_failure",
                )
                if bootstrap_memory is not None:
                    bootstrap_memory.failure(
                        case_group, reference.run_id, type(exc).__name__
                    )
                runtime.log(
                    "model-failures",
                    dict(
                        turn=turn,
                        model=planner.name,
                        request_content_bytes=request_bytes,
                        actual_model_request_bytes=getattr(
                            planner, "last_request_bytes", 0
                        ),
                        validation_response=getattr(
                            planner, "last_validation_response", None
                        )
                        if isinstance(planner, VisualPrimitiveProvider)
                        else None,
                    ),
                )
                if (
                    invalid_response is not None or protocol_version == 2
                ) and isinstance(exc, (ValueError, ModelResponseValidationError)):
                    results.append(failure)
                    if protocol_version == 2:
                        validation_failures += 1
                        if validation_failures >= repair_limit:
                            exit_reason = "protocol_repair_budget_exhausted"
                            runtime.log(
                                "review-exits",
                                dict(
                                    candidate_id=candidate_id,
                                    reason="protocol_repair_budget_exhausted",
                                    dispatched=False,
                                ),
                            )
                            break
                    continue
                raise
            if not connected() or time.monotonic() >= deadline:
                exit_reason = (
                    "disconnected" if not connected() else "review_time_budget"
                )
                break
            # The model may reuse IDs or even return a cached Command object. Bind
            # a private copy, leaving caller-owned objects and durable retries intact.
            command = command.model_copy(deep=True)
            model_id = command.command_id
            model_note_id = (
                command.bootstrap_note.based_on_command_id
                if command.bootstrap_note is not None
                else None
            )
            if (
                command.bootstrap_note is not None
                and results
                and model_note_id == previous_model_id
                and context["last_executed_command_id"] is not None
            ):
                command.bootstrap_note.based_on_command_id = context[
                    "last_executed_command_id"
                ]
            runtime.log(
                "command-bindings",
                dict(
                    model_command_id=model_id,
                    command_id=context["command_id"],
                    candidate_id=candidate_id,
                    model_note_reference=model_note_id,
                    bound_note_reference=command.bootstrap_note.based_on_command_id
                    if command.bootstrap_note is not None
                    else None,
                ),
            )
            command.command_id = context["command_id"]
            requested_limits = command.limits.model_dump()
            command.limits.timeout_s = min(
                command.limits.timeout_s, deadline - time.monotonic()
            )
            if (
                command.vehicle_id != reference.vehicle_name
                or command.candidate_id != candidate_id
            ):
                raise ValueError("planner changed review ownership")
            runtime.log(
                "model-calls",
                dict(
                    turn=turn,
                    request_content_bytes=request_bytes,
                    cumulative_content_bytes=used,
                    image_encoded_bytes=sum(i["encoded_bytes"] for i in images),
                    model=planner.name,
                    actual_model_request_bytes=getattr(
                        planner, "last_request_bytes", 0
                    ),
                    model_calls=int(isinstance(planner, VisualPrimitiveProvider)),
                ),
            )
            key = (
                command.action,
                command.based_on_observation,
                json.dumps(command.args.model_dump(exclude={"reason"}), sort_keys=True),
                json.dumps(requested_limits, sort_keys=True),
            )
            if key in decision_keys:
                exit_reason = "repeated_decision"
                runtime.log(
                    "review-exits",
                    dict(candidate_id=candidate_id, reason="repeated_decision"),
                )
                history.record(
                    context,
                    command,
                    dict(status="not_dispatched", reason="repeated_decision"),
                    source="model",
                )
                break
            decision_keys.add(key)
            result = runtime.execute(command)
            executed_turns += 1
            if protocol_version == 2:
                new_images = []
                for observation in result.get("observations", []):
                    frame_id = observation["frame_id"]
                    new_images.append(evidence_image(adapter.observations, frame_id))
                    for evidence in candidate["evidence"]:
                        if evidence["frame_id"] == frame_id:
                            new_images.append(
                                evidence_image(
                                    adapter.observations, frame_id, evidence["bbox"]
                                )
                            )
                history.images(new_images)
            history.record(
                context, command, result, source="model", model_command_id=model_id
            )
            previous_model_id = model_id
            if bootstrap_memory is not None:
                bootstrap_memory.observe(
                    case_group,
                    reference.run_id,
                    command,
                    result,
                    command.bootstrap_note,
                )
            requested_images = result.get("evidence", [])
            # Keep image payload out of subsequent text context. Send returned images explicitly.
            results.append(
                deepcopy({k: v for k, v in result.items() if k != "evidence"})
            )
            if result["status"] == "reset_requested":
                exit_reason = "reset_requested"
                resetting = True
                raise ResetRequested(command.command_id)
            if (
                command.action == "UPDATE_CANDIDATE"
                and result["status"] == "success"
                and candidate["identity"] in {"confirmed_person", "rejected_nonperson"}
            ):
                exit_reason = "identity_resolved"
                break
            if command.action == "RESUME_SEARCH" and result["status"] == "success":
                exit_reason = "identity_resolved"
                return results
    finally:
        runtime.last_review_exit = dict(
            reason=exit_reason,
            executed_actions=executed_turns,
            action_limit=max_turns,
            validation_failures=validation_failures,
        )
        runtime.log(
            "review-ended", dict(candidate_id=candidate_id, **runtime.last_review_exit)
        )
        terminal = candidate["identity"] in {"confirmed_person", "rejected_nonperson"}
        if (
            not resetting
            and terminal
            and not runtime.stop.is_set()
            and runtime.states.get(reference.vehicle_name) != "SEARCHING"
        ):
            command = Command(
                schema_version=protocol_version,
                command_id=uuid4().hex,
                vehicle_id=reference.vehicle_name,
                candidate_id=candidate_id,
                based_on_observation=initial["frame_id"],
                action="RESUME_SEARCH",
                rationale="candidate review completed",
            )
            final_result = runtime.execute(command)
            history.record(
                dict(turn="harness_exit", candidate_id=candidate_id),
                command,
                final_result,
                source="harness",
            )
            results.append(final_result)
            if bootstrap_memory is not None:
                bootstrap_memory.observe(
                    case_group, reference.run_id, command, final_result
                )
        elif not resetting and not terminal:
            runtime.release_review(
                reference.vehicle_name,
                candidate_id,
                "review ended without a terminal identity",
            )
        if candidate["identity"] in {"pending", "reviewing"}:
            adapter.candidates.update(
                candidate_id, "unresolved", [], "bounded review exited"
            )
    if candidate["identity"] in {"pending", "reviewing"}:
        adapter.candidates.update(
            candidate_id, "unresolved", [], "review budget exhausted"
        )
    return results
