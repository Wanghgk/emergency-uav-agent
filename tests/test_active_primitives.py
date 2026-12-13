import json
import math
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from backend.brain.primitive_planning import VisualPrimitiveProvider, review_loop
from backend.brain.primitive_prompt import V2_PROMPT
from backend.cerebellum.active_primitives import ActiveReviewAdapter
from backend.simulation.candidates import CandidateStore
from backend.simulation.coordinate_transform import Intrinsics, Pose
from backend.simulation.observation_collector import Observation, save_observation
from backend.simulation.primitive_runtime import Command, PrimitiveRuntime


@pytest.fixture
def scene(tmp_path):
    state = dict(position=(0, 0, -20), serial=0, detect=True)
    store = CandidateStore()
    intrinsics = Intrinsics.from_horizontal_fov(32, 32, 60)

    def observe():
        state["serial"] += 1
        fid = f"{state['serial']:032x}"
        pose = Pose(position=state["position"], orientation_xyzw=(0, 0, 0, 1))
        observation = Observation(
            map_id="test",
            task_id=1,
            run_id="r" * 32,
            frame_id=fid,
            timestamp=datetime.now(UTC),
            rgb_timestamp_ns=1,
            depth_timestamp_ns=1,
            drone_state_timestamp_ns=1,
            drone_position=pose.position,
            drone_orientation=pose.orientation_xyzw,
            camera_name="front_camera",
            camera_pose=pose,
            depth_camera_pose=pose,
            camera_intrinsics=intrinsics,
            depth_camera_intrinsics=intrinsics,
            map_origin_ue_cm=(0, 0, 0),
        )
        save_observation(
            tmp_path,
            observation,
            Image.new("RGB", (32, 32)),
            np.ones((32, 32), dtype=np.float32),
        )
        hits = (
            [
                dict(
                    category="person",
                    confidence=0.9,
                    bbox=[8, 8, 22, 26],
                    ned_m=[0, 0, 0],
                    pose_supported=True,
                    depth_spread_m=0.2,
                )
            ]
            if state["detect"]
            else []
        )
        return dict(
            frame_id=fid,
            drone_ned_m=pose.position,
            detections=hits,
            camera_pose=pose.model_dump(),
            camera_intrinsics=intrinsics.model_dump(),
        )

    initial = observe()
    candidate = store.ingest(
        initial["frame_id"], initial["detections"], observation=initial
    )[0]
    client = Mock()
    client.simGetCollisionInfo.return_value = SimpleNamespace(
        has_collided=False, time_stamp=0
    )
    quaternion = SimpleNamespace(x_val=0, y_val=0, z_val=0, w_val=1)
    client.getMultirotorState.return_value = SimpleNamespace(
        kinematics_estimated=SimpleNamespace(orientation=quaternion)
    )
    client.simGetCameraInfo.return_value = SimpleNamespace(
        fov=60, pose=SimpleNamespace(orientation=quaternion)
    )

    def move(n, e, d, *args, **kwargs):
        state["position"] = (n, e, d)
        return Mock()

    client.moveToPositionAsync.side_effect = move
    api = SimpleNamespace(to_eularian_angles=lambda q: (-math.pi / 3, 0, 0))
    adapter = ActiveReviewAdapter(
        store,
        observe,
        observations=tmp_path,
        client=client,
        api=api,
        vehicle="Drone0",
        terrain=SimpleNamespace(highest=lambda a, b: 0),
        active_motion=True,
        imaging=True,
    )
    adapter.current = lambda: state["position"]
    adapter.aim, adapter.stabilize = Mock(), Mock()
    runtime = PrimitiveRuntime(tmp_path / "runtime", adapter)

    def command(action, args=None):
        return Command(
            schema_version=2,
            command_id=f"cmd-{len(runtime.commands)}",
            vehicle_id="Drone0",
            candidate_id=candidate["candidate_id"],
            based_on_observation=candidate.get("inspections", [initial["frame_id"]])[
                -1
            ],
            action=action,
            args=args or {},
            limits=dict(max_move_m=15, timeout_s=20),
        )

    return SimpleNamespace(
        state=state,
        adapter=adapter,
        runtime=runtime,
        candidate=candidate,
        command=command,
        root=tmp_path,
    )


@pytest.mark.parametrize(
    "action,args",
    [
        ("OBSERVE", {}),
        ("REQUEST_EVIDENCE", {}),
        ("RECHECK_REGION", {"roi": [0, 0, 1, 1]}),
        ("MOVE_TO_VIEWPOINT", {"ned_m": [1, 1, -20], "orbit_delta_deg": 60}),
        ("MOVE_TO_VIEWPOINT", {"offset_forward_right_up_m": [2, 0, 3]}),
        (
            "AIM_AND_CAPTURE",
            {"yaw_deg": 0, "pitch_deg": -60, "purpose": "confirmation"},
        ),
    ],
)
def test_removed_or_overlapping_actions_are_rejected(action, args):
    with pytest.raises(ValidationError):
        Command(
            schema_version=2,
            command_id="x",
            vehicle_id="Drone0",
            candidate_id="x",
            based_on_observation="a" * 32,
            action=action,
            args=args,
        )


def test_same_position_scan_gets_every_diagnostic_frame_but_cannot_confirm(scene):
    result = scene.runtime.execute(
        scene.command(
            "SCAN_LOCAL_REGION",
            dict(
                yaw_offsets_deg=[-20, 0, 20],
                pitch_deg=-60,
                stop_on_candidate_reacquired=False,
            ),
        )
    )
    assert result["status"] == "success" and len(result["observations"]) == 3
    assert all(f["capture_purpose"] == "diagnostic" for f in result["observations"])
    assert len(scene.adapter.bootstrap_viewpoints.positions) == 1
    assert (
        result["candidate_visible"]
        and not result["task_progress"]["independent_evidence_added"]
    )
    ids = [e["evidence_id"] for e in scene.candidate["evidence"]]
    update = scene.command(
        "UPDATE_CANDIDATE",
        dict(
            identity="confirmed_person", evidence_ids=ids, reason="diagnostic pictures"
        ),
    )
    rejected = scene.runtime.execute(update)
    assert rejected["status"] == "failed"
    assert (
        rejected["confirmation_rejection"]["code"]
        == "diagnostic_frame_not_confirmation_evidence"
    )


def test_camera_scan_fov_and_altitude_options_are_not_hidden_behind_move_examples(
    scene,
):
    plan = scene.adapter.viewpoint_plan(scene.candidate["candidate_id"])
    assert plan["aim_option"]["purpose"] == "diagnostic"
    assert plan["scan_option"]["yaw_offsets_deg"]
    assert plan["fov_options"] and all(o["fov_deg"] != 60 for o in plan["fov_options"])
    assert any(o["terrain_clearance_ok"] for o in plan["altitude_options"])


def test_diagnostic_position_does_not_block_a_later_confirmation_position(scene):
    first = scene.runtime.execute(
        scene.command("AIM_AND_CAPTURE", dict(yaw_deg=0, pitch_deg=-60))
    )
    assert first["status"] == "success"
    scene.state["position"] = (13, 0, -20)
    diagnostic = scene.command("AIM_AND_CAPTURE", dict(yaw_deg=0, pitch_deg=-60))
    assert scene.runtime.execute(diagnostic)["status"] == "success"
    confirmation = scene.runtime.execute(
        scene.command("MOVE_TO_VIEWPOINT", dict(ned_m=[13, 0, -20]))
    )
    assert confirmation["status"] == "success"
    assert confirmation["task_progress"]["independent_evidence_added"]
    ids = [
        e["evidence_id"]
        for e in scene.candidate["evidence"]
        if e.get("confirmation_eligible", True)
    ]
    result = scene.runtime.execute(
        scene.command(
            "UPDATE_CANDIDATE",
            dict(
                identity="confirmed_person",
                evidence_ids=ids,
                reason="independent actual views",
            ),
        )
    )
    assert result["status"] == "success"


def test_altitude_uses_ned_sign_and_horizontal_moves_hold_live_height(scene):
    result = scene.runtime.execute(
        scene.command("CHANGE_ALTITUDE", dict(delta_up_m=4, purpose="diagnostic"))
    )
    assert result["status"] == "success" and scene.state["position"] == (0, 0, -24)
    rejected = scene.runtime.execute(
        scene.command("MOVE_TO_VIEWPOINT", dict(ned_m=[13, 0, -20]))
    )
    assert rejected["status"] == "failed" and "CHANGE_ALTITUDE" in rejected["reason"]


def test_empty_capture_is_not_task_progress_and_same_fov_does_not_capture(scene):
    before = scene.state["serial"]
    result = scene.runtime.execute(
        scene.command("SET_FOV_AND_CAPTURE", dict(fov_deg=60))
    )
    assert result["status"] == "no_change" and scene.state["serial"] == before
    scene.state["detect"] = False
    result = scene.runtime.execute(
        scene.command("AIM_AND_CAPTURE", dict(yaw_deg=10, pitch_deg=-60))
    )
    assert result["status"] == "success" and not any(result["task_progress"].values())


def test_repeated_visible_diagnostic_is_not_independent_progress(scene):
    scene.runtime.execute(
        scene.command("AIM_AND_CAPTURE", dict(yaw_deg=0, pitch_deg=-60))
    )
    result = scene.runtime.execute(
        scene.command("AIM_AND_CAPTURE", dict(yaw_deg=10, pitch_deg=-60))
    )
    assert result["candidate_visible"] and not any(result["task_progress"].values())


def test_all_scan_images_failures_and_full_history_accumulate_in_next_request(scene):
    contexts = []
    images_seen = []

    class Planner:
        name = "local-history-test"

        def decide(self, context, images):
            contexts.append(deepcopy(context))
            images_seen.append(deepcopy(images))
            if context["turn"] == 0:
                return scene.command(
                    "SCAN_LOCAL_REGION",
                    dict(
                        yaw_offsets_deg=[-20, 0, 20], stop_on_candidate_reacquired=False
                    ),
                )
            if context["turn"] == 1:
                return scene.command("MOVE_TO_VIEWPOINT", dict(ned_m=[13, 0, -10]))
            return scene.command("AIM_AND_CAPTURE", dict(yaw_deg=20, pitch_deg=-60))

    review_loop(scene.runtime, Planner(), scene.candidate["candidate_id"], max_turns=3)
    assert [len(c["review_history"]) for c in contexts] == [0, 1, 2]
    assert contexts[2]["review_history"][1]["result"]["status"] == "failed"
    scan_frames = {
        f["frame_id"]
        for f in contexts[1]["review_history"][0]["result"]["observations"]
    }
    assert len(scan_frames) == 3
    assert scan_frames <= {m["frame_id"] for m in contexts[1]["image_metadata"]}
    assert {m["frame_id"] for m in contexts[1]["image_metadata"]} <= {
        m["frame_id"] for m in contexts[2]["image_metadata"]
    }
    assert contexts[1]["review_history"][0]["command"]["rationale"] == ""
    assert all(
        x["image_url"].startswith("data:image/") for batch in images_seen for x in batch
    )


def test_v2_budget_allows_complete_history_beyond_legacy_four_mb(scene, monkeypatch):
    from backend.brain import primitive_planning

    original = primitive_planning.__dict__.get("evidence_image")
    from backend.simulation import evidence

    real = evidence.evidence_image

    def large(*args, **kwargs):
        item = real(*args, **kwargs)
        return {**item, "wire_image_bytes": 2200000}

    monkeypatch.setattr(evidence, "evidence_image", large)
    planner = Mock(name="budget-provider")
    planner.name = "local-budget"
    planner.last_request_bytes = 0
    planner.decide.side_effect = lambda c, images: scene.command(
        "AIM_AND_CAPTURE", dict(yaw_deg=c["turn"] * 10, pitch_deg=-60)
    )
    review_loop(scene.runtime, planner, scene.candidate["candidate_id"], max_turns=2)
    assert planner.decide.call_count == 2
    assert original is None


def test_v2_prompt_does_not_prescribe_default_move(scene, monkeypatch):
    provider = VisualPrimitiveProvider(base_url="http://localhost", model="test")
    request = Mock(
        return_value=scene.command("AIM_AND_CAPTURE", dict(yaw_deg=0, pitch_deg=-60))
    )
    monkeypatch.setattr(provider, "_request", request)
    provider.decide(
        dict(capabilities=scene.adapter.capabilities()),
        [dict(image_url="data:image/jpeg;base64,AA==")],
    )
    assert request.call_args.args[1] == V2_PROMPT
    assert "no default preferred primitive" in V2_PROMPT
    assert all(a in V2_PROMPT for a in scene.adapter.capabilities()["actions"])


def test_actual_v2_request_serializes_full_history_and_only_v2_action_schema(
    scene, monkeypatch
):
    sent = []

    def send(request, **kwargs):
        body = json.loads(request.data)
        context = json.loads(body["messages"][1]["content"][0]["text"])
        sent.append(body)
        command = scene.command(
            "AIM_AND_CAPTURE", dict(yaw_deg=context["turn"] * 10, pitch_deg=-60)
        )
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": command.model_dump_json(exclude_defaults=True)
                        }
                    }
                ]
            }
        ).encode()
        return response

    monkeypatch.setattr("backend.brain.planning.urlopen", send)
    provider = VisualPrimitiveProvider(
        base_url="http://localhost", model="local-wire-test"
    )
    review_loop(scene.runtime, provider, scene.candidate["candidate_id"], max_turns=2)
    assert len(sent) == 2
    context = json.loads(sent[1]["messages"][1]["content"][0]["text"])
    assert len(context["review_history"]) == 1
    assert context["review_history"][0]["command"]["action"] == "AIM_AND_CAPTURE"
    assert context["review_history"][0]["result"]["observations"]
    assert len(sent[1]["messages"][1]["content"]) > len(
        sent[0]["messages"][1]["content"]
    )
    schema = json.loads(
        sent[0]["messages"][0]["content"].split(
            "Return only JSON matching this schema: "
        )[1]
    )
    actions = schema["properties"]["action"]["enum"]
    assert (
        "REQUEST_EVIDENCE" not in actions
        and "OBSERVE" not in actions
        and "RESUME_SEARCH" not in actions
    )
    assert "roi" not in schema["$defs"]["ActiveArgs"]["properties"]


@pytest.mark.parametrize("always_invalid", [False, True])
def test_overlong_model_text_is_repaired_with_history_without_consuming_action_turn(
    scene, monkeypatch, always_invalid
):
    requests = []

    def send(request, **kwargs):
        body = json.loads(request.data)
        context = json.loads(body["messages"][1]["content"][0]["text"])
        requests.append(context)
        command = scene.command(
            "AIM_AND_CAPTURE", dict(yaw_deg=0, pitch_deg=-60)
        ).model_dump(exclude_defaults=True)
        if always_invalid or len(requests) == 1:
            command["rationale"] = "r" * 700
            command["bootstrap_note"] = dict(
                based_on_command_id="unexecuted",
                outcome="progress",
                summary="s" * 600,
                rule_hypothesis="h" * 600,
            )
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(command)},
                    }
                ]
            }
        ).encode()
        return response

    monkeypatch.setattr("backend.brain.planning.urlopen", send)
    provider = VisualPrimitiveProvider(
        base_url="http://localhost", model="local-repair-test"
    )
    provider.retries = 2
    review_loop(scene.runtime, provider, scene.candidate["candidate_id"], max_turns=1)
    assert len(requests) == (3 if always_invalid else 2)
    assert requests[1]["remaining_turns"] == 1
    failure = requests[1]["review_history"][0]["result"]
    assert failure["dispatched"] is False and "string_too_long" in failure["reason"]
    assert json.loads(failure["validation_response"])["rationale"] == "r" * 700
    assert requests[1]["image_metadata"] == requests[0]["image_metadata"]
    assert len(scene.runtime.commands) == (0 if always_invalid else 1)
    if always_invalid:
        events = (scene.root / "runtime/review-exits.jsonl").read_text(encoding="utf-8")
        assert "protocol_repair_budget_exhausted" in events


@pytest.mark.parametrize(
    "action,args",
    [
        ("AIM_AND_CAPTURE", {"yaw_deg": 0, "pitch_deg": -60}),
        ("MOVE_TO_VIEWPOINT", {"ned_m": [13, 0, -20]}),
        ("CHANGE_ALTITUDE", {"delta_up_m": 3}),
        ("ORBIT_TARGET", {"orbit_delta_deg": 60}),
        ("SCAN_LOCAL_REGION", {"yaw_offsets_deg": [-15, 0, 15]}),
        ("SET_FOV_AND_CAPTURE", {"fov_deg": 45}),
        ("UPDATE_CANDIDATE", {"identity": "unresolved"}),
        ("RESET", {}),
    ],
)
def test_all_active_actions_accept_shared_reason_without_changing_controls(
    action, args
):
    from backend.simulation.primitive_runtime import ActiveCommand

    command = ActiveCommand(
        command_id="test",
        vehicle_id="Drone0",
        candidate_id="c",
        based_on_observation="a" * 32,
        action=action,
        args={**args, "reason": "Explain this physical observation action"},
    )
    assert command.args.reason == "Explain this physical observation action"
    for key, value in args.items():
        actual = getattr(command.args, key)
        assert actual == (tuple(value) if key == "ned_m" else value)


def test_action_argument_feedback_names_the_offending_field_and_allowed_fields():
    from backend.simulation.primitive_runtime import ActiveCommand

    with pytest.raises(ValidationError, match="args.fov_deg") as error:
        ActiveCommand(
            command_id="test",
            vehicle_id="Drone0",
            candidate_id="c",
            based_on_observation="a" * 32,
            action="MOVE_TO_VIEWPOINT",
            args=dict(ned_m=[13, 0, -20], fov_deg=60, reason="valid explanation"),
        )
    assert "allowed args" in str(error.value)


@pytest.mark.parametrize("identity", ["confirmed_person", "rejected_nonperson"])
@pytest.mark.parametrize(
    "capture_action,capture_args,advisory_expected",
    [
        ("MOVE_TO_VIEWPOINT", dict(ned_m=[13, 0, -20]), False),
        ("MOVE_TO_VIEWPOINT", dict(ned_m=[1, 0, -20]), True),
        ("MOVE_TO_VIEWPOINT", dict(ned_m=[0, 0, -20]), True),
        ("CHANGE_ALTITUDE", dict(delta_up_m=3, purpose="confirmation"), True),
    ],
)
def test_non_pose_detector_can_finish_full_review_with_frame_visual_judgments(
    scene, identity, capture_action, capture_args, advisory_expected
):
    for e in scene.candidate["evidence"]:
        e["pose_supported"] = False
        e.pop("review_support", None)
    observe = scene.adapter.observe

    def without_pose():
        item = observe()
        for d in item["detections"]:
            d["pose_supported"] = False
        return item

    scene.adapter.observe = without_pose
    scene.adapter.restore_search_camera = Mock()

    class Planner:
        name = "local-visual-review-regression"

        def decide(self, context, images):
            if context["turn"] == 0:
                return scene.command(capture_action, capture_args)
            ids = [e["evidence_id"] for e in context["candidate"]["evidence"]]
            return scene.command(
                "UPDATE_CANDIDATE",
                dict(
                    identity=identity,
                    evidence_ids=ids,
                    visual_reviews=[
                        dict(
                            evidence_id=eid,
                            identity=identity,
                            reason="Per-frame visual annotation supplied by the local test fixture",
                        )
                        for eid in ids
                    ],
                ),
            )

    results = review_loop(
        scene.runtime, Planner(), scene.candidate["candidate_id"], max_turns=2
    )
    assert [r["status"] for r in results] == ["success", "success", "success"]
    assert bool(results[0]["viewpoint_advisory"]) == advisory_expected
    assert results[0]["task_progress"]["confirmation_evidence_added"]
    assert len(results[0]["observations"]) == 1
    policy = scene.adapter.capabilities()["confirmation_viewpoint_policy"]
    assert policy["enforcement"] == "advisory_only" and not policy["enabled"]
    assert policy["recommended_distance_m"] == 10
    assert policy["recommended_view_angle_deg"] == 20
    assert scene.candidate["identity"] == identity
    assert scene.runtime.states["Drone0"] == "SEARCHING"
    assert list(scene.runtime.commands.values())[-1]["action"] == "RESUME_SEARCH"
    assert all(
        e["audits"][-1]["independent"] is False for e in scene.candidate["evidence"]
    )


def test_update_returns_actionable_ownership_and_visual_support_feedback(scene):
    unknown = scene.runtime.execute(
        scene.command(
            "UPDATE_CANDIDATE",
            dict(identity="confirmed_person", evidence_ids=["foreign:0,0,1,1"]),
        )
    )
    assert unknown["update_rejection"]["code"] == "foreign_evidence"
    assert (
        unknown["update_rejection"]["evidence_catalog"][0]["evidence_id"]
        == scene.candidate["evidence"][0]["evidence_id"]
    )
    scene.runtime.execute(scene.command("MOVE_TO_VIEWPOINT", dict(ned_m=[13, 0, -20])))
    for e in scene.candidate["evidence"]:
        e.pop("review_support", None)
    ids = [e["evidence_id"] for e in scene.candidate["evidence"]]
    missing = scene.runtime.execute(
        scene.command(
            "UPDATE_CANDIDATE", dict(identity="confirmed_person", evidence_ids=ids)
        )
    )
    assert missing["update_rejection"]["code"] == "visual_review_required"
    unseen = scene.runtime.execute(
        scene.command(
            "UPDATE_CANDIDATE",
            dict(
                identity="confirmed_person",
                evidence_ids=ids,
                visual_reviews=[
                    dict(
                        evidence_id=eid,
                        identity="confirmed_person",
                        reason="An invented review without showing this image",
                    )
                    for eid in ids
                ],
            ),
        )
    )
    assert unseen["update_rejection"]["code"] == "unseen_visual_review"
    assert scene.candidate["identity"] == "pending"


def test_similar_viewpoints_still_require_visual_review_and_distinct_frames(scene):
    scene.runtime.execute(scene.command("MOVE_TO_VIEWPOINT", dict(ned_m=[1, 0, -20])))
    for e in scene.candidate["evidence"]:
        e.pop("review_support", None)
    result = scene.runtime.execute(
        scene.command(
            "UPDATE_CANDIDATE",
            dict(
                identity="confirmed_person",
                evidence_ids=[e["evidence_id"] for e in scene.candidate["evidence"]],
            ),
        )
    )
    assert result["update_rejection"]["code"] == "visual_review_required"
    first_id = scene.candidate["evidence"][0]["evidence_id"]
    repeated = scene.runtime.execute(
        scene.command(
            "UPDATE_CANDIDATE",
            dict(identity="confirmed_person", evidence_ids=[first_id, first_id]),
        )
    )
    assert repeated["update_rejection"]["code"] == "insufficient_distinct_frames"
    assert scene.candidate["identity"] == "pending"


def test_unlimited_review_runs_twelve_actions_and_accumulates_all_history(scene):
    contexts = []

    class Planner:
        name = "unlimited-local-review"

        def decide(self, context, images):
            contexts.append(deepcopy(context))
            return scene.command(
                "AIM_AND_CAPTURE", dict(yaw_deg=context["turn"] * 5, pitch_deg=-60)
            )

    results = review_loop(
        scene.runtime,
        Planner(),
        scene.candidate["candidate_id"],
        connected=lambda: len(scene.runtime.commands) < 12,
    )
    assert len(results) == 12 and all(r["status"] == "success" for r in results)
    assert [len(c["review_history"]) for c in contexts] == list(range(12))
    assert all(
        c["remaining_turns"] is None and c["action_limit"] is None for c in contexts
    )
    assert scene.runtime.last_review_exit["reason"] == "disconnected"


def test_unlimited_review_still_respects_model_call_budget(scene, monkeypatch):
    from backend.brain.bootstrap_memory import BootstrapMemory

    memory = BootstrapMemory(scene.root / "working-memory.json")
    memory.initialize(max_model_calls=10)
    provider = VisualPrimitiveProvider(
        base_url="http://localhost", model="local-budget-check"
    )
    monkeypatch.setattr(
        provider,
        "decide",
        lambda c, images: scene.command(
            "AIM_AND_CAPTURE", dict(yaw_deg=c["turn"] * 5, pitch_deg=-60)
        ),
    )
    results = review_loop(
        scene.runtime,
        provider,
        scene.candidate["candidate_id"],
        bootstrap_memory=memory,
        case_group="g",
        max_turns=0,
    )
    assert len(results) == 10 and memory.read()["used_model_calls"] == 10
    assert scene.runtime.last_review_exit["reason"] == "model_call_budget"


def test_unlimited_review_still_respects_time_budget(scene):
    planner = Mock()
    assert (
        review_loop(
            scene.runtime,
            planner,
            scene.candidate["candidate_id"],
            max_turns=0,
            max_seconds=0,
        )
        == []
    )
    planner.decide.assert_not_called()
    assert scene.runtime.last_review_exit["reason"] == "review_time_budget"


def test_model_parser_dispatches_horizontal_move_with_reason(scene, monkeypatch):
    def send(request, **kwargs):
        command = scene.command(
            "MOVE_TO_VIEWPOINT",
            dict(
                ned_m=[13, 0, -20], reason="New physical view for independent evidence"
            ),
        )
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": command.model_dump_json(exclude_defaults=True)
                        }
                    }
                ]
            }
        ).encode()
        return response

    monkeypatch.setattr("backend.brain.planning.urlopen", send)
    provider = VisualPrimitiveProvider(
        base_url="http://localhost", model="local-move-reason"
    )
    results = review_loop(
        scene.runtime, provider, scene.candidate["candidate_id"], max_turns=1
    )
    assert results[0]["status"] == "success" and results[0]["new_physical_observation"]
    assert scene.state["position"] == (13, 0, -20)
    assert (
        next(iter(scene.runtime.commands.values()))["args"]["reason"]
        == "New physical view for independent evidence"
    )
