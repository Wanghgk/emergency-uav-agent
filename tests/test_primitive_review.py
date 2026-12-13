import json
from datetime import UTC, datetime
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from backend.brain.memory import MemoryStore, TaskCard
from backend.brain.primitive_planning import VisualPrimitiveProvider
from backend.cerebellum.primitives import ReviewAdapter
from backend.simulation.candidates import CandidateStore
from backend.simulation.coordinate_transform import Intrinsics, Pose
from backend.simulation.evidence import evidence_image
from backend.simulation.observation_collector import Observation, save_observation
from backend.simulation.primitive_runtime import Command, PrimitiveRuntime


def command(action="OBSERVE", **kwargs):
    return Command(
        command_id="c1",
        vehicle_id="Drone0",
        candidate_id="candidate",
        based_on_observation="a" * 32,
        action=action,
        **kwargs,
    )


def test_protocol_rejects_invented_and_mixed_parameters():
    for action, args in [
        ("AIM_CAMERA", {}),
        ("MOVE_TO_VIEWPOINT", {}),
        ("OBSERVE", {"yaw_deg": 30}),
        (
            "MOVE_TO_VIEWPOINT",
            {"ned_m": [1, 2, 3], "offset_forward_right_up_m": [1, 2, 3]},
        ),
        ("SCAN_LOCAL_REGION", {"yaw_offsets_deg": [90]}),
    ]:
        with pytest.raises(ValidationError):
            command(action, args=args)


def test_runtime_idempotence_restart_and_collision(tmp_path):
    adapter = Mock()
    adapter.execute.return_value = {"observations": []}
    runtime = PrimitiveRuntime(tmp_path, adapter)
    result = runtime.execute(command())
    assert result["status"] == "success"
    assert runtime.execute(command()) == result
    assert PrimitiveRuntime(tmp_path, adapter).execute(command()) == result
    assert adapter.execute.call_count == 1
    with pytest.raises(ValueError, match="reused"):
        runtime.execute(command("RESUME_SEARCH"))
    (tmp_path / "results.jsonl").unlink()
    assert PrimitiveRuntime(tmp_path, adapter).execute(command())["status"] == "failed"
    assert adapter.execute.call_count == 1


@pytest.mark.parametrize(
    "error,status",
    [
        (TimeoutError("deadline"), "timeout"),
        (NotImplementedError("camera"), "unsupported"),
        (ValueError("capture"), "failed"),
    ],
)
def test_runtime_does_not_report_failure_as_success(tmp_path, error, status):
    adapter = Mock()
    adapter.execute.side_effect = error
    assert PrimitiveRuntime(tmp_path, adapter).execute(command())["status"] == status


def test_stopped_runtime_never_dispatches(tmp_path):
    stop, adapter = Event(), Mock()
    stop.set()
    assert (
        PrimitiveRuntime(tmp_path, adapter, stop=stop).execute(command())["status"]
        == "cancelled"
    )
    adapter.execute.assert_not_called()


def detection(**changes):
    return dict(
        confidence=0.8, bbox=[5, 5, 15, 20], ned_m=None, depth_spread_m=None, **changes
    )


def test_2d_candidates_and_same_frame_recheck_cannot_confirm():
    store = CandidateStore()
    candidate = store.ingest("a", [detection()])[0]
    store.ingest("a", [detection()])
    assert len(candidate["evidence"]) == 1
    assert candidate["localization"] == "unavailable"
    assert store.results((0, 0, 0))[0]["ned_m"] is None
    with pytest.raises(ValueError, match="two independently"):
        store.update(
            candidate["candidate_id"],
            "confirmed_person",
            [candidate["evidence"][0]["evidence_id"]],
            "VLM says yes",
        )


def test_pose_and_spatial_support_are_separate():
    store = CandidateStore()
    d = detection(pose_supported=True)
    d.update(ned_m=[1, 2, 3], depth_spread_m=0.2)
    candidate = store.ingest("a", [d])[0]
    store.ingest("b", [d])
    assert candidate["identity"] == "pending"
    assert candidate["localization"] == "valid"
    store.update(
        candidate["candidate_id"],
        "confirmed_person",
        [e["evidence_id"] for e in candidate["evidence"]],
        "pose and multiple observations",
    )
    assert candidate["identity"] == "confirmed_person"


@pytest.fixture
def observed(tmp_path):
    intrinsics = Intrinsics.from_horizontal_fov(32, 32, 90)
    pose = Pose(position=(0, 0, -20), orientation_xyzw=(0, 0, 0, 1))
    frame = Observation(
        map_id="test",
        task_id=1,
        frame_id="a" * 32,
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
        frame,
        Image.new("RGB", (32, 32)),
        np.full((32, 32), 10, dtype=np.float32),
    )
    store = CandidateStore()
    candidate = store.ingest(frame.frame_id, [detection()])[0]
    return tmp_path, frame, store, candidate


def test_old_image_recheck_maps_crop_back_without_new_frame(observed):
    from backend.cerebellum.person_detector import Detection

    root, frame, store, candidate = observed
    detector = Mock()
    detector.predict.return_value = (
        [Detection(confidence=0.7, bbox=(0, 0, 10, 15))],
        1,
    )
    adapter = ReviewAdapter(store, Mock(), observations=root, detector=detector)
    c = command("RECHECK_REGION", args={"roi": [5, 5, 20, 25]})
    c.candidate_id = candidate["candidate_id"]
    result = adapter.execute(c, SimpleNamespace(check=lambda: None))
    assert not result["new_physical_observation"]
    assert result["detections"][0]["bbox"] == (5, 5, 15, 20)
    assert len(candidate["evidence"]) == 1
    image = evidence_image(root, frame.frame_id, [5, 5, 15, 20])
    assert image["image_url"].startswith("data:image/jpeg;base64,")
    assert image["scale"] == 1


def test_visual_request_contains_pixels_not_path(monkeypatch):
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = json.dumps(
        {"choices": [{"message": {"content": command().model_dump_json()}}]}
    ).encode()
    sent = []

    def send(request, **kwargs):
        sent.append(json.loads(request.data))
        return response

    monkeypatch.setattr("backend.brain.planning.urlopen", send)
    provider = VisualPrimitiveProvider(base_url="http://localhost", model="vision")
    prior = [
        {
            "command": {
                "action": "MOVE_TO_VIEWPOINT",
                "rationale": "Get another target-centered view",
            },
            "result": {"status": "failed", "reason": "angle too similar"},
        }
    ]
    provider.decide(
        {"candidate": "public", "review_history": prior},
        [
            {"image_url": "data:image/jpeg;base64,AA=="},
            {"image_url": "data:image/jpeg;base64,AQ=="},
        ],
    )
    content = sent[0]["messages"][1]["content"]
    assert json.loads(content[0]["text"])["review_history"] == prior
    assert len(content) == 3
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/")


def test_deepseek_visual_reuses_existing_credentials_and_endpoint(monkeypatch):
    from backend.brain.primitive_planning import (
        DeepSeekVisualProvider,
        primitive_provider,
    )

    monkeypatch.setenv("DeepseekApikey", "test-only")
    monkeypatch.setenv("ESAR_LLM_API_KEY", "different-provider")
    monkeypatch.setenv("ESAR_LLM_BASE_URL", "https://example.invalid")
    monkeypatch.delenv("ESAR_DEEPSEEK_MODEL", raising=False)
    for provider in (
        primitive_provider("deepseek"),
        primitive_provider("vlm", deepseek=True),
    ):
        assert isinstance(provider, DeepSeekVisualProvider)
        assert provider.base_url == "https://api.deepseek.com"
        assert provider.key == "test-only"
        assert provider.name == "deepseek-flash"


def validated_card(group="source", memory_id="card"):
    return TaskCard(
        memory_id=memory_id,
        source_run="explore",
        group_id=group,
        tags=["single_hit"],
        compatibility={"primitive": "1"},
        procedure=[{"action": "OBSERVE", "binding": "current_candidate"}],
        verifications=[
            dict(
                run_id=f"v{i}",
                group_id=f"g{i}",
                reviewer="human",
                evidence_ref=f"review/{i}",
                independent=True,
                passed=True,
            )
            for i in range(2)
        ],
    )


def test_memory_release_freeze_retrieve_rollback_and_checksum(tmp_path):
    store = MemoryStore(tmp_path)
    store.publish("v1", [validated_card()], [])
    store.publish("v2", [validated_card(memory_id="new")], [])
    store.select("v1")
    retrieved = store.retrieve(["single_hit"], {"primitive": "1"})
    assert retrieved["task_cards"][0]["memory_id"] == "card"
    assert "verifications" not in retrieved["task_cards"][0]
    assert not store.retrieve(["single_hit"], {"primitive": "2"})["task_cards"]
    with pytest.raises(FileExistsError):
        store.publish("v1", [validated_card()], [])
    (tmp_path / "memory-releases/v1/memory.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        store.read()


def test_memory_blocks_unverified_or_test_drafts(tmp_path):
    store = MemoryStore(tmp_path)
    card = validated_card()
    card.verifications = []
    with pytest.raises(ValueError, match="independent"):
        store.publish("bad", [card], [])
    with pytest.raises(ValueError, match="exploration"):
        store.draft(
            tmp_path,
            source_run="test",
            group_id="test",
            tags=[],
            compatibility={},
            split="test",
        )


def test_bootstrap_removes_old_coordinates(tmp_path):
    trace = tmp_path / "trace"
    trace.mkdir()
    c = command("MOVE_TO_VIEWPOINT", args={"ned_m": [113.2, 75.4, -30]})
    (trace / "commands.jsonl").write_text(c.model_dump_json() + "\n")
    (trace / "results.jsonl").write_text(
        json.dumps({"command_id": "c1", "status": "success"}) + "\n"
    )
    card, _ = MemoryStore(tmp_path).draft(
        trace,
        source_run="explore",
        group_id="one",
        tags=["occluded"],
        compatibility={"primitive": "1"},
    )
    assert "113.2" not in card.model_dump_json()
    assert card.procedure[0].binding == "current_geometry"


def test_same_frame_two_boxes_cannot_validate_location():
    store = CandidateStore()
    a, b = detection(), detection()
    a.update(ned_m=[1, 2, 3], depth_spread_m=0.1)
    b.update(ned_m=[1.1, 2, 3], bbox=[16, 5, 25, 20], depth_spread_m=0.1)
    store.ingest("same", [a, b])
    assert len(store.items) == 2
    assert all(c["localization"] == "coarse" for c in store.items.values())


def test_global_rules_require_multiple_exploration_groups(tmp_path):
    from scripts.bootstrap_primitive_memory import rule_drafts

    first = validated_card("forest", "first")
    second = validated_card("desert", "second")
    for card in (first, second):
        card.procedure.append(
            card.procedure[0].model_copy(update={"action": "RECHECK_REGION"})
        )
    rules = rule_drafts([first, second])
    assert rules and rules[0]["status"] == "draft"
    rule = {k: v for k, v in rules[0].items() if k != "status"}
    rule["verifications"] = [v.model_dump() for v in first.verifications]
    MemoryStore(tmp_path).publish("rules", [first, second], [rule])
    retrieved = MemoryStore(tmp_path).retrieve(["single_hit"], {"primitive": "1"})
    assert len(retrieved["global_rules"]) == 1
    assert "verifications" not in retrieved["global_rules"][0]


def test_movement_uses_observation_yaw_and_ned_up(observed):
    root, frame, store, candidate = observed
    frame.drone_position = (10, 20, -30)
    frame.camera_pose.orientation_xyzw = (0, 0, 2**-0.5, 2**-0.5)
    (root / frame.frame_id / "observation.json").write_text(frame.model_dump_json())
    client, api = Mock(), Mock()
    adapter = ReviewAdapter(
        store,
        Mock(),
        observations=root,
        client=client,
        api=api,
        vehicle="Drone0",
        offset=(100, 200, 300),
        terrain=Mock(),
        active_motion=True,
    )
    adapter.terrain.highest.return_value = 0
    points = iter([(10, 20, -30), (7, 22, -34)])
    adapter.current = lambda: next(points)
    adapter.stabilize = Mock()
    adapter.aim = Mock()
    adapter.capture = Mock(return_value={"observations": []})
    c = command(
        "MOVE_TO_VIEWPOINT",
        args={"offset_forward_right_up_m": [2, 3, 4], "yaw_deg": 0, "pitch_deg": -74},
    )
    c.candidate_id = candidate["candidate_id"]
    adapter.execute(c, Mock())
    args = client.moveToPositionAsync.call_args.args
    assert args[:3] == pytest.approx((-93, -178, -334))
    client.cancelLastTask.assert_called_once()


def test_imaging_unsupported_is_explicit(observed):
    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root)
    c = command("SET_IMAGING", args={"fov_deg": 60})
    c.candidate_id = candidate["candidate_id"]
    with pytest.raises(NotImplementedError, match="disabled"):
        adapter.execute(c, Mock())


def test_independent_evaluation_counts_false_rejection():
    from scripts.evaluate_primitive_review import evaluate

    report = dict(
        run_id="r",
        people_results=[
            dict(id="c", identity="rejected_nonperson", status="candidate")
        ],
    )
    result = evaluate(
        report, {"candidates": [{"candidate_id": "c", "is_person": True}]}
    )
    assert result["false_rejection"] == 1
    assert result["confirmed_correct"] == 0


def test_closed_loop_refreshes_visual_input_even_with_no_detection(observed):
    from backend.brain.primitive_planning import FixedReviewProvider, review_loop

    root, frame, store, candidate = observed
    fresh = frame.model_copy(update={"frame_id": "b" * 32})
    save_observation(
        root,
        fresh,
        Image.new("RGB", (32, 32), "white"),
        np.full((32, 32), 10, dtype=np.float32),
    )
    adapter = ReviewAdapter(
        store, lambda: dict(frame_id=fresh.frame_id, detections=[]), observations=root
    )
    adapter.stabilize = Mock()
    provider = FixedReviewProvider()
    original = provider.decide
    seen = []

    def decide(context, images):
        seen.append((context["reference_frame"], images[0]["frame_id"]))
        return original(context, images)

    provider.decide = decide
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    results = review_loop(runtime, provider, candidate["candidate_id"], max_turns=2)
    assert all(r["status"] == "success" for r in results)
    assert seen == [(frame.frame_id, frame.frame_id), (fresh.frame_id, fresh.frame_id)]
    assert candidate["identity"] == "unresolved"
    assert runtime.states["Drone0"] == "REVIEW_INCOMPLETE"
    assert "RESUME_SEARCH" not in [c["action"] for c in runtime.commands.values()]


def test_model_failure_releases_resources_without_resuming_incomplete_review(observed):
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root)
    planner = Mock()
    planner.name = "failure-test"
    planner.last_request_bytes = 0
    planner.decide.side_effect = RuntimeError("model timed out")
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    with pytest.raises(RuntimeError, match="timed out"):
        review_loop(runtime, planner, candidate["candidate_id"])
    assert runtime.states["Drone0"] == "REVIEW_INCOMPLETE"
    assert not runtime.commands
    assert candidate["identity"] == "unresolved"


def test_2d_association_requires_fresh_stable_view(observed):
    root, frame, store, candidate = observed
    meta = dict(
        vehicle_name="Drone0",
        captured_at="2026-11-25T01:00:00+00:00",
        camera_pose=frame.camera_pose.model_dump(),
        camera_intrinsics=frame.camera_intrinsics.model_dump(),
    )
    store.frames[frame.frame_id] = meta
    new = dict(meta, captured_at="2026-11-25T01:00:01+00:00")
    assert store.ingest("b", [detection()], observation=new)[0] is candidate
    old = dict(meta, captured_at="2026-11-25T01:01:00+00:00")
    assert store.ingest("c", [detection()], observation=old)[0] is not candidate


def test_nonperson_needs_independent_audit_not_absence():
    store = CandidateStore()
    d = detection()
    d.update(ned_m=[1, 2, 3], depth_spread_m=0.1)
    candidate = store.ingest("a", [d])[0]
    store.ingest("b", [d])
    ids = [e["evidence_id"] for e in candidate["evidence"]]
    with pytest.raises(ValueError):
        store.update(candidate["candidate_id"], "rejected_nonperson", ids, "no pose")
    for eid in ids:
        store.review_evidence(
            candidate["candidate_id"],
            eid,
            "rejected_nonperson",
            reviewer="image-audit",
            source="human-observed-image",
        )
    store.update(
        candidate["candidate_id"], "rejected_nonperson", ids, "audited two images"
    )
    assert candidate["identity"] == "rejected_nonperson"
    store.ingest("c", [d])
    assert candidate["identity"] == "pending"


def test_successful_terminal_update_immediately_resumes(observed):
    from backend.brain.primitive_planning import review_loop

    root, frame, store, candidate = observed
    fresh = frame.model_copy(update={"frame_id": "b" * 32})
    save_observation(
        root, fresh, Image.new("RGB", (32, 32)), np.full((32, 32), 10, dtype=np.float32)
    )
    for fid in (frame.frame_id, fresh.frame_id):
        d = detection(pose_supported=True)
        d.update(ned_m=[1, 2, 3], depth_spread_m=0.1)
        store.ingest(fid, [d])
    ids = [e["evidence_id"] for e in candidate["evidence"]]
    # Existing 2D first frame is enriched by pose verification, not counted twice.
    adapter = ReviewAdapter(store, Mock(), observations=root)
    planner = Mock(name="terminal")
    planner.name = "terminal"
    planner.last_request_bytes = 0
    c = command(
        "UPDATE_CANDIDATE", args={"identity": "confirmed_person", "evidence_ids": ids}
    )
    c.candidate_id = candidate["candidate_id"]
    planner.decide.return_value = c
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    results = review_loop(runtime, planner, candidate["candidate_id"])
    assert planner.decide.call_count == 1
    assert [runtime.commands[r["command_id"]]["action"] for r in results] == [
        "UPDATE_CANDIDATE",
        "RESUME_SEARCH",
    ]


def test_repeated_analysis_is_not_executed_again(observed):
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root)
    planner = Mock()
    planner.name, planner.last_request_bytes = "repeat", 0

    def decide(context, images):
        c = command("REQUEST_EVIDENCE")
        c.command_id = str(planner.decide.call_count)
        c.candidate_id = candidate["candidate_id"]
        return c

    planner.decide.side_effect = decide
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    results = review_loop(runtime, planner, candidate["candidate_id"])
    assert planner.decide.call_count == 2
    assert len(results) == 1  # Cleanup cannot become a successful RESUME_SEARCH.
    assert runtime.states["Drone0"] == "REVIEW_INCOMPLETE"


def test_scanning_records_partial_coverage(observed):
    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root, active_motion=True)
    adapter.aim = Mock(side_effect=[None, TimeoutError("scan deadline")])
    adapter.stabilize = Mock()
    adapter.capture = Mock(return_value={"observations": []})
    c = command("SCAN_LOCAL_REGION", args={"yaw_offsets_deg": [0, 5, 10]})
    c.candidate_id = candidate["candidate_id"]
    result = adapter.execute(c, Mock())
    assert result["status"] == "partial"
    assert result["covered_yaw_deg"] == [0]
    assert result["remaining_yaw_deg"] == [5, 10]


def test_bootstrap_reset_exits_without_resuming_old_route(observed):
    from backend.brain.bootstrap_memory import BootstrapMemory
    from backend.brain.primitive_planning import review_loop
    from backend.simulation.primitive_runtime import ResetRequested

    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root, allow_reset=True)
    memory = BootstrapMemory(root / "working.json")
    memory.initialize(max_model_calls=5)
    planner = Mock()
    planner.name, planner.last_request_bytes = "reset-test", 0
    c = command("RESET", args={"reason": "cannot recover this attempt"})
    c.candidate_id = candidate["candidate_id"]
    planner.decide.return_value = c
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    with pytest.raises(ResetRequested):
        review_loop(
            runtime,
            planner,
            candidate["candidate_id"],
            bootstrap_memory=memory,
            case_group="g",
        )
    assert [c["action"] for c in runtime.commands.values()] == ["RESET"]
    assert (
        memory.context("g")["task_experience"][-1]["execution_status"]
        == "reset_requested"
    )


def test_next_decision_reads_live_diagnosis_and_keeps_it_unverified(observed):
    from backend.brain.bootstrap_memory import BootstrapMemory
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root, allow_reset=True)
    memory = BootstrapMemory(root / "working.json")
    memory.initialize(max_model_calls=5)
    planner = Mock()
    planner.name, planner.last_request_bytes = "memory-test", 0

    def decide(context, images):
        if context["turn"] == 0:
            c = command("REQUEST_EVIDENCE")
        else:
            experience = context["exploration_memory"]["task_experience"]
            assert experience[-1]["action"] == "REQUEST_EVIDENCE"
            c = command("UPDATE_CANDIDATE", args={"identity": "unresolved"})
            c.command_id = "two"
            from backend.brain.bootstrap_memory import BootstrapNote

            c.bootstrap_note = BootstrapNote(
                based_on_command_id=context["previous_result"]["command_id"],
                outcome="progress",
                summary="Additional image context inspected.",
                rule_hypothesis="Inspect context when candidate crop is ambiguous.",
            )
        c.candidate_id = candidate["candidate_id"]
        return c

    planner.decide.side_effect = decide
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    review_loop(
        runtime,
        planner,
        candidate["candidate_id"],
        bootstrap_memory=memory,
        case_group="g",
        max_turns=2,
    )
    assert memory.context("g")["global_hypotheses"][0]["status"] == "draft"


def test_model_reused_ids_cannot_abort_later_reviews(observed):
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    runtime = PrimitiveRuntime(
        root / "runtime", ReviewAdapter(store, Mock(), observations=root)
    )
    planner = Mock()
    planner.name, planner.last_request_bytes = "reused-ids", 0

    def decide(context, images):
        c = command("REQUEST_EVIDENCE" if context["turn"] == 0 else "UPDATE_CANDIDATE")
        c.command_id = "same-model-id"
        c.candidate_id = candidate["candidate_id"]
        return c

    planner.decide.side_effect = decide
    for attempt in range(2):
        if attempt:
            candidate = store.ingest(
                "a" * 32, [dict(detection(), bbox=[20, 5, 30, 20])]
            )[0]
        runtime = PrimitiveRuntime(root / "runtime", runtime.adapter)
        assert all(
            r["status"] == "success"
            for r in review_loop(
                runtime, planner, candidate["candidate_id"], max_turns=2
            )
        )
    assert len(runtime.commands) == 4
    assert len({c["candidate_id"] for c in runtime.commands.values()}) == 2


@pytest.mark.parametrize("identity", ["pending", "reviewing", "unresolved"])
def test_resume_search_cannot_complete_an_unfinished_review(observed, identity):
    root, _, store, candidate = observed
    candidate["identity"] = identity
    adapter = ReviewAdapter(store, Mock(), observations=root)
    adapter.restore_search_camera = Mock()
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    c = command("RESUME_SEARCH")
    c.candidate_id = candidate["candidate_id"]
    result = runtime.execute(c)
    assert result["status"] == "failed"
    assert "requires a completed review" in result["reason"]
    adapter.restore_search_camera.assert_not_called()
    assert candidate["identity"] == identity


def test_invalid_resume_returns_feedback_and_review_can_continue(observed):
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root)
    planner = Mock()
    planner.name, planner.last_request_bytes = "early-exit", 0

    def decide(context, images):
        if context["turn"]:
            assert context["previous_result"]["status"] == "failed"
            assert not context["review_progress"]["resume_search_allowed"]
        c = command("REQUEST_EVIDENCE" if context["turn"] else "RESUME_SEARCH")
        c.candidate_id = candidate["candidate_id"]
        return c

    planner.decide.side_effect = decide
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    results = review_loop(runtime, planner, candidate["candidate_id"], max_turns=2)
    assert [r["status"] for r in results] == ["failed", "success"]
    assert candidate["identity"] == "unresolved"
    assert runtime.states["Drone0"] == "REVIEW_INCOMPLETE"


@pytest.mark.parametrize("identity", ["confirmed_person", "rejected_nonperson"])
def test_resume_is_permitted_after_evidence_backed_terminal_identity(
    observed, identity
):
    root, frame, store, candidate = observed
    d = detection(pose_supported=True)
    d.update(ned_m=[1, 2, 3], depth_spread_m=0.1)
    store.ingest(frame.frame_id, [d])
    store.ingest("b" * 32, [d])
    ids = [e["evidence_id"] for e in candidate["evidence"]]
    if identity == "rejected_nonperson":
        for eid in ids:
            store.review_evidence(
                candidate["candidate_id"],
                eid,
                identity,
                reviewer="test-audit",
                source="human-observed-image",
            )
    store.update(candidate["candidate_id"], identity, ids, "review complete")
    adapter = ReviewAdapter(store, Mock(), observations=root)
    adapter.restore_search_camera = Mock()
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    c = command("RESUME_SEARCH")
    c.candidate_id = candidate["candidate_id"]
    result = runtime.execute(c)
    assert result["status"] == "success" and result["review_completed"]
    assert result["identity"] == identity
    adapter.restore_search_camera.assert_called_once()


def test_binding_does_not_mutate_model_commands_and_resolves_previous_note_alias(
    observed,
):
    from backend.brain.bootstrap_memory import BootstrapMemory, BootstrapNote
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    memory = BootstrapMemory(root / "working.json")
    memory.initialize(max_model_calls=4)
    first = command("REQUEST_EVIDENCE")
    second = command("UPDATE_CANDIDATE", args={"identity": "unresolved"})
    for c in (first, second):
        c.command_id = "reused-model-id"
        c.candidate_id = candidate["candidate_id"]
    second.bootstrap_note = BootstrapNote(
        based_on_command_id="reused-model-id",
        outcome="progress",
        summary="Inspected image context.",
        rule_hypothesis="Inspect context before judging a silhouette.",
    )
    planner = Mock(name="aliases")
    planner.decide.side_effect = [first, second]
    planner.name, planner.last_request_bytes = "aliases", 0
    runtime = PrimitiveRuntime(
        root / "runtime", ReviewAdapter(store, Mock(), observations=root)
    )
    results = review_loop(
        runtime,
        planner,
        candidate["candidate_id"],
        max_turns=2,
        bootstrap_memory=memory,
        case_group="g",
    )
    assert len({r["command_id"] for r in results}) == 2
    assert first.command_id == second.command_id == "reused-model-id"
    assert second.bootstrap_note.based_on_command_id == "reused-model-id"
    diagnosis = memory.context("g")["task_experience"][-1]["agent_diagnosis"]
    assert diagnosis["based_on_command_id"] == results[0]["command_id"]


def test_management_only_card_cannot_be_published(tmp_path):
    card = validated_card()
    card.procedure = [card.procedure[0].model_copy(update={"action": "RESUME_SEARCH"})]
    with pytest.raises(ValueError, match="management-only"):
        MemoryStore(tmp_path).publish("bad-management", [card], [])


def test_bootstrap_capture_skips_camera_and_returns_actual_conflicting_positions(
    observed,
):
    root, frame, store, candidate = observed
    camera = Mock()
    adapter = ReviewAdapter(store, camera, observations=root, allow_reset=True)
    adapter.current = Mock(return_value=(1, 0, -20))
    adapter.stabilize = Mock()
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    c = command()
    c.candidate_id = candidate["candidate_id"]
    result = runtime.execute(c)
    assert result["status"] == "failed" and result["capture_skipped"]
    camera.assert_not_called()
    assert not result["new_physical_observation"] and result["observations"] == []
    rejection = result["capture_rejection"]
    assert rejection["current_position_ned_m"] == (1, 0, -20)
    assert rejection["coordinate_frame"] == "map_AirSim_NED_m"
    conflict = rejection["conflicting_viewpoints"][0]
    assert conflict["frame_id"] == frame.frame_id
    assert conflict["position_ned_m"] == (0, 0, -20)
    assert conflict["distance_m"] == 1
    assert len(candidate["evidence"]) == 1 and not candidate.get("inspections")


@pytest.mark.parametrize("actual_north,expected", [(2, "failed"), (12, "success")])
def test_moved_capture_uses_reached_position_instead_of_requested_target(
    observed, actual_north, expected
):
    root, _, store, candidate = observed
    camera = Mock(
        return_value=dict(
            frame_id="b" * 32, detections=[], drone_ned_m=[actual_north, 0, -20]
        )
    )
    adapter = ReviewAdapter(
        store,
        camera,
        observations=root,
        client=Mock(),
        terrain=Mock(),
        active_motion=True,
        allow_reset=True,
    )
    adapter.terrain.highest.return_value = 0
    # Flight reaches the command's target, then its actual capture pose differs.
    adapter.current = Mock(
        side_effect=[(0, 0, -20), (10, 0, -20), (actual_north, 0, -20)]
    )
    adapter.aim, adapter.stabilize = Mock(), Mock()
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    c = command(
        "MOVE_TO_VIEWPOINT",
        args={"ned_m": [10, 0, -20], "yaw_deg": 0, "pitch_deg": -74},
        limits={"max_move_m": 15},
    )
    c.candidate_id = candidate["candidate_id"]
    result = runtime.execute(c)
    assert result["status"] == expected
    assert camera.call_count == int(expected == "success")
    if expected == "failed":
        assert result["capture_rejection"]["current_position_ned_m"] == (2, 0, -20)


def test_bootstrap_batch_retains_first_capture_but_blocks_same_position_again(observed):
    root, _, store, candidate = observed
    camera = Mock(
        return_value=dict(frame_id="b" * 32, detections=[], drone_ned_m=[12, 0, -20])
    )
    adapter = ReviewAdapter(store, camera, observations=root, allow_reset=True)
    adapter.current, adapter.stabilize = Mock(return_value=(12, 0, -20)), Mock()
    c = command(args={"count": 2})
    c.candidate_id = candidate["candidate_id"]
    result = PrimitiveRuntime(root / "runtime", adapter).execute(c)
    assert result["status"] == "partial" and result["new_physical_observation"]
    assert camera.call_count == 1 and len(result["observations"]) == 1
    assert (
        result["capture_rejection"]["conflicting_viewpoints"][0]["frame_id"] == "b" * 32
    )


def test_bootstrap_scan_cannot_hide_rejection_inside_a_successful_scan(observed):
    root, _, store, candidate = observed
    camera = Mock()
    adapter = ReviewAdapter(
        store, camera, observations=root, allow_reset=True, active_motion=True
    )
    adapter.current = Mock(return_value=(0, 0, -20))
    adapter.aim, adapter.stabilize = Mock(), Mock()
    c = command("SCAN_LOCAL_REGION", args={"yaw_offsets_deg": [0, 5]})
    c.candidate_id = candidate["candidate_id"]
    result = PrimitiveRuntime(root / "runtime", adapter).execute(c)
    assert result["status"] == "failed" and result["capture_skipped"]
    assert not result["new_physical_observation"]
    assert result["covered_yaw_deg"] == [] and result["remaining_yaw_deg"] == [0, 5]
    assert result["capture_rejection"]["current_position_ned_m"] == (0, 0, -20)
    camera.assert_not_called()


def test_bootstrap_rejection_is_delivered_to_the_next_model_decision(observed):
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    camera = Mock()
    adapter = ReviewAdapter(store, camera, observations=root, allow_reset=True)
    adapter.current, adapter.stabilize = Mock(return_value=(1, 0, -20)), Mock()
    planner = Mock()
    planner.name, planner.last_request_bytes = "spacing-test", 0

    def decide(context, images):
        policy = context["capabilities"]["confirmation_viewpoint_policy"]
        assert policy["enabled"] and policy["min_distance_m"] == 10
        if context["turn"]:
            rejected = context["previous_result"]["capture_rejection"]
            assert rejected["current_position_ned_m"] == (1, 0, -20)
            assert rejected["conflicting_viewpoints"][0]["position_ned_m"] == (
                0,
                0,
                -20,
            )
        c = command("REQUEST_EVIDENCE" if context["turn"] else "OBSERVE")
        c.candidate_id = candidate["candidate_id"]
        return c

    planner.decide.side_effect = decide
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    results = review_loop(runtime, planner, candidate["candidate_id"], max_turns=2)
    assert [r["status"] for r in results] == ["failed", "success"]
    assert planner.decide.call_count == 2
    camera.assert_not_called()


def test_shared_bootstrap_viewpoints_prevent_concurrent_nearby_captures():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints

    guard = BootstrapViewpoints(3)
    barrier = Barrier(2)

    def try_capture(index):
        barrier.wait(timeout=2)
        with guard.reserve(lambda: (index, 0, -20)) as (position, rejected):
            if rejected is None:
                guard.remember(str(index), position, str(index), "candidate")
            return rejected

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(try_capture, [10, 11]))
    assert sum(r is None for r in outcomes) == 1
    rejection = next(r for r in outcomes if r is not None)
    assert rejection["conflicting_viewpoints"][0]["distance_m"] == 1
    assert len(guard.positions) == 1


def test_viewpoint_distance_uses_map_offset_and_three_dimensions(observed):
    from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints

    root, _, store, _ = observed
    pose = SimpleNamespace(position=SimpleNamespace(x_val=1, y_val=2, z_val=-20))
    client = Mock()
    client.simGetVehiclePose.return_value = pose
    adapter = ReviewAdapter(
        store,
        Mock(),
        observations=root,
        client=client,
        vehicle="Scout2",
        offset=(100, 200, 5),
    )
    assert adapter.current() == (101, 202, -15)
    guard = BootstrapViewpoints(3)
    guard.remember("previous", (101, 202, -18), "Drone0", "first")
    with guard.reserve(adapter.current) as (_, rejected):
        assert rejected is None  # Exactly the threshold, with vertical separation.
    with guard.reserve(lambda: (101, 202, -17)) as (_, rejected):
        assert rejected["conflicting_viewpoints"][0]["distance_m"] == 1


def test_normal_review_capture_has_no_bootstrap_position_guard(observed):
    root, _, store, candidate = observed
    camera = Mock(return_value=dict(frame_id="b" * 32, detections=[]))
    adapter = ReviewAdapter(store, camera, observations=root)
    adapter.stabilize = Mock()
    c = command()
    c.candidate_id = candidate["candidate_id"]
    result = PrimitiveRuntime(root / "runtime", adapter).execute(c)
    assert result["status"] == "success" and camera.call_count == 1
    assert not adapter.capabilities()["confirmation_viewpoint_policy"]["enabled"]


def test_complete_review_history_and_old_pixels_are_present_on_later_turns(observed):
    from backend.brain.primitive_planning import review_loop

    root, frame, store, candidate = observed
    fresh = frame.model_copy(update={"frame_id": "b" * 32})
    save_observation(
        root,
        fresh,
        Image.new("RGB", (32, 32), "white"),
        np.full((32, 32), 10, dtype=np.float32),
    )
    adapter = ReviewAdapter(
        store, lambda: dict(frame_id=fresh.frame_id, detections=[]), observations=root
    )
    adapter.stabilize = Mock()
    planner = Mock()
    planner.name, planner.last_request_bytes = "full-cycle", 0
    snapshots = []

    def decide(context, images):
        snapshots.append(context)
        assert len(context["review_history"]) == context["turn"]
        if context["turn"]:
            assert {i["frame_id"] for i in images} == {frame.frame_id, fresh.frame_id}
            first = context["review_history"][0]
            assert first["command"]["action"] == "OBSERVE"
            assert (
                first["command"]["rationale"]
                == "Acquire a different physical observation"
            )
            assert first["result"]["observations"][0]["frame_id"] == fresh.frame_id
            assert first["input_context"]["reference_frame"] == frame.frame_id
            assert "review_history" not in first["input_context"]
        if context["turn"] == 2:
            assert (
                context["review_history"][1]["command"]["action"] == "REQUEST_EVIDENCE"
            )
            assert context["review_history"][1]["returned_image_metadata"]
        actions = ["OBSERVE", "REQUEST_EVIDENCE", "UPDATE_CANDIDATE"]
        c = command(actions[context["turn"]])
        c.rationale = (
            "Acquire a different physical observation"
            if not context["turn"]
            else "Review the complete cycle"
        )
        c.candidate_id = candidate["candidate_id"]
        c.based_on_observation = context["reference_frame"]
        return c

    planner.decide.side_effect = decide
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    results = review_loop(runtime, planner, candidate["candidate_id"], max_turns=3)
    assert len(results) == 3 and candidate["identity"] == "unresolved"
    assert snapshots[0]["candidate"]["identity"] == "pending"
    assert len(snapshots[1]["review_history"]) == 1
    rows = [
        json.loads(line)
        for line in (root / "runtime/review-transcript.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 3
    assert "data:image" not in json.dumps(rows)


def test_full_history_budget_stops_instead_of_silently_dropping_context(observed):
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    runtime = PrimitiveRuntime(
        root / "runtime", ReviewAdapter(store, Mock(), observations=root)
    )
    planner = Mock()
    results = review_loop(
        runtime, planner, candidate["candidate_id"], max_model_bytes=1
    )
    assert results == []
    planner.decide.assert_not_called()
    exit_row = json.loads((root / "runtime/review-exits.jsonl").read_text())
    assert exit_row["reason"] == "complete_history_exceeds_byte_budget"
    assert exit_row["history_truncated"] is False


def test_high_altitude_far_translation_still_needs_target_centered_angle():
    from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints

    guard = BootstrapViewpoints(10, 20)
    guard.remember("old", (0, 0, -100), "Drone0", "candidate")
    with guard.reserve(lambda: (20, 0, -100), "candidate", (0, 0, 0)) as (_, rejected):
        assert rejected["code"] == "view_angle_too_similar"
        assert rejected["conflicting_viewpoints"] == []
        assert rejected["similar_angle_viewpoints"][0][
            "view_angle_deg"
        ] == pytest.approx(11.309932, abs=1e-5)
    with guard.reserve(lambda: (50, 0, -100), "candidate", (0, 0, 0)) as (_, rejected):
        assert rejected is None


def test_shared_source_frame_participates_in_each_candidates_angle_guard():
    from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints

    guard = BootstrapViewpoints(10, 20)
    guard.remember("frame", (0, 0, -100), "Scout2", "first")
    guard.remember("frame", (0, 0, -100), "Scout2", "second")
    with guard.reserve(lambda: (20, 0, -100), "second", (0, 0, 0)) as (_, rejected):
        assert rejected["code"] == "view_angle_too_similar"


def test_old_pose_supported_frames_cannot_bypass_confirmation_geometry(observed):
    root, frame, store, candidate = observed
    d = detection(pose_supported=True)
    d.update(ned_m=[0, 0, 0], depth_spread_m=0.1)
    store.ingest(frame.frame_id, [d])
    fresh = frame.model_copy(
        update={"frame_id": "b" * 32, "drone_position": (0, 0, -40)}
    )
    save_observation(
        root, fresh, Image.new("RGB", (32, 32)), np.full((32, 32), 10, dtype=np.float32)
    )
    store.ingest(fresh.frame_id, [d])
    assert candidate["localization"] == "valid"
    adapter = ReviewAdapter(store, Mock(), observations=root, allow_reset=True)
    c = command(
        "UPDATE_CANDIDATE",
        args={
            "identity": "confirmed_person",
            "evidence_ids": [e["evidence_id"] for e in candidate["evidence"]],
        },
    )
    c.candidate_id = candidate["candidate_id"]
    result = PrimitiveRuntime(root / "runtime", adapter).execute(c)
    assert result["status"] == "failed"
    conflict = result["confirmation_rejection"]["conflicts"][0]
    assert conflict["distance_m"] == 20 and conflict["view_angle_deg"] == 0
    assert candidate["identity"] == "pending"


@pytest.fixture
def orbit_setup(observed):
    root, frame, store, candidate = observed
    start = (200, 200, -80)
    frame = frame.model_copy(update={"drone_position": start})
    (root / frame.frame_id / "observation.json").write_text(frame.model_dump_json())
    candidate.update(ned_m=[100, 200, 0], localization="valid")
    current = list(start)
    client = Mock()
    client.simGetCollisionInfo.return_value = SimpleNamespace(
        has_collided=False, time_stamp=0
    )

    def move(n, e, d, *args, **kwargs):
        current[:] = [n + 100, e + 200, d + 5]

    client.moveToPositionAsync.side_effect = move
    camera = Mock(
        side_effect=lambda: dict(
            frame_id="b" * 32, detections=[], drone_ned_m=list(current)
        )
    )
    adapter = ReviewAdapter(
        store,
        camera,
        observations=root,
        client=client,
        offset=(100, 200, 5),
        terrain=Mock(),
        active_motion=True,
        allow_reset=True,
    )
    adapter.current = lambda: tuple(current)
    adapter.terrain.highest.return_value = 0
    adapter.point_at_focus, adapter.stabilize = Mock(), Mock()
    c = command(
        "MOVE_TO_VIEWPOINT",
        args={"orbit_delta_deg": 60},
        limits={"max_move_m": 120, "timeout_s": 60},
    )
    c.candidate_id = candidate["candidate_id"]
    return adapter, c, camera, current


def test_target_orbit_uses_small_checked_segments_and_one_final_capture(
    orbit_setup, tmp_path
):
    import math

    adapter, c, camera, current = orbit_setup
    result = PrimitiveRuntime(tmp_path / "orbit-runtime", adapter).execute(c)
    assert result["status"] == "success" and result["orbit_completed"]
    assert result["path_length_m"] == pytest.approx(104.7, abs=0.1)
    points = result["completed_waypoints_ned_m"]
    assert len(points) == 18 and adapter.client.moveToPositionAsync.call_count == 18
    assert all(
        math.dist(a, b) <= 6
        for a, b in zip([(200, 200, -80)] + points[:-1], points, strict=True)
    )
    assert all(
        math.dist(p[:2], (100, 200)) == pytest.approx(100) and p[2] == -80
        for p in points
    )
    assert current == pytest.approx((150, 286.60254, -80))
    assert camera.call_count == 1 and adapter.point_at_focus.call_count == 18
    adapter.client.cancelLastTask.assert_called_once()


@pytest.mark.parametrize(
    "failure", ["terrain", "localization", "budget", "not_bootstrap", "collision"]
)
def test_unsafe_or_unavailable_orbit_never_starts_or_captures(
    orbit_setup, tmp_path, failure
):
    adapter, c, camera, _ = orbit_setup
    if failure == "terrain":
        adapter.terrain.highest.return_value = -100
    elif failure == "localization":
        adapter.candidates.items[c.candidate_id]["localization"] = "coarse"
    elif failure == "budget":
        c.limits.max_move_m = 8
    elif failure == "not_bootstrap":
        adapter.bootstrap_viewpoints = None
    else:
        adapter.client.simGetCollisionInfo.return_value = SimpleNamespace(
            has_collided=True, time_stamp=2
        )
    result = PrimitiveRuntime(tmp_path / "orbit-runtime", adapter).execute(c)
    assert result["status"] in {"failed", "unsupported"}
    adapter.client.moveToPositionAsync.assert_not_called()
    camera.assert_not_called()


def test_orbit_interruption_preserves_progress_and_cancels_flight(
    orbit_setup, tmp_path
):
    adapter, c, camera, _ = orbit_setup
    adapter.point_at_focus.side_effect = TimeoutError("deadline")
    result = PrimitiveRuntime(tmp_path / "orbit-runtime", adapter).execute(c)
    assert result["status"] == "partial" and not result["orbit_completed"]
    assert len(result["completed_waypoints_ned_m"]) == 1
    assert len(result["remaining_waypoints_ned_m"]) == 17
    adapter.client.cancelLastTask.assert_called_once()
    camera.assert_not_called()


def test_protocol_validation_feedback_allows_repair_without_fake_execution(observed):
    from backend.brain.primitive_planning import review_loop

    root, _, store, candidate = observed
    adapter = ReviewAdapter(store, Mock(), observations=root)
    provider = VisualPrimitiveProvider(
        base_url="http://localhost", model="protocol-repair"
    )

    def decide(context, images):
        if context["turn"] == 0:
            provider.last_validation_response = (
                '{"action":"MOVE_TO_VIEWPOINT","limits":{"max_move_m":25}}'
            )
            raise ValueError("action-specific movement budget is invalid")
        assert context["previous_result"]["dispatched"] is False
        assert context["last_executed_command_id"] is None
        assert context["review_history"][0]["result"]["validation_response"]
        c = command("REQUEST_EVIDENCE")
        c.candidate_id = candidate["candidate_id"]
        return c

    provider.decide = decide
    runtime = PrimitiveRuntime(root / "runtime", adapter)
    results = review_loop(runtime, provider, candidate["candidate_id"], max_turns=2)
    assert [r["status"] for r in results] == ["failed", "success"]
    assert len(runtime.commands) == 1


def test_coarse_hit_exposes_margin_aware_absolute_refinement_positions(orbit_setup):
    adapter, c, _, _ = orbit_setup
    adapter.candidates.items[c.candidate_id]["localization"] = "coarse"
    plan = adapter.viewpoint_plan(c.candidate_id)
    assert plan["orbit_options"] == []
    options = plan["localization_refinement_options"]
    assert len(options) == 2
    assert all(
        o["terrain_clearance_ok"] and o["passes_recorded_viewpoint_geometry"]
        for o in options
    )
    assert all(o["limits"]["max_move_m"] == 15 and o["count"] == 1 for o in options)
