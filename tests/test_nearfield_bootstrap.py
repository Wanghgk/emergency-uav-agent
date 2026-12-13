import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.cerebellum.visdrone import VisDronePersonDetector
from backend.simulation.candidates import CandidateStore
from backend.simulation.nearfield import (
    NearfieldScene,
    checkpoint_candidates,
    choose_person_position,
    intended_detection,
)
from scripts import run_nearfield_bootstrap as runner
from scripts.audit_primitive_bootstrap import evaluation_targets
from scripts.primitive_exploration import ExplorationCase, mission_command


@pytest.fixture
def initializer(tmp_path, monkeypatch):
    scene = NearfieldScene(center_ned_m=(100, 200, 0))
    position = (90, 200, -14)
    person = (108, 200, 0)
    args = SimpleNamespace(checkpoint=tmp_path / "initial.json")
    task = SimpleNamespace(map_name="lopnur")
    detector_hit = dict(
        category="person",
        confidence=0.8,
        bbox=[12, 12, 25, 40],
        ned_m=[108, 200, -1],
        pose_supported=True,
        depth_spread_m=0.2,
    )
    item = dict(
        frame_id="a" * 32,
        detections=[detector_hit],
        vehicle_name="Drone0",
        drone_ned_m=position,
    )
    monkeypatch.setattr(runner, "remove_official_people", Mock(return_value=3))
    monkeypatch.setattr(
        runner, "place_person", Mock(return_value=("new-person", person))
    )
    monkeypatch.setattr(runner, "choose_person_position", Mock(return_value=person))
    monkeypatch.setattr(
        runner, "checkpoint_candidates", Mock(return_value=[(position, 0, -38)])
    )
    monkeypatch.setattr(runner, "restore_view", Mock())
    monkeypatch.setattr(
        runner,
        "load_observation",
        Mock(
            return_value=(
                SimpleNamespace(
                    drone_position=position, drone_orientation=(0, 0, 0, 1)
                ),
                None,
                None,
            )
        ),
    )
    monkeypatch.setattr(runner.time, "sleep", lambda *_: None)
    client = Mock()
    client.simListSceneObjects.return_value = []
    client.simGetObjectPose.return_value = SimpleNamespace(
        position=SimpleNamespace(x_val=108, y_val=200, z_val=0)
    )
    return args, task, scene, person, position, item, client


def test_first_real_detection_saves_checkpoint_without_confirming_identity(initializer):
    args, task, scene, person, position, item, client = initializer
    sample = Mock(return_value=item)
    first, hit, ready = runner.initialize(
        client, Mock(), args, task, scene, Mock(), (0, 0, 0), sample
    )
    state = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    assert state["private_person"]["position_ned_m"] == list(person)
    assert state["drone_position_ned_m"] == list(position)
    assert state["time_of_day"] == 1200 and state["weather_id"] == 0
    assert not ready["restored"] and ready["first_observation"] == item["frame_id"]
    assert "private_person" not in first and "is_person" not in hit
    candidate = CandidateStore().ingest(
        first["frame_id"], first["detections"], observation=first
    )[0]
    assert candidate["identity"] == "pending"
    assert candidate["localization"] == "coarse"


def test_checkpoint_restore_uses_same_state_but_fresh_pixels_and_detection(initializer):
    args, task, scene, person, position, item, client = initializer
    runner.initialize(
        client, Mock(), args, task, scene, Mock(), (0, 0, 0), lambda: item
    )
    original = args.checkpoint.read_bytes()
    runner.choose_person_position.reset_mock()
    runner.checkpoint_candidates.reset_mock()
    fresh = {**item, "frame_id": "b" * 32}
    first, _, ready = runner.initialize(
        client, Mock(), args, task, scene, Mock(), (0, 0, 0), lambda: fresh
    )
    assert ready["restored"] and first["frame_id"] == "b" * 32
    assert ready["position_error_m"] == 0
    assert args.checkpoint.read_bytes() == original
    runner.choose_person_position.assert_not_called()
    runner.checkpoint_candidates.assert_not_called()
    call = runner.restore_view.call_args
    assert call.args[3] == list(position)
    assert call.args[7] == [0, 0, 0, 1]
    assert call.kwargs["camera_mount"] == (0, 0, 0.6)


@pytest.mark.parametrize("stratum", [None, "forest", "open", "rough"])
@pytest.mark.parametrize("confidence", [0.39, 0.4, 0.52])
def test_all_strata_use_the_same_first_detection_threshold(
    initializer, stratum, confidence
):
    args, task, scene, _, _, item, client = initializer
    scene.environment_stratum = stratum
    item["detections"][0].update(confidence=confidence, pose_supported=False)
    if confidence < 0.4:
        with pytest.raises(RuntimeError, match="no valid first person detection"):
            runner.initialize(
                client, Mock(), args, task, scene, Mock(), (0, 0, 0), lambda: item
            )
        assert not args.checkpoint.exists()
    else:
        _, hit, _ = runner.initialize(
            client, Mock(), args, task, scene, Mock(), (0, 0, 0), lambda: item
        )
        assert hit["confidence"] == confidence
        assert not hit["pose_supported"]
        assert args.checkpoint.exists()


def test_missing_detection_never_creates_a_fake_checkpoint(initializer):
    args, task, scene, _, _, _, client = initializer
    with pytest.raises(RuntimeError, match="no valid first person detection"):
        runner.initialize(
            client,
            Mock(),
            args,
            task,
            scene,
            Mock(),
            (0, 0, 0),
            lambda: dict(frame_id="a" * 32, detections=[]),
        )
    assert not args.checkpoint.exists()


def test_unknown_or_unrelated_detection_is_not_used_as_the_first_person(initializer):
    _, _, _, person, _, item, _ = initializer
    hit = item["detections"][0]
    assert (
        intended_detection({"detections": [{**hit, "pose_supported": False}]}, person)
        is None
    )
    assert (
        intended_detection({"detections": [{**hit, "ned_m": [0, 0, 0]}]}, person)
        is None
    )


def test_nearfield_command_bypasses_fleet_coverage_and_keeps_checkpoint_in_session(
    tmp_path,
):
    case = ExplorationCase(
        task_id=280,
        group_id="nearfield-lopnur-s0",
        split="exploration",
        tags=["single_hit", "nearfield"],
        compatibility={
            "primitive": "1",
            "detector": VisDronePersonDetector.model_version,
        },
    )
    memory = tmp_path / "session/working-memory.json"
    command = mission_command(
        case, "run", "deepseek", Path("alarms.json"), bootstrap_memory=memory
    )
    assert command[2] == "scripts.run_nearfield_bootstrap"
    checkpoint = Path(command[command.index("--checkpoint") + 1])
    assert checkpoint.parent == memory.parent / "initial-states"
    assert "--alarms" not in command and "--scouts" not in command
    with pytest.raises(ValueError, match="working memory"):
        mission_command(case, "run", "deepseek", Path("alarms.json"))


def test_synthetic_evaluation_uses_placed_person_not_official_targets(tmp_path):
    checkpoint = tmp_path / "state.json"
    checkpoint.write_text(
        json.dumps({"private_person": {"position_ned_m": [123, 456, -2]}})
    )
    report = {
        "profile": "nearfield-bootstrap",
        "private_checkpoint_ref": str(checkpoint),
    }
    truth, positions, protocol = evaluation_targets(
        report, [], SimpleNamespace(task_id=280), (0, 0, 0)
    )
    assert positions == [(123, 456)] and protocol == "synthetic_single_person"
    assert truth == [{"target_id": "synthetic-person"}]


def test_planner_context_only_exposes_coarse_public_area():
    context = runner.public_review_context(
        dict(
            north=100,
            east=200,
            half_width=35,
            expected_people=1,
            private_person=[108, 200, 0],
            private_checkpoint_ref="hidden.json",
        )
    )
    assert context["mode"] == "nearfield_first_detection"
    assert context["coarse_area"] == dict(
        north=100, east=200, half_width=35, expected_people=1
    )
    assert "private_person" not in json.dumps(context)
    assert "hidden.json" not in json.dumps(context)


def test_starting_height_clears_full_orbit_not_only_initial_view():
    scene = NearfieldScene(center_ned_m=(0, 0, 0))
    terrain = Mock()
    terrain.highest.side_effect = lambda a, b: -12 if a[0] < -5 and b[0] < -5 else 0
    positions = list(checkpoint_candidates(scene, (0, 0, 0), terrain))
    assert positions
    assert all(position[2] <= -24 for position, _, _ in positions)


def test_new_episode_selects_another_measured_flat_patch():
    scene = NearfieldScene(center_ned_m=(100, 200, 0))
    terrain = Mock()
    terrain.highest.return_value = 0
    first = choose_person_position(scene, terrain, rng=random.Random(7))
    second = choose_person_position(
        scene, terrain, previous=first, rng=random.Random(7)
    )
    assert math.dist(first[:2], second[:2]) >= 12
    assert all(abs(p[0] - 100) <= 24 and abs(p[1] - 200) <= 24 for p in (first, second))
    terrain.highest.return_value = float("nan")
    with pytest.raises(ValueError, match="terrain patch"):
        choose_person_position(scene, terrain, previous=first)


def test_reset_requires_existing_checkpoint_and_never_randomizes(initializer):
    args, task, scene, _, _, item, client = initializer
    args.restore_checkpoint = True
    with pytest.raises(ValueError, match="RESET checkpoint missing"):
        runner.initialize(
            client, Mock(), args, task, scene, Mock(), (0, 0, 0), lambda: item
        )
    runner.choose_person_position.assert_not_called()


def test_round_checkpoints_are_isolated_and_reset_reuses_current_file(tmp_path):
    case = ExplorationCase(
        task_id=280, group_id="map", split="exploration", tags=[], compatibility={}
    )

    def command(episode, **extra):
        return mission_command(
            case,
            "r",
            "fixed",
            Path("alarm.json"),
            bootstrap_memory=tmp_path / "working-memory.json",
            episode_id=episode,
            **extra,
        )

    first = command("first")
    second = command("second", previous_episode_id="first")
    reset = command("second", restore_checkpoint=True)

    def checkpoint(cmd):
        return cmd[cmd.index("--checkpoint") + 1]

    assert checkpoint(first) != checkpoint(second) == checkpoint(reset)
    assert second[second.index("--previous-checkpoint") + 1] == checkpoint(first)
    assert "--restore-checkpoint" in reset and "--previous-checkpoint" not in reset
