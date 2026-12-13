import json
from pathlib import Path
from queue import Queue
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.cerebellum.visdrone import VisDronePersonDetector
from scripts import bootstrap_loop
from scripts import primitive_exploration as exploration


def case_row(**changes):
    return dict(
        task_id=28,
        group_id="case",
        split="exploration",
        init_mode="coverage",
        tags=["single_hit"],
        compatibility={"primitive": "1", "detector": VisDronePersonDetector.model_version},
        **changes,
    )


def test_preflight_catches_scene_instance_split_aliases(monkeypatch):
    monkeypatch.setattr(
        exploration,
        "load_task",
        lambda *a: (SimpleNamespace(map_name="same", snapshot_id=1), None, None),
    )
    monkeypatch.setattr(exploration, "launch_args", lambda *a: [])
    second = case_row()
    second.update(task_id=29, group_id="other", split="test")
    with pytest.raises(ValueError, match="same official"):
        exploration.prepare_cases({"runs": [case_row(), second]})


def test_night_command_has_full_routes_and_active_budget():
    case = exploration.ExplorationCase(**case_row())
    command = exploration.mission_command(case, "r", "deepseek", Path("alarms.json"))
    assert "--primitive-motion" in command
    assert "--points-per-scout" not in command
    assert "--primitive-imaging" not in command
    assert command[command.index("--review-turns") + 1] == "0"
    command = exploration.mission_command(
        case,
        "r",
        "deepseek",
        Path("alarms.json"),
        bootstrap_memory=Path("working.json"),
    )
    assert command[command.index("--bootstrap-viewpoint-distance") + 1] == "10.0"
    assert command[command.index("--bootstrap-view-angle") + 1] == "20.0"
    with pytest.raises(ValueError):
        exploration.ExplorationCase(**case_row(min_viewpoint_distance_m=float("nan")))
    with pytest.raises(ValueError):
        exploration.ExplorationCase(**case_row(hidden_target=[1, 2, 3]))


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    models = Path(".external/models")
    models.mkdir(parents=True)
    for name in ("yolo11s-visdrone-person.onnx",):
        (models / name).write_bytes(b"test-weight")
    case = exploration.ExplorationCase(**case_row())
    monkeypatch.setattr(exploration, "prepare_cases", lambda m: [case])
    monkeypatch.setattr(bootstrap_loop, "primitive_provider", lambda m: None)
    Path("alarms.json").write_text('{"28":{}}')
    manifest = Path("cases.json")
    manifest.write_text(json.dumps({"runs": [case_row()], "alarms": "alarms.json"}))
    args = SimpleNamespace(
        root=Path("data"),
        session="night",
        manifest=manifest,
        planner="fixed",
        dry_run=False,
        task_timeout=60,
        session_seconds=600,
        max_model_calls=6,
    )

    class Probe:
        def settimeout(self, value):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def connect_ex(self, *a):
            return 1

    monkeypatch.setattr(bootstrap_loop.socket, "socket", Probe)
    return args, case


def test_dry_run_never_starts_process_or_calls_api(runner, monkeypatch):
    args, _ = runner
    args.dry_run = True
    process = Mock(side_effect=AssertionError("must not start"))
    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", process)
    exploration.run_exploration(args)
    assert not Path("data/bootstrap-sessions/night").exists()
    process.assert_not_called()


def test_night_session_resume_skips_completed_run(runner, monkeypatch):
    args, case = runner
    started = []

    class Process:
        def __init__(self, command, **kwargs):
            run_id = command[command.index("--run-id") + 1]
            started.append(run_id)
            report = Path("data/missions") / (run_id + ".json")
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(
                json.dumps(
                    dict(
                        run_id=run_id,
                        status="completed",
                        data_split="exploration",
                        case_group=case.group_id,
                        detector_version=case.compatibility["detector"],
                        people_results=[],
                    )
                )
            )

        def wait(self, **kwargs):
            Path("data/bootstrap-sessions/night/STOP").touch()
            return 0

    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", Process)
    exploration.run_exploration(args)
    exploration.run_exploration(args)
    assert len(started) == 1
    state = json.loads(Path("data/bootstrap-sessions/night/session.json").read_text())
    assert state["entries"][0]["status"] == "no_candidates"
    args.manifest.write_text(args.manifest.read_text() + " ")
    with pytest.raises(ValueError, match="configuration changed"):
        exploration.run_exploration(args)


@pytest.mark.parametrize("outcome", ["review_completed", "review_incomplete"])
def test_attempt_review_outcome_is_preserved_without_marking_group_solved(
    runner, monkeypatch, outcome
):
    args, case = runner
    runs = []

    class Process:
        def __init__(self, command, **kwargs):
            run_id = command[command.index("--run-id") + 1]
            runs.append(run_id)
            path = Path("data/missions") / (run_id + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    dict(
                        status=outcome,
                        data_split="exploration",
                        case_group=case.group_id,
                        detector_version=case.compatibility["detector"],
                        people_results=[],
                        bootstrap_outcome={
                            "status": outcome,
                            "independently_verified": False,
                        },
                    )
                )
            )

        def wait(self, **kwargs):
            if len(runs) == 2:
                Path("data/bootstrap-sessions/night/STOP").touch()
            return 0

    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", Process)
    exploration.run_exploration(args)
    state = json.loads(Path("data/bootstrap-sessions/night/session.json").read_text())
    assert (
        len(runs) == 2
    )  # Finishes the current attempt, not the entire budgeted session.
    assert all(e["status"] == outcome for e in state["entries"])
    assert all(
        e["review_outcome"]["independently_verified"] is False for e in state["entries"]
    )


def test_attempt_stop_prevents_every_worker_before_cancelling_and_records_one_outcome():
    from scripts.run_fleet import stop_primitive_attempt

    stop, lock, frames = Event(), Lock(), Queue()
    flags = {"Drone0": Event(), "Scout2": Event()}
    client = Mock()

    def cancel(**kwargs):
        assert stop.is_set() and all(flag.is_set() for flag in flags.values())
        assert frames.qsize() == 1

    client.cancelLastTask.side_effect = cancel
    kwargs = dict(
        status="review_completed",
        command_id="executed-resume",
        event_type="primitive_bootstrap_ended",
    )
    assert stop_primitive_attempt(
        stop, flags, client, ["Drone0", "Scout2", "Relay"], frames, lock, **kwargs
    )
    assert not stop_primitive_attempt(
        stop, flags, client, ["Drone0"], frames, lock, status="review_incomplete"
    )
    assert client.cancelLastTask.call_count == 3
    assert frames.get()["command_id"] == "executed-resume"


def test_adaptive_attempts_are_not_limited_to_two(runner, monkeypatch):
    args, case = runner
    runs = []

    class Process:
        def __init__(self, command, **kwargs):
            run = command[command.index("--run-id") + 1]
            runs.append(run)
            report = Path("data/missions") / (run + ".json")
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(
                json.dumps(
                    dict(
                        status="completed",
                        data_split="exploration",
                        case_group=case.group_id,
                        detector_version=case.compatibility["detector"],
                        people_results=[],
                        events=[
                            {"type": "fleet_ready", "vehicles": {"Drone0": [0, 0, -10]}}
                        ],
                    )
                )
            )
            assert "--bootstrap-memory" in command

        def wait(self, **kwargs):
            if len(runs) == 8:
                Path("data/bootstrap-sessions/night/STOP").touch()
            return 0

    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", Process)
    exploration.run_exploration(args)
    assert len(runs) == 8
    state = json.loads(Path("data/bootstrap-sessions/night/session.json").read_text())
    assert state["stop_reason"] == "user_stop_file"
    assert not Path("data/bootstrap-sessions/night/resets.jsonl").exists()
    assert len({entry["episode_id"] for entry in state["entries"]}) == 8


def test_renderer_failure_reloads_but_stops_repeated_broken_initialization(
    runner, monkeypatch
):
    args, _ = runner
    started = []

    class Process:
        def __init__(self, command, **kwargs):
            run_id = command[command.index("--run-id") + 1]
            started.append(run_id)
            path = Path("data/missions") / f"{run_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    dict(
                        status="failed",
                        retryable_scene_failure=True,
                        events=[
                            dict(
                                type="error",
                                reason="forest atlas camera returned black segmentation frames after retries",
                            )
                        ],
                    )
                )
            )

        def wait(self, **kwargs):
            return 1

    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", Process)
    exploration.run_exploration(args)
    state = json.loads(Path("data/bootstrap-sessions/night/session.json").read_text())
    assert len(started) == 3
    assert state["stop_reason"] == "unrecoverable_initialization_failure"
    assert all(e["scene_recovery_requested"] for e in state["entries"])
    assert all("black segmentation" in e["error"] for e in state["entries"])
    assert not any(
        g.get("steps")
        for g in json.loads(
            Path("data/bootstrap-sessions/night/working-memory.json").read_text()
        )["groups"].values()
    )


def test_model_reset_is_acknowledged_only_after_new_scene_ready(runner, monkeypatch):
    args, case = runner
    runs = []

    class Process:
        def __init__(self, command, **kwargs):
            run = command[command.index("--run-id") + 1]
            runs.append(run)
            report = Path("data/missions") / (run + ".json")
            report.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(
                status="reset_requested" if len(runs) == 1 else "completed",
                data_split="exploration",
                case_group=case.group_id,
                detector_version=case.compatibility["detector"],
                people_results=[],
                events=[{"type": "fleet_ready", "vehicles": {"Drone0": [0, 0, -10]}}],
            )
            if len(runs) == 1:
                payload["reset_request"] = {"command_id": "reset-from-agent"}
            report.write_text(json.dumps(payload))

        def wait(self, **kwargs):
            if len(runs) == 2:
                Path("data/bootstrap-sessions/night/STOP").touch()
            return 0

    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", Process)
    exploration.run_exploration(args)
    events = [
        json.loads(x)
        for x in Path("data/bootstrap-sessions/night/resets.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [e["status"] for e in events] == ["requested", "completed"]
    assert events[-1]["command_id"] == "reset-from-agent"
    assert events[-1]["initial_state"]["type"] == "fleet_ready"


def test_web_reset_retries_same_episode_before_rotating(runner, monkeypatch):
    args, case = runner
    args.round_robin = True
    second = case.model_copy(update={"group_id": "second", "task_id": 29})
    monkeypatch.setattr(exploration, "prepare_cases", lambda m: [case, second])
    Path("alarms.json").write_text('{"28":{},"29":{}}')
    chosen = []

    class Process:
        def __init__(self, command, **kwargs):
            task = int(command[command.index("--task-id") + 1])
            selected = case if task == case.task_id else second
            chosen.append(task)
            run_id = command[command.index("--run-id") + 1]
            report = Path("data/missions") / (run_id + ".json")
            report.parent.mkdir(exist_ok=True)
            report.write_text(
                json.dumps(
                    dict(
                        status="reset_requested"
                        if len(chosen) % 2
                        else "review_completed",
                        reset_request={"command_id": "reset"},
                        case_group=selected.group_id,
                        data_split="exploration",
                        detector_version=selected.compatibility["detector"],
                        events=[{"type": "fleet_ready"}],
                        people_results=[],
                    )
                )
            )

        def wait(self, **kwargs):
            if len(chosen) == 4:
                Path("data/bootstrap-sessions/night/STOP").touch()
            return 0

    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", Process)
    exploration.run_exploration(args)
    assert chosen == [28, 28, 29, 29]
    entries = json.loads(
        Path("data/bootstrap-sessions/night/session.json").read_text()
    )["entries"]
    assert entries[0]["episode_id"] == entries[1]["episode_id"]
    assert entries[2]["episode_id"] == entries[3]["episode_id"]
    assert entries[0]["episode_id"] != entries[2]["episode_id"]


def test_scene_reload_during_reset_keeps_the_same_episode_and_command(
    runner, monkeypatch
):
    args, case = runner
    runs = []

    class Process:
        def __init__(self, command, **kwargs):
            run_id = command[command.index("--run-id") + 1]
            runs.append(run_id)
            failure = len(runs) == 2
            payload = dict(
                status="reset_requested"
                if len(runs) == 1
                else "failed"
                if failure
                else "review_completed",
                reset_request={"command_id": "original-reset"},
                retryable_scene_failure=failure,
                events=[dict(type="error", reason="broken renderer")]
                if failure
                else [dict(type="fleet_ready")],
                case_group=case.group_id,
                data_split="exploration",
                people_results=[],
                detector_version=case.compatibility["detector"],
            )
            path = Path("data/missions") / f"{run_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload))

        def wait(self, **kwargs):
            if len(runs) == 3:
                Path("data/bootstrap-sessions/night/STOP").touch()
            return int(len(runs) == 2)

    monkeypatch.setattr(bootstrap_loop.subprocess, "Popen", Process)
    exploration.run_exploration(args)
    entries = json.loads(
        Path("data/bootstrap-sessions/night/session.json").read_text()
    )["entries"]
    assert len(entries) == 3 and len({e["episode_id"] for e in entries}) == 1
    assert all(
        e["reset_retry"] and e["reset_command_id"] == "original-reset"
        for e in entries[1:]
    )


def test_candidate_traces_are_split_and_drafts_are_repeatable(tmp_path):
    case = exploration.ExplorationCase(**case_row())
    root = tmp_path
    report = root / "missions/r.json"
    report.parent.mkdir()
    report.write_text(
        json.dumps(
            dict(
                status="completed",
                data_split="exploration",
                case_group=case.group_id,
                detector_version=case.compatibility["detector"],
            )
        )
    )
    trace = root / "primitive-runs/r/Drone0"
    trace.mkdir(parents=True)
    commands = [
        dict(
            command_id="a",
            candidate_id="first",
            action="MOVE_TO_VIEWPOINT",
            args={"ned_m": [113.25, 10, -20]},
        ),
        dict(
            command_id="b", candidate_id="second", action="OBSERVE", args={"count": 2}
        ),
    ]
    (trace / "commands.jsonl").write_text("\n".join(json.dumps(c) for c in commands))
    (trace / "results.jsonl").write_text(
        "\n".join(json.dumps(dict(command_id=i, status="success")) for i in ("a", "b"))
    )
    cards = exploration.draft_run(root, "r", case)
    again = exploration.draft_run(root, "r", case)
    assert len(cards) == 2
    assert [c.memory_id for c in cards] == [c.memory_id for c in again]
    assert all(len(c.procedure) == 1 and c.status == "draft" for c in cards)
    assert "113.25" not in "".join(c.model_dump_json() for c in cards)
    report.write_text(
        json.dumps(
            dict(
                status="completed",
                data_split="test",
                case_group=case.group_id,
                detector_version=case.compatibility["detector"],
            )
        )
    )
    with pytest.raises(ValueError, match="provenance"):
        exploration.draft_run(root, "r", case)
