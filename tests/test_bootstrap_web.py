import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.api import bootstrap, launch
from backend.api.main import app
from backend.simulation.bootstrap_observer import ObserverView, capture_observer


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("DeepseekApikey", "local-test-deepseek-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ESAR_OPENROUTER_MODEL", raising=False)
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(bootstrap, "SESSIONS", tmp_path / "data/bootstrap-sessions")
    monkeypatch.setattr(bootstrap, "active", None)
    monkeypatch.setattr(launch, "active_run", None)
    monkeypatch.setattr(bootstrap, "runner_busy", lambda: False)
    monkeypatch.setattr(bootstrap, "Thread", Mock())
    monkeypatch.setattr(
        bootstrap,
        "options",
        lambda: dict(
            scenes=[dict(id=n, available=True) for n in ("lopnur", "k2")],
            deepseek_available=True,
            weights_ready=True,
        ),
    )
    monkeypatch.setattr(
        bootstrap,
        "scene_cases",
        lambda: (
            dict(schema_version=1, alarms="configs/primitive-bootstrap-alarms.json"),
            {
                n: dict(
                    task_id=i,
                    group_id=f"nearfield-{n}",
                    init_mode="nearfield",
                    split="exploration",
                )
                for n, i in (("lopnur", 280), ("k2", 370))
            },
        ),
    )
    probe = Mock()
    probe.__enter__ = Mock(return_value=probe)
    probe.__exit__ = Mock(return_value=None)
    probe.connect_ex.return_value = 1
    monkeypatch.setattr(bootstrap, "socket", SimpleNamespace(socket=lambda: probe))
    process = Mock(pid=4321)
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    monkeypatch.setattr(bootstrap.subprocess, "Popen", spawn)
    return tmp_path, spawn, process


def request():
    return Request({"type": "http", "headers": []})


@pytest.mark.parametrize(
    "payload",
    [
        {"scenes": []},
        {"scenes": ["lopnur"], "duration_minutes": 0},
        {"scenes": ["lopnur"], "duration_minutes": "60"},
        {"scenes": ["lopnur"], "max_model_calls": 0},
        {"scenes": ["lopnur"], "command": "anything"},
        {"scenes": ["lopnur"], "api_service": "unknown"},
        {"scenes": ["lopnur"], "model": "   "},
        {"scenes": ["lopnur"], "model": "model\nwith control characters"},
    ],
)
def test_bootstrap_options_reject_unsafe_or_invalid_requests(payload):
    with pytest.raises(ValidationError):
        bootstrap.BootstrapRequest(**payload)


def test_launch_is_ordered_owned_and_stops_without_killing_attempt(web):
    _, spawn, process = web
    job = bootstrap.start(
        bootstrap.BootstrapRequest(scenes=["k2", "lopnur"], duration_minutes=120),
        request(),
    )
    command = spawn.call_args.args[0]
    assert "--round-robin" in command
    assert command[command.index("--session-seconds") + 1] == "7200"
    manifest = json.loads(Path(command[command.index("explore") + 1]).read_text())
    assert [c["task_id"] for c in manifest["runs"]] == [370, 280]
    assert all(c["observer"] for c in manifest["runs"])
    assert job["owned"] and job["can_stop"]
    with pytest.raises(HTTPException) as conflict:
        bootstrap.start(bootstrap.BootstrapRequest(scenes=["lopnur"]), request())
    assert conflict.value.status_code == 409
    result = bootstrap.stop(job["session"], request())
    assert result["status"] == "stopping" and not result["can_stop"]
    process.kill.assert_not_called()
    assert (bootstrap.SESSIONS / job["session"] / "STOP").exists()
    process.wait.return_value = 0
    bootstrap.monitor(job["session"], process)
    assert bootstrap.session_status(job["session"])["status"] == "finished"
    assert bootstrap.active is None


def test_openrouter_launch_uses_selected_model_and_only_child_environment(
    web, monkeypatch
):
    monkeypatch.delenv("DeepseekApikey")
    monkeypatch.setenv("OPENROUTER_API_KEY", "local-test-router-key")
    monkeypatch.setenv("ESAR_OPENROUTER_MODEL", "vendor/original-model")
    job = bootstrap.start(
        bootstrap.BootstrapRequest(
            scenes=["lopnur"], api_service="openrouter", model=" vendor/chosen-vision "
        ),
        request(),
    )
    spawn = web[1]
    command = spawn.call_args.args[0]
    assert command[command.index("--planner") + 1] == "openrouter"
    child = spawn.call_args.kwargs["env"]
    assert child["OPENROUTER_API_KEY"] == "local-test-router-key"
    assert child["ESAR_OPENROUTER_MODEL"] == "vendor/chosen-vision"
    assert os.environ["ESAR_OPENROUTER_MODEL"] == "vendor/original-model"
    assert job["api_service"] == "openrouter" and job["model"] == "vendor/chosen-vision"
    assert "local-test-router-key" not in json.dumps(job)
    assert (
        "local-test-router-key"
        not in (bootstrap.SESSIONS / job["session"] / "web.json").read_text()
    )
    assert "local-test-router-key" not in " ".join(command)


def test_openrouter_missing_key_or_model_does_not_start_scene(web, monkeypatch):
    with pytest.raises(HTTPException, match="OPENROUTER_API_KEY"):
        bootstrap.start(
            bootstrap.BootstrapRequest(
                scenes=["lopnur"], api_service="openrouter", model="vendor/vision"
            ),
            request(),
        )
    monkeypatch.setenv("OPENROUTER_API_KEY", "local-test-router-key")
    with pytest.raises(HTTPException, match="模型 ID"):
        bootstrap.start(
            bootstrap.BootstrapRequest(scenes=["lopnur"], api_service="openrouter"),
            request(),
        )
    web[1].assert_not_called()
    assert not bootstrap.SESSIONS.exists()


def test_openrouter_default_model_can_come_from_environment(web, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "local-test-router-key")
    monkeypatch.setenv("ESAR_OPENROUTER_MODEL", "vendor/default-vision")
    job = bootstrap.start(
        bootstrap.BootstrapRequest(scenes=["lopnur"], api_service="openrouter"),
        request(),
    )
    assert job["model"] == "vendor/default-vision"


@pytest.mark.parametrize("names", [["lopnur", "lopnur"], ["unknown"]])
def test_selected_scenes_are_whitelisted_before_spawn(web, names):
    with pytest.raises(HTTPException) as failure:
        bootstrap.start(bootstrap.BootstrapRequest(scenes=names), request())
    assert failure.value.status_code == 422
    web[1].assert_not_called()


def test_cross_site_cannot_launch_and_orphan_is_never_owned(web):
    bad = Request({"type": "http", "headers": [(b"sec-fetch-site", b"cross-site")]})
    with pytest.raises(HTTPException) as denied:
        bootstrap.start(bootstrap.BootstrapRequest(scenes=["lopnur"]), bad)
    assert denied.value.status_code == 403
    job = bootstrap.start(bootstrap.BootstrapRequest(scenes=["lopnur"]), request())
    bootstrap.active = None
    result = bootstrap.session_status(job["session"])
    assert result["status"] == "detached" and not result["can_stop"]
    with pytest.raises(HTTPException):
        bootstrap.stop(job["session"], request())


@pytest.mark.parametrize("run_status", ["starting", "running"])
def test_status_reads_current_trace_without_target_truth(web, run_status):
    root, _, _ = web
    job = bootstrap.start(bootstrap.BootstrapRequest(scenes=["lopnur"]), request())
    session = bootstrap.SESSIONS / job["session"]
    run_id = "a" * 32
    (session / "session.json").write_text(
        json.dumps(
            dict(
                entries=[
                    dict(
                        run_id=run_id,
                        status="running",
                        cards=[],
                        group_id="nearfield-lopnur",
                        attempt=1,
                        task_id=280,
                    )
                ]
            )
        )
    )
    missions = root / "data/missions"
    missions.mkdir()
    (missions / f"{run_id}.json").write_text(
        json.dumps(
            dict(
                status=run_status,
                private_checkpoint_ref="SECRET",
                initialization=dict(private_person=[1, 2, 3]),
                events=[
                    dict(type="observer_ready", offset_ned_m=[10, 20, 30]),
                    dict(type="observation", frame_id="b" * 32),
                ],
            )
        )
    )
    trace = root / "data/primitive-runs" / run_id / "Drone0"
    trace.mkdir(parents=True)
    (trace / "commands.jsonl").write_text('{"command_id":"c", "action":"OBSERVE"}\n')
    (trace / "results.jsonl").write_text('{"command_id":"c", "status":"success"}\n')
    result = bootstrap.session_status(job["session"])
    assert result["observer_ready"] and result["commands"][0]["action"] == "OBSERVE"
    assert result["frame_id"] == "b" * 32
    assert "SECRET" not in json.dumps(result) and "private_person" not in result


def test_mission_start_and_bootstrap_share_exclusive_use(web, monkeypatch):
    monkeypatch.setattr(bootstrap, "runner_busy", lambda: True)
    with pytest.raises(HTTPException) as blocked:
        launch.launch_mission(launch.LaunchRequest(task_id=290), request())
    assert blocked.value.status_code == 409
    with pytest.raises(HTTPException):
        bootstrap.start(bootstrap.BootstrapRequest(scenes=["lopnur"]), request())
    web[1].assert_not_called()


def test_observer_world_ned_and_camera_only():
    client = Mock()
    client.simGetVehiclePose.return_value = SimpleNamespace(
        position=SimpleNamespace(x_val=1, y_val=2, z_val=3)
    )
    client.simGetImages.return_value = [
        SimpleNamespace(width=960, image_data_uint8=b"png")
    ]
    api = SimpleNamespace(
        Pose=lambda p, q: (p, q),
        Vector3r=lambda *p: p,
        to_quaternion=lambda *p: p,
        ImageRequest=Mock(),
        ImageType=SimpleNamespace(Scene=0),
    )
    view = ObserverView(azimuth=0, elevation=30, distance=10)
    assert capture_observer(client, api, (100, 200, 300), view) == b"png"
    args = client.simSetCameraPose.call_args
    assert args.args[0] == "bootstrap_observer" and args.kwargs == {"external": True}
    assert args.args[1][0] == pytest.approx((101 - 10 * 3**0.5 / 2, 202, 298))
    assert set(client.method_calls[i][0] for i in range(len(client.method_calls))) == {
        "simGetVehiclePose",
        "simSetCameraPose",
        "simGetImages",
    }
    with pytest.raises(ValidationError):
        ObserverView(distance=float("nan"))


def test_browser_refresh_and_bad_observer_query(web):
    client = TestClient(app)
    if (launch.ROOT / "frontend/dist/index.html").is_file():
        assert client.get("/bootstrap").status_code == 200
    assert client.get("/api/bootstrap/sessions/../../private").status_code == 404
    result = client.get(
        "/api/bootstrap/sessions/web-" + "a" * 32 + "/observer?distance=nan"
    )
    assert result.status_code == 422
