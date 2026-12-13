import json
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.simulation import reusable_scene
from scripts.persistent_scene_worker import Attempt


def test_same_map_keeps_ue_but_resets_physics_and_removes_previous_person(
    tmp_path, monkeypatch
):
    starts, stops = [], []
    client = Mock()
    client.simListSceneObjects.return_value = ["PrimitiveBootstrapPerson0"]
    client.simDestroyObject.return_value = True

    @contextmanager
    def simulator(maps, settings, task):
        starts.append(task.map_name)
        try:
            yield client, Mock()
        finally:
            stops.append(task.map_name)

    monkeypatch.setattr(reusable_scene, "simulator", simulator)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    task = SimpleNamespace(
        map_name="aotai", snapshot_id=1, weather_id=0, time_of_day=1200
    )
    host = reusable_scene.ReusableScene()
    with host.acquire(tmp_path, settings, task):
        assert not host.reused
        host.sampling_atlas["atlas"] = {"pools": {}}
    assert not stops
    with host.acquire(tmp_path, settings, task):
        assert host.reused
        assert "atlas" in host.sampling_atlas
    assert starts == ["aotai"] and not stops
    with host.acquire(
        tmp_path, settings, SimpleNamespace(**{**vars(task), "map_name": "k2"})
    ):
        assert not host.reused
        assert not host.sampling_atlas
    host.close()
    assert starts == stops == ["aotai", "k2"]
    assert client.reset.call_count == 3
    assert client.cancelLastTask.call_count == 3
    assert client.simPause.call_count == 3
    assert client.simDestroyObject.call_count == 3


def test_attempt_result_does_not_require_worker_process_exit(tmp_path):
    process = Mock(pid=42)
    process.poll.return_value = None
    result = tmp_path / "result.json"
    attempt = Attempt(process, result)
    with pytest.raises(subprocess.TimeoutExpired):
        attempt.wait(timeout=0)
    result.write_text(json.dumps({"code": 0}))
    assert attempt.wait(timeout=0) == 0
    assert process.poll() is None
