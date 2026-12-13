import json
from pathlib import Path

from backend.simulation.mission_manifest import write_manifest


def test_manifest_retries_a_transient_permission_error(tmp_path, monkeypatch):
    destination = tmp_path / "mission.json"
    replace = Path.replace
    attempts = []

    def temporarily_locked(path, target):
        attempts.append(target)
        if len(attempts) == 1:
            raise PermissionError("temporarily locked")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", temporarily_locked)
    write_manifest(destination, {"status": "completed"})
    assert attempts == [destination, destination]
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "status": "completed"
    }


def test_exploration_missions_have_an_explicit_display_marker(tmp_path):
    for report in (
        {"profile": "nearfield-bootstrap"},
        {"profile": "fleet", "data_split": "exploration"},
    ):
        path = tmp_path / "mission.json"
        write_manifest(path, report)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["run_kind"] == "bootstrap"
        assert saved["display_prefix"] == "自举"
    write_manifest(path, {"profile": "fleet"})
    assert "run_kind" not in json.loads(path.read_text(encoding="utf-8"))
