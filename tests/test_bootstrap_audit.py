import json

from backend.brain.memory import digest
from scripts.audit_primitive_bootstrap import curate


def test_curation_preserves_source_and_rejects_false_confirmation(tmp_path):
    root = tmp_path / "data"
    drafts = root / "memory-drafts"
    drafts.mkdir(parents=True)
    trace = root / "primitive-runs/r/Drone0"
    trace.mkdir(parents=True)
    (trace / "commands.jsonl").write_bytes(b"commands")
    (trace / "results.jsonl").write_bytes(b"results")
    rows = []
    originals = {}
    for mid, actions, kind in (
        ("stop", ["RESUME_SEARCH"], "exclude_management_only"),
        ("unknown", ["OBSERVE"], "prioritize_fresh_observation"),
        ("false", ["OBSERVE", "UPDATE_CANDIDATE"], "prioritize_fresh_observation"),
    ):
        card = dict(
            memory_id=mid,
            status="draft",
            source_run="r",
            source_candidate=mid,
            source_trace_sha256=digest(b"commandsresults"),
            counterexamples=[],
        )
        p = drafts / (mid + ".json")
        p.write_text(json.dumps(card))
        originals[mid] = p.read_bytes()
        rows.append(dict(memory_id=mid, classification=kind, procedure=actions))
    output = root / "evaluations/audit"
    gate = curate(
        {"card_triage": rows},
        {"candidates": [{"candidate_id": "false", "is_person": False}]},
        output,
        root=root,
    )
    assert gate["dispositions"] == dict(
        diagnostic_archive_only=1,
        draft_requires_independent_validation=1,
        rejected_false_confirmation=1,
    )
    assert not (output / "curated-task-cards/stop.json").exists()
    assert (
        json.loads((output / "curated-task-cards/false.json").read_text())["status"]
        == "deprecated"
    )
    assert all(
        (drafts / (mid + ".json")).read_bytes() == contents
        for mid, contents in originals.items()
    )
    assert not (root / "memory-releases").exists()
