"""Offline audit. Official answers stay in evaluations, never planner memory."""

import argparse
import json
from collections import Counter
from pathlib import Path

from backend.brain.memory import digest
from backend.simulation.esar_adapter import load_task
from backend.simulation.primitive_protocol import OBSERVATION_ACTIONS
from backend.simulation.rescue_search import match_people


def curate(
    result,
    reviews,
    destination,
    *,
    root=Path("data"),
    review_ref="independent-image-review.json",
):
    labels = {r["candidate_id"]: r for r in reviews.get("candidates", [])}
    output = destination / "curated-task-cards"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in result["card_triage"]:
        item = dict(item)
        source = root / "memory-drafts" / (item["memory_id"] + ".json")
        card = json.loads(source.read_text(encoding="utf-8"))
        traces = root / "primitive-runs" / card["source_run"]
        item["trace_hash_verified"] = any(
            digest(
                (p / "commands.jsonl").read_bytes() + (p / "results.jsonl").read_bytes()
            )
            == card["source_trace_sha256"]
            for p in traces.iterdir()
            if (p / "commands.jsonl").is_file() and (p / "results.jsonl").is_file()
        )
        label = labels.get(card.get("source_candidate"))
        if not item["trace_hash_verified"]:
            item["disposition"] = "reject_corrupt_source"
        elif item["classification"] == "exclude_management_only":
            item["disposition"] = "diagnostic_archive_only"
        elif (
            label
            and label.get("is_person") is False
            and "UPDATE_CANDIDATE" in item["procedure"]
        ):
            card["status"] = "deprecated"
            card["counterexamples"] = list(
                set(card.get("counterexamples", []) + [review_ref])
            )
            item["disposition"] = "rejected_false_confirmation"
            (output / source.name).write_text(
                json.dumps(card, indent=2), encoding="utf-8"
            )
        else:
            item["disposition"] = "draft_requires_independent_validation"
            (output / source.name).write_text(
                json.dumps(card, indent=2), encoding="utf-8"
            )
        rows.append(item)
    (destination / "curation-index.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    gate = dict(
        status="blocked",
        reason="No task card has two independent successful replay groups; one false confirmation rejected.",
        dispositions=dict(Counter(r["disposition"] for r in rows)),
        formal_release_created=False,
    )
    (destination / "publication-gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    return gate


def evaluation_targets(report, official, task, origin):
    """Synthetic initialization truth is offline-only and never an official-task score."""
    if report.get("profile") == "nearfield-bootstrap":
        checkpoint = Path(report["private_checkpoint_ref"])
        if not checkpoint.exists():
            return [], [], "synthetic_single_person_uninitialized"
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        return (
            [{"target_id": "synthetic-person"}],
            [tuple(state["private_person"]["position_ned_m"][:2])],
            "synthetic_single_person",
        )
    truth = next(t["targets"] for t in official if t["task_id"] == task.task_id)
    positions = [
        ((t["location"]["x"] - origin[0]) / 100, (t["location"]["y"] - origin[1]) / 100)
        for t in truth
    ]
    return truth, positions, "official_task"


def audit(session, *, root=Path("data"), esar=Path(".external/ESAR-pinned")):
    directory = root / "bootstrap-sessions" / session
    state = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    working = json.loads(
        (directory / "working-memory.json").read_text(encoding="utf-8")
    )
    official = json.loads((esar / "data/task_data.json").read_text(encoding="utf-8"))
    rows = []
    actions, results, failures, signatures = Counter(), Counter(), Counter(), Counter()
    candidates = []
    reviewed = []
    planner_errors = Counter()
    for entry in state["entries"]:
        rid = entry["run_id"]
        path = root / "missions" / (rid + ".json")
        report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        task, _, origin = load_task(esar, "task_data.json", entry["task_id"])
        truth, positions, protocol = evaluation_targets(report, official, task, origin)
        people = report.get("people_results", [])
        planner_errors.update(
            e["reason"]
            for e in report.get("events", [])
            if e["type"] == "primitive_review_error"
        )
        confirmed = [p for p in people if p["status"] == "confirmed" and p.get("ned_m")]
        matches = match_people([p["ned_m"] for p in confirmed], positions)
        localized = [p for p in people if p.get("ned_m")]
        candidate_matches = match_people([p["ned_m"] for p in localized], positions)
        per_actions, per_results = Counter(), Counter()
        for vehicle in (root / "primitive-runs" / rid).glob("*"):
            cp, rp = vehicle / "commands.jsonl", vehicle / "results.jsonl"
            if not cp.is_file():
                continue
            commands = [
                json.loads(line) for line in cp.read_text(encoding="utf-8").splitlines()
            ]
            returns = (
                [
                    json.loads(line)
                    for line in rp.read_text(encoding="utf-8").splitlines()
                ]
                if rp.exists()
                else []
            )
            for c in commands:
                per_actions[c["action"]] += 1
            for r in returns:
                per_results[r["status"]] += 1
                if r["status"] != "success":
                    failures[r.get("reason", "")] += 1
        actions.update(per_actions)
        results.update(per_results)
        for cid in entry["cards"]:
            card = json.loads(
                (root / "memory-drafts" / (cid + ".json")).read_text(encoding="utf-8")
            )
            signature = tuple(p["action"] for p in card["procedure"])
            signatures[signature] += 1
            real_observation = any(a in OBSERVATION_ACTIONS for a in signature)
            decision_only = all(
                a in {"RESUME_SEARCH", "UPDATE_CANDIDATE", "REQUEST_EVIDENCE"}
                for a in signature
            )
            candidates.append(
                dict(
                    memory_id=cid,
                    source_run=rid,
                    source_candidate=card.get("source_candidate"),
                    classification="exclude_management_only"
                    if decision_only
                    else "prioritize_fresh_observation"
                    if real_observation
                    else "analysis_only",
                    independently_verified=False,
                    procedure=list(signature),
                )
            )
        for p in confirmed:
            reviewed.append(
                dict(
                    run_id=rid,
                    candidate_id=p["candidate_id"],
                    evidence=p["evidence"],
                    official_position_matched=bool(
                        match_people([p["ned_m"]], positions)
                    ),
                )
            )
        rows.append(
            dict(
                run_id=rid,
                task_id=entry["task_id"],
                attempt=entry["attempt"],
                session_status=entry["status"],
                mission_status=report.get("status"),
                frames=sum(
                    e["type"] == "observation" for e in report.get("events", [])
                ),
                candidates=len(people),
                confirmed=len(confirmed),
                official_targets=len(truth) if protocol == "official_task" else 0,
                synthetic_targets=len(truth)
                if protocol == "synthetic_single_person"
                else 0,
                evaluation_protocol=protocol,
                confirmed_position_matches=len(matches),
                candidate_position_matches=len(candidate_matches),
                actions=dict(per_actions),
                results=dict(per_results),
                aircraft_errors=report.get("aircraft_errors"),
            )
        )
    return dict(
        schema_version=1,
        session=session,
        stop_reason=state["stop_reason"],
        wall_s=state["spent_wall_s"],
        model_decisions=working["used_model_calls"],
        attempts=len(rows),
        completed=sum(r["session_status"] == "completed" for r in rows),
        reviews_completed=sum(r["session_status"] == "review_completed" for r in rows),
        reviews_incomplete=sum(
            r["session_status"] == "review_incomplete" for r in rows
        ),
        frames=sum(r["frames"] for r in rows),
        cards=len(candidates),
        actions=dict(actions),
        results=dict(results),
        failures=dict(failures),
        planner_errors=dict(planner_errors),
        signatures=[
            dict(actions=list(k), count=v) for k, v in signatures.most_common()
        ],
        card_triage=candidates,
        confirmed_audit_queue=reviewed,
        runs=rows,
        scope="Offline only. 4m spatial matching is not an image identity label or a whole-scene visibility/recall measurement.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    result = audit(args.session)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.reviews:
        reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
        print(
            json.dumps(
                curate(
                    result, reviews, args.output.parent, review_ref=str(args.reviews)
                )
            )
        )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "attempts",
                    "completed",
                    "frames",
                    "cards",
                    "model_decisions",
                    "actions",
                    "results",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
