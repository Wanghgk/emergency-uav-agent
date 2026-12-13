"""Offline independent identity/position evaluation; never imported by planners."""

import argparse
import json
import math
from pathlib import Path


def evaluate(report, annotations):
    labels = {r["candidate_id"]: r for r in annotations["candidates"]}
    counts = dict(
        confirmed_correct=0,
        rejected_correct=0,
        false_confirmation=0,
        false_rejection=0,
        unresolved=0,
        unlabelled=0,
        valid_locations=0,
    )
    errors = []
    for person in report["people_results"]:
        cid = person.get("candidate_id", str(person["id"]))
        label = labels.get(cid)
        if label is None:
            counts["unlabelled"] += 1
            continue
        identity = person.get(
            "identity",
            "confirmed_person" if person["status"] == "confirmed" else "unresolved",
        )
        if identity == "confirmed_person":
            counts[
                "confirmed_correct" if label["is_person"] else "false_confirmation"
            ] += 1
        elif identity == "rejected_nonperson" and label["is_person"]:
            counts["false_rejection"] += 1
        elif identity == "rejected_nonperson":
            counts["rejected_correct"] += 1
        else:
            counts["unresolved"] += 1
        if (
            label.get("ned_m")
            and person.get("ned_m")
            and person.get("localization", "valid") == "valid"
        ):
            counts["valid_locations"] += 1
            errors.append(math.dist(person["ned_m"], label["ned_m"]))
    return dict(
        schema_version=1,
        run_id=report["run_id"],
        **counts,
        position_errors_m=errors,
        mean_position_error_m=sum(errors) / len(errors) if errors else None,
        labelled_candidates=len(labels),
        scope="candidate-level independent audit; not whole-scene recall",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        json.loads(args.report.read_text(encoding="utf-8")),
        json.loads(args.annotations.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
