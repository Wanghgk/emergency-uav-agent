"""Build drafts from exploration logs, validate releases, or roll back frozen memory."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from backend.brain.memory import MemoryStore, TaskCard, Verification, digest
from scripts.evaluate_primitive_review import evaluate


def rule_drafts(cards):
    """Repeated compositions are hypotheses, never automatic success rules."""
    support = defaultdict(list)
    for card in cards:
        for first, second in zip(card.procedure, card.procedure[1:]):
            if (
                first.action in {"RESUME_SEARCH", "UPDATE_CANDIDATE"}
                or second.action == "RESUME_SEARCH"
            ):
                continue
            support[(first.action, second.action)].append(card)
    return [
        dict(
            rule_id=f"after-{a}-{b}",
            status="draft",
            conditions=sorted({t for c in rows for t in c.tags}),
            advice=f"Consider {b} after {a}; rebind from live evidence and verify benefit.",
            support_cards=sorted({c.memory_id for c in rows}),
            verifications=[],
            counterexamples=[],
        )
        for (a, b), rows in support.items()
        if len({c.group_id for c in rows}) >= 2
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="operation", required=True)
    draft = sub.add_parser("draft")
    draft.add_argument(
        "manifest", type=Path, help="exploration/validation/test group manifest"
    )
    explore = sub.add_parser("explore")
    explore.add_argument(
        "manifest", type=Path, help="public task IDs, groups, tags and compatibility"
    )
    explore.add_argument(
        "--planner", choices=("fixed", "vlm", "deepseek", "openrouter"), default="fixed"
    )
    explore.add_argument("--session", default="primitive-nearfield-v1")
    explore.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all cases without starting a scene or calling API",
    )
    explore.add_argument(
        "--max-model-calls",
        type=int,
        default=240,
        help="Decision calls across all attempts; retries may add HTTP requests",
    )
    explore.add_argument("--task-timeout", type=int, default=3600)
    explore.add_argument("--session-seconds", type=int, default=21600)
    explore.add_argument(
        "--round-robin",
        action="store_true",
        help="Rotate new episodes; RESET always retries the current episode",
    )
    publish = sub.add_parser("publish")
    publish.add_argument(
        "package", type=Path, help="reviewed cards and independently verified rules"
    )
    publish.add_argument("--version", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("card", type=Path)
    validate.add_argument("report", type=Path)
    validate.add_argument("annotations", type=Path)
    validate.add_argument("--reviewer", required=True)
    rollback = sub.add_parser("select")
    rollback.add_argument("version")
    args = parser.parse_args()
    if args.operation == "explore":
        from scripts.primitive_exploration import run_exploration

        if (
            args.task_timeout < 30
            or args.session_seconds < 30
            or args.max_model_calls < 1
        ):
            parser.error(
                "timeouts must be at least 30 seconds; max-model-calls must be positive"
            )
        run_exploration(args)
        return
    store = MemoryStore(args.root)
    if args.operation == "select":
        store.select(args.version)
    elif args.operation == "publish":
        package = json.loads(args.package.read_text(encoding="utf-8"))
        store.publish(args.version, package["task_cards"], package["global_rules"])
    elif args.operation == "validate":
        card = TaskCard.model_validate_json(args.card.read_bytes())
        report = json.loads(args.report.read_text(encoding="utf-8"))
        labels = json.loads(args.annotations.read_text(encoding="utf-8"))
        if report.get("data_split") != "validation" or not report.get("case_group"):
            raise ValueError("replay report must have validation split and case group")
        if report.get("validation_card_id") != card.memory_id:
            raise ValueError("validation report did not replay this task card")
        if report["case_group"] == card.group_id or report["run_id"] == card.source_run:
            raise ValueError("replay group must differ from exploration")
        metrics = evaluate(report, labels)
        passed = metrics["confirmed_correct"] + metrics[
            "rejected_correct"
        ] > 0 and not any(
            metrics[k]
            for k in (
                "false_confirmation",
                "false_rejection",
                "unresolved",
                "unlabelled",
            )
        )
        audit = args.root / "evaluations" / f"{card.memory_id}-{report['run_id']}.json"
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_text(
            json.dumps(
                dict(
                    metrics=metrics,
                    reviewer=args.reviewer,
                    annotations_sha256=digest(args.annotations.read_bytes()),
                    report_sha256=digest(args.report.read_bytes()),
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        card.verifications.append(
            Verification(
                run_id=report["run_id"],
                group_id=report["case_group"],
                reviewer=args.reviewer,
                evidence_ref=str(audit),
                independent=True,
                passed=passed,
            )
        )
        card.status = "validating"
        if not passed:
            card.counterexamples.append(report["run_id"])
        args.card.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        print(audit)
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        splits = defaultdict(set)
        for row in manifest["runs"]:
            splits[row["group_id"]].add(row["split"])
        if any(len(values) != 1 for values in splits.values()):
            raise ValueError("group appears in multiple data splits")
        cards = []
        for row in manifest["runs"]:
            if row["split"] != "exploration":
                continue
            directory = Path(row["trace_directory"])
            candidate_ids = {
                json.loads(line)["candidate_id"]
                for line in (directory / "commands.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            }
            for cid in sorted(candidate_ids):
                card, path = store.draft(
                    directory,
                    source_run=row["run_id"],
                    group_id=row["group_id"],
                    tags=row["tags"],
                    compatibility=row["compatibility"],
                    candidate_id=cid,
                )
                cards.append(TaskCard.model_validate(card))
                print(path)
        destination = args.root / "memory-drafts/global-rules.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(rule_drafts(cards), indent=2), encoding="utf-8"
        )
        print(destination)


if __name__ == "__main__":
    main()
