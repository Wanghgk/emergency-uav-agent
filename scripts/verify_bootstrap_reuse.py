"""Local, API-free regression of consecutive full-map bootstrap initializations."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from uuid import uuid4

from backend.simulation.mission_manifest import write_manifest
from backend.simulation.reusable_scene import ReusableScene
from scripts.persistent_scene_worker import PersistentSceneWorker
from scripts.run_nearfield_bootstrap import argument_parser, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--task-id", type=int, default=28)
    parser.add_argument("--seed-checkpoint", type=Path)
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Use the web supervisor's persistent worker; output must be under data/bootstrap-sessions",
    )
    parser.add_argument(
        "--stratum", choices=["forest", "open", "rough"], default="forest"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    host = ReusableScene()
    worker = PersistentSceneWorker(args.output) if args.worker else None
    results = []
    previous = None
    try:
        # A new site in each episode, followed by RESET of the last good episode.
        for index in range(args.rounds + 1):
            reset = index == args.rounds
            if reset and previous is None:
                break
            checkpoint = previous if reset else args.output / f"episode-{index}.json"
            if index == 0 and args.seed_checkpoint:
                shutil.copyfile(args.seed_checkpoint, checkpoint)
            command = [
                "--task-id",
                str(args.task_id),
                "--run-id",
                uuid4().hex,
                "--case-group",
                "scene-reuse-acceptance",
                "--checkpoint",
                str(checkpoint),
                "--prepare-only",
                "--observer",
                "--sampling-stratum",
                args.stratum,
            ]
            if reset:
                command += ["--restore-checkpoint"]
            elif previous:
                command += ["--previous-checkpoint", str(previous)]
            options = argument_parser().parse_args(command)
            started = time.monotonic()
            row = dict(run_id=options.run_id, reset=reset, checkpoint=str(checkpoint))
            try:
                if worker:
                    attempt = worker.submit(
                        [
                            sys.executable,
                            "-m",
                            "scripts.run_nearfield_bootstrap",
                            *command,
                        ],
                        args.output / f"{options.run_id}.log",
                    )
                    code = attempt.wait(timeout=180)
                    report = json.loads(
                        (Path("data/missions") / f"{options.run_id}.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    if code:
                        if report.get("retryable_scene_failure"):
                            worker.close()
                        raise RuntimeError(
                            next(
                                e["reason"]
                                for e in reversed(report["events"])
                                if e["type"] == "error"
                            )
                        )
                else:
                    report = run(options, scene_host=host)
                row.update(status=report["status"], events=report["events"])
                row["atlas_reused"] = report.get("private_sampling", {}).get(
                    "atlas_reused"
                )
                row["instance_id"] = next(
                    e["instance_id"]
                    for e in report["events"]
                    if e["type"] == "scene_ready"
                )
                previous = checkpoint
            except Exception as exc:
                row.update(status="failed", error=str(exc))
            row.update(
                seconds=round(time.monotonic() - started, 2),
            )
            results.append(row)
            write_manifest(args.output / "acceptance.json", dict(results=results))
            print(
                "ACCEPTANCE "
                + json.dumps({k: v for k, v in row.items() if k != "events"}),
                flush=True,
            )
    finally:
        if worker:
            worker.close()
        host.close()
    if any(row["status"] != "prepared" for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
