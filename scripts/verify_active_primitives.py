"""Local v2 flight/camera acceptance with scripted decisions, without model API."""

import argparse
import json
import math
import shutil
from pathlib import Path
from uuid import uuid4

from backend.brain.bootstrap_memory import BootstrapMemory
from backend.simulation.primitive_runtime import ActiveCommand, Limits
from scripts import run_nearfield_bootstrap as runner


class LocalSequence:
    name = "local-v2-acceptance-no-api"

    def __init__(self):
        self.contexts = []

    def decide(self, context, images):
        self.contexts.append(
            dict(
                turn=context["turn"],
                history_steps=len(context["review_history"]),
                images=len(images),
                frame_ids=sorted({i["frame_id"] for i in images}),
            )
        )
        turn = context["turn"]
        position = context["platform"]["current_position_ned_m"]
        target = context["candidate"].get("ned_m")
        if target is None:
            raise ValueError("acceptance needs an actual localized first-hit estimate")
        delta = [a - b for a, b in zip(target, position)]
        yaw = math.degrees(math.atan2(delta[1], delta[0]))
        pitch = -math.degrees(math.atan2(delta[2], math.hypot(*delta[:2])))
        commands = [
            ("AIM_AND_CAPTURE", dict(yaw_deg=yaw, pitch_deg=pitch)),
            (
                "SCAN_LOCAL_REGION",
                dict(
                    yaw_offsets_deg=[-10, 0, 10],
                    pitch_deg=pitch,
                    stop_on_candidate_reacquired=False,
                ),
            ),
            ("SET_FOV_AND_CAPTURE", dict(fov_deg=60)),
            ("SET_FOV_AND_CAPTURE", dict(fov_deg=30)),
            ("CHANGE_ALTITUDE", dict(delta_up_m=3, purpose="diagnostic")),
            (
                "MOVE_TO_VIEWPOINT",
                dict(
                    ned_m=[position[0] + 3, position[1], position[2]],
                    purpose="diagnostic",
                ),
            ),
            ("ORBIT_TARGET", dict(orbit_delta_deg=60, purpose="diagnostic")),
            ("RESET", dict(reason="local v2 control/capture acceptance complete")),
        ]
        action, args = commands[turn]
        args.setdefault("reason", "API-free regression of shared explanation metadata")
        return ActiveCommand(
            schema_version=2,
            command_id=context["command_id"],
            vehicle_id=context["vehicle_id"],
            candidate_id=context["candidate"]["candidate_id"],
            based_on_observation=context["reference_frame"],
            action=action,
            args=args,
            limits=Limits(
                max_move_m=120 if action == "ORBIT_TARGET" else 15, timeout_s=60
            ),
            rationale="Local API-free execution regression; no identity claim",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "initial.json"
    shutil.copyfile(args.checkpoint, checkpoint)
    memory = args.output / "working-memory.json"
    BootstrapMemory(memory).initialize(max_model_calls=100)
    provider = LocalSequence()
    runner.primitive_provider = lambda _: provider
    options = runner.argument_parser().parse_args(
        [
            "--task-id",
            "28",
            "--case-group",
            "v2-control-acceptance",
            "--run-id",
            uuid4().hex,
            "--checkpoint",
            str(checkpoint),
            "--bootstrap-memory",
            str(memory),
            "--primitive-imaging",
            "--review-turns",
            "8",
            "--review-seconds",
            "300",
            "--primitive-version",
            "2",
        ]
    )
    report = runner.run(options)
    directory = Path("data/primitive-runs") / options.run_id / "Drone0"
    commands = [
        json.loads(line)
        for line in (directory / "commands.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    results = [
        json.loads(line)
        for line in (directory / "results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    passed = (
        report["status"] == "reset_requested"
        and len(results) == 8
        and all(r["status"] in {"success", "reset_requested"} for r in results)
    )
    audit = dict(
        passed=passed,
        run_id=options.run_id,
        api_calls=0,
        contexts=provider.contexts,
        commands=commands,
        results=results,
    )
    (args.output / "acceptance.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(
        "ACCEPTANCE",
        json.dumps(
            dict(
                passed=passed,
                run_id=options.run_id,
                statuses=[r["status"] for r in results],
                contexts=provider.contexts,
            )
        ),
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
