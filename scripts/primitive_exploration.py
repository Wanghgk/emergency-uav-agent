"""Preflight and resumable sequential exploration. Importing never starts a scene."""

import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.brain.memory import MemoryStore
from backend.cerebellum.visdrone import VisDronePersonDetector
from backend.simulation.esar_adapter import launch_args, load_task
from backend.simulation.nearfield import load_scene


class ExplorationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: int
    group_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    split: Literal["exploration", "validation", "test"]
    tags: list[str]
    init_mode: Literal["nearfield", "coverage"] = "nearfield"
    scene_config: Path = Path("configs/primitive-nearfield-scenes.json")
    compatibility: dict[str, str]
    scouts: int = Field(default=2, ge=1, le=4)
    relays: int = Field(default=1, ge=0, le=2)
    rounds: int = Field(default=1, ge=1, le=3)
    spacing: float = Field(default=16, ge=8, le=30)
    points_per_scout: int | None = Field(default=None, ge=1, le=500)
    review_candidates: int = Field(default=4, ge=1, le=20)
    review_turns: int = Field(default=0, ge=0)
    review_seconds: int = Field(default=240, ge=10, le=300)
    min_viewpoint_distance_m: float = Field(
        default=10.0, ge=0.5, le=50, allow_inf_nan=False
    )
    min_view_angle_deg: float = Field(default=20.0, ge=0, le=90, allow_inf_nan=False)
    motion: bool = True
    imaging: bool = False
    observer: bool = False


def prepare_cases(
    manifest, *, esar=Path(".external/ESAR-pinned"), maps=Path(".external/ESARMaps_win")
):
    cases = [ExplorationCase.model_validate(r) for r in manifest["runs"]]
    groups, instances = {}, {}
    for case in cases:
        task, _, _ = load_task(esar, "task_data.json", case.task_id)
        instance = (task.map_name, task.snapshot_id)
        if case.group_id in groups and groups[case.group_id] != case.split:
            raise ValueError("group appears in multiple splits")
        if instance in instances and instances[instance] != (case.group_id, case.split):
            raise ValueError("same official scene instance cannot cross groups/splits")
        groups[case.group_id], instances[instance] = (
            case.split,
            (case.group_id, case.split),
        )
        launch_args(maps, esar / "settings/settings.json", task)
        if case.init_mode == "nearfield":
            if case.split != "exploration":
                raise ValueError("nearfield initialization is exploration-only")
            load_scene(case.scene_config, task.map_name)
        if case.compatibility.get("primitive") not in {
            "1",
            "2",
        } or case.compatibility != {
            "primitive": case.compatibility.get("primitive"),
            "detector": VisDronePersonDetector.model_version,
        }:
            raise ValueError("manifest detector/primitive version mismatch")
    if not any(c.split == "exploration" for c in cases):
        raise ValueError("manifest has no exploration cases")
    return cases


def mission_command(
    case,
    run_id,
    planner,
    alarms,
    *,
    bootstrap_memory=None,
    episode_id=None,
    previous_episode_id=None,
    restore_checkpoint=False,
    sampling_stratum=None,
):
    if case.init_mode == "nearfield":
        if bootstrap_memory is None:
            raise ValueError(
                "nearfield initialization requires exploration working memory"
            )
        checkpoint = (
            Path(bootstrap_memory).parent / "initial-states" / (case.group_id + ".json")
        )
        if episode_id:
            if not episode_id.isalnum():
                raise ValueError("invalid episode ID")
            checkpoint = checkpoint.parent / case.group_id / (episode_id + ".json")
        command = [
            sys.executable,
            "-m",
            "scripts.run_nearfield_bootstrap",
            "--task-id",
            str(case.task_id),
            "--run-id",
            run_id,
            "--case-group",
            case.group_id,
            "--scene-config",
            str(case.scene_config),
            "--checkpoint",
            str(checkpoint),
            "--bootstrap-memory",
            str(bootstrap_memory),
            "--primitive-review",
            planner,
            "--primitive-version",
            case.compatibility.get("primitive", "2"),
            "--review-turns",
            str(case.review_turns),
            "--review-seconds",
            str(case.review_seconds),
            "--bootstrap-viewpoint-distance",
            str(case.min_viewpoint_distance_m),
            "--bootstrap-view-angle",
            str(case.min_view_angle_deg),
        ]
        if case.imaging:
            command.append("--primitive-imaging")
        if case.observer:
            command.append("--observer")
        if restore_checkpoint:
            command.append("--restore-checkpoint")
        if sampling_stratum:
            command += ["--sampling-stratum", sampling_stratum]
        if previous_episode_id:
            if not previous_episode_id.isalnum():
                raise ValueError("invalid previous episode ID")
            command += [
                "--previous-checkpoint",
                str(checkpoint.parent / (previous_episode_id + ".json")),
            ]
        return command
    command = [
        sys.executable,
        "-m",
        "scripts.run_fleet",
        "--task-id",
        str(case.task_id),
        "--run-id",
        run_id,
        "--scouts",
        str(case.scouts),
        "--relays",
        str(case.relays),
        "--rounds",
        str(case.rounds),
        "--spacing",
        str(case.spacing),
        "--alarms",
        str(alarms),
        "--primitive-review",
        planner,
        "--primitive-version",
        case.compatibility.get("primitive", "2"),
        "--data-split",
        "exploration",
        "--case-group",
        case.group_id,
        "--review-candidates",
        str(case.review_candidates),
        "--review-turns",
        str(case.review_turns),
        "--review-seconds",
        str(case.review_seconds),
    ]
    if case.points_per_scout is not None:
        command += ["--points-per-scout", str(case.points_per_scout)]
    if case.motion:
        command += ["--primitive-motion"]
    if case.imaging:
        command += ["--primitive-imaging"]
    if bootstrap_memory is not None:
        command += [
            "--bootstrap-memory",
            str(bootstrap_memory),
            "--bootstrap-viewpoint-distance",
            str(case.min_viewpoint_distance_m),
            "--bootstrap-view-angle",
            str(case.min_view_angle_deg),
        ]
    return command


def draft_run(root, run_id, case):
    report = json.loads(
        (root / "missions" / f"{run_id}.json").read_text(encoding="utf-8")
    )
    if (
        report.get("data_split") != "exploration"
        or report.get("case_group") != case.group_id
    ):
        raise ValueError("trace provenance does not match exploration group")
    if report.get("detector_version") != case.compatibility["detector"]:
        raise ValueError("actual detector version differs from manifest")
    if report.get("status") not in {
        "completed",
        "partial",
        "reset_requested",
        "review_completed",
        "review_incomplete",
    }:
        raise ValueError("mission did not complete; retain failure logs")
    cards = []
    for directory in sorted((root / "primitive-runs" / run_id).glob("*")):
        path = directory / "commands.jsonl"
        if not path.is_file():
            continue
        ids = {
            json.loads(line)["candidate_id"]
            for line in path.read_text(encoding="utf-8").splitlines()
        }
        for cid in sorted(ids):
            try:
                card, _ = MemoryStore(root).draft(
                    directory,
                    source_run=run_id,
                    group_id=case.group_id,
                    tags=case.tags
                    + (
                        [f"environment:{report['sampling_stratum']}"]
                        if report.get("sampling_stratum")
                        else []
                    ),
                    compatibility=case.compatibility,
                    candidate_id=cid,
                )
            except ValueError:
                continue
            cards.append(card)
    return cards


def run_exploration(args):
    if args.dry_run:
        return _run_exploration(args)
    if (
        args.root != Path("data")
        or not args.session.replace("-", "").replace("_", "").isalnum()
    ):
        raise ValueError("invalid exploration root/session")
    directory = args.root / "bootstrap-sessions"
    directory.mkdir(parents=True, exist_ok=True)
    # OS releases the lock on crash; prevents two batch runners racing for AirSim.
    with (directory / "runner.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("another exploration runner is active") from None
        return _run_exploration(args)


def _run_exploration(args):
    from scripts.bootstrap_loop import run_adaptive

    return run_adaptive(args)
