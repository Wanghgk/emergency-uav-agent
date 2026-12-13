"""Budget-driven attempts with supervised whole-scene RESET and live draft memory."""

import json
import socket
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from backend.brain.bootstrap_memory import BootstrapMemory
from backend.brain.memory import TaskCard, digest
from backend.brain.primitive_planning import primitive_provider
from backend.simulation.esar_adapter import load_task
from backend.simulation.map_sampling import next_stratum
from backend.simulation.nearfield import load_scene


def run_adaptive(args):
    from scripts import primitive_exploration as runner
    from scripts.bootstrap_primitive_memory import rule_drafts
    from scripts.persistent_scene_worker import PersistentSceneWorker

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = runner.prepare_cases(manifest)
    exploration = [c for c in cases if c.split == "exploration"]
    alarms_path = Path(manifest.get("alarms", "configs/fleet_alarms.json"))
    alarms = json.loads(alarms_path.read_text(encoding="utf-8"))
    for case in exploration:
        if case.init_mode == "coverage" and str(case.task_id) not in alarms:
            raise ValueError(f"missing public simulated alarm for task {case.task_id}")
    weights = [Path(".external/models") / n for n in ("yolo11s-visdrone-person.onnx",)]
    for p in weights:
        if not p.is_file():
            raise FileNotFoundError(p)
    planner = primitive_provider(args.planner)
    settings = {
        k: getattr(planner, k, None)
        for k in ("name", "max_tokens", "timeout", "retries", "temperature")
    }
    settings.update(
        api_service=args.planner, base_url=getattr(planner, "base_url", None)
    )
    directory = args.root / "bootstrap-sessions" / args.session
    memory = BootstrapMemory(directory / "working-memory.json")
    if args.dry_run:
        for case in exploration:
            print(
                subprocess.list2cmdline(
                    runner.mission_command(
                        case,
                        "RUN_ID",
                        args.planner,
                        alarms_path,
                        bootstrap_memory=memory.path,
                    )
                )
            )
        print(
            json.dumps(
                dict(
                    preflight="passed",
                    attempt_limit=None,
                    session_seconds=args.session_seconds,
                    max_model_calls=args.max_model_calls,
                    reset_scope="first actual detection checkpoint for nearfield cases; exploration only",
                    live_memory=True,
                    api_calls_made=0,
                    scenes_started=0,
                )
            )
        )
        return
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(
        args.manifest.read_bytes()
        + alarms_path.read_bytes()
        + b"".join(
            p.read_bytes()
            for p in sorted(
                {c.scene_config for c in exploration if c.init_mode == "nearfield"}
            )
        )
        + b"".join(p.read_bytes() for p in sorted(Path("backend").rglob("*.py")))
        + b"".join(
            p.read_bytes()
            for p in (
                Path("scripts/run_fleet.py"),
                Path(__file__),
                Path("scripts/primitive_exploration.py"),
                Path("scripts/run_nearfield_bootstrap.py"),
                Path("scripts/scene_worker.py"),
                Path("scripts/persistent_scene_worker.py"),
            )
            if p.is_file()
        )
        + b"".join(digest(p.read_bytes()).encode() for p in weights)
        + json.dumps(
            dict(
                planner=args.planner,
                settings=settings,
                timeout=args.task_timeout,
                max_model_calls=args.max_model_calls,
                round_robin=getattr(args, "round_robin", False),
            )
        ).encode()
    )
    path = directory / "session.json"
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("schema_version") != 2 or state["fingerprint"] != fingerprint:
            raise ValueError("session configuration changed; use a new session name")
    else:
        state = dict(
            schema_version=2,
            fingerprint=fingerprint,
            planner_settings=settings,
            entries=[],
            next_case=0,
            spent_wall_s=0,
            stop_reason=None,
        )
    memory.initialize(max_model_calls=args.max_model_calls)

    def save():
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temp.replace(path)

    def reset_event(row):
        with (directory / "resets.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(timestamp=time.time(), **row)) + "\n")

    def reviewed_groups():
        approval = directory / "verified-completions.json"
        if not approval.exists():
            return set()
        rows = json.loads(approval.read_text(encoding="utf-8"))["groups"]
        return {
            r["group_id"]
            for r in rows
            if r.get("independent") is True
            and r.get("passed") is True
            and r.get("reviewer")
            and r.get("evidence_ref")
            and Path(r["evidence_ref"]).is_file()
        }

    save()
    started = time.monotonic()
    initial_spent = state["spent_wall_s"]
    scene_worker = PersistentSceneWorker(directory)
    # Reconcile a completed child after parent interruption; never rerun uncertain old motion commands.
    for entry in state["entries"]:
        if entry["status"] == "running":
            report_path = args.root / "missions" / (entry["run_id"] + ".json")
            report = (
                json.loads(report_path.read_text(encoding="utf-8"))
                if report_path.exists()
                else {}
            )
            entry["status"] = (
                "recovered"
                if report.get("status")
                in {
                    "completed",
                    "partial",
                    "reset_requested",
                    "review_completed",
                    "review_incomplete",
                }
                else "interrupted"
            )
            case = next(
                c
                for c in exploration
                if c.group_id == entry["group_id"] and c.task_id == entry["task_id"]
            )
            cards = (
                runner.draft_run(args.root, entry["run_id"], case)
                if entry["status"] == "recovered"
                else []
            )
            entry["cards"] = [c.memory_id for c in cards]
            elapsed = max(0, time.time() - entry.get("started_at", time.time()))
            if report.get("events"):
                from datetime import datetime

                finished = datetime.fromisoformat(
                    report["events"][-1]["timestamp"]
                ).timestamp()
                elapsed = max(0, finished - entry.get("started_at", finished))
            state["spent_wall_s"] += min(args.task_timeout, elapsed)
            if report.get("status") == "reset_requested":
                entry.update(
                    status="reset_requested",
                    reset_command_id=report["reset_request"]["command_id"],
                )
                state["pending_reset_group"] = case.group_id
            elif report.get("status") in {"review_completed", "review_incomplete"}:
                entry.update(
                    status=report["status"],
                    review_outcome=report.get("bootstrap_outcome"),
                )
            memory.finish_attempt(
                case.group_id, entry["run_id"], entry["status"], cards
            )
    initial_spent = state["spent_wall_s"]
    try:
        while True:
            state["spent_wall_s"] = initial_spent + time.monotonic() - started
            if state["spent_wall_s"] >= args.session_seconds:
                state["stop_reason"] = "wall_clock_budget"
                break
            if memory.read()["used_model_calls"] >= args.max_model_calls:
                state["stop_reason"] = "model_call_budget"
                break
            if (directory / "STOP").exists():
                state["stop_reason"] = "user_stop_file"
                break
            solved = reviewed_groups()
            if all(c.group_id in solved for c in exploration):
                state["stop_reason"] = "all_cases_independently_verified"
                break
            candidates = [
                (i, c)
                for i, c in enumerate(exploration)
                if c.group_id not in solved
                and c.group_id not in state.get("blocked_groups", {})
            ]
            if not candidates:
                state["stop_reason"] = "unrecoverable_initialization_failure"
                break
            pending = state.get("pending_reset_group")
            picked = next(
                ((i, c) for i, c in candidates if c.group_id == pending), None
            )
            if picked is None:
                picked = next(
                    ((i, c) for i, c in candidates if i >= state["next_case"]),
                    candidates[0],
                )
            index, case = picked
            state["next_case"] = (index + 1) % len(exploration)
            with socket.socket() as probe:
                probe.settimeout(0.3)
                if (
                    scene_worker.process is None
                    and probe.connect_ex(("127.0.0.1", 41451)) == 0
                ):
                    raise RuntimeError(
                        "AirSim port occupied; stop the previous simulator before resuming"
                    )
            previous = next(
                (
                    e
                    for e in reversed(state["entries"])
                    if e["group_id"] == case.group_id
                ),
                None,
            )
            run_id = uuid4().hex
            retry_reset = previous is not None and (
                previous["status"] == "reset_requested"
                or (
                    previous.get("reset_retry")
                    and previous.get("scene_recovery_requested")
                )
            )
            episode_id = (
                previous.get("episode_id", previous["run_id"])
                if retry_reset
                else run_id
            )
            episode = (
                previous["episode"]
                if retry_reset and "episode" in previous
                else 1
                + max(
                    (
                        e.get("episode", 0)
                        for e in state["entries"]
                        if e["group_id"] == case.group_id
                    ),
                    default=0,
                )
            )
            entry = dict(
                task_id=case.task_id,
                group_id=case.group_id,
                attempt=1
                + sum(e["group_id"] == case.group_id for e in state["entries"]),
                run_id=run_id,
                episode_id=episode_id,
                episode=episode,
                reset_retry=retry_reset,
                status="running",
                cards=[],
                log=str(directory / (run_id + ".log")),
                started_at=time.time(),
            )
            if case.init_mode == "nearfield":
                map_task, _, _ = load_task(
                    Path(".external/ESAR-pinned"), "task_data.json", case.task_id
                )
                sampling_scene = load_scene(case.scene_config, map_task.map_name)
                if sampling_scene.full_map:
                    entry["sampling_stratum"] = (
                        previous.get("sampling_stratum")
                        if retry_reset
                        else next_stratum(
                            sampling_scene.strata, state["entries"], case.group_id
                        )
                    )
            reset_id = None
            if retry_reset:
                reset_id = previous.get("reset_command_id") or uuid4().hex
                entry["reset_command_id"] = reset_id
                reset_event(
                    dict(
                        action="RESET",
                        command_id=reset_id,
                        status="requested",
                        source_run=previous["run_id"],
                        next_run=run_id,
                        group_id=case.group_id,
                        reason="retry current episode from its first-detection checkpoint",
                        initialization=case.init_mode,
                    )
                )
            state["entries"].append(entry)
            save()
            print(
                f"Start task {case.task_id}, attempt {entry['attempt']}, run {run_id}",
                flush=True,
            )
            process = None
            cards = []
            report = {}
            try:
                with Path(entry["log"]).open("w", encoding="utf-8") as log:
                    command = runner.mission_command(
                        case,
                        run_id,
                        args.planner,
                        alarms_path,
                        bootstrap_memory=memory.path,
                        episode_id=episode_id,
                        previous_episode_id=previous.get("episode_id")
                        if previous and not retry_reset
                        else None,
                        restore_checkpoint=retry_reset,
                        sampling_stratum=entry.get("sampling_stratum"),
                    )
                    if case.init_mode == "nearfield":
                        process = scene_worker.submit(command, Path(entry["log"]))
                    else:
                        scene_worker.close()
                        process = subprocess.Popen(
                            command, stdout=log, stderr=subprocess.STDOUT
                        )
                    code = process.wait(
                        timeout=min(
                            args.task_timeout,
                            max(1, args.session_seconds - state["spent_wall_s"]),
                        )
                    )
                report_path = args.root / "missions" / (run_id + ".json")
                report = (
                    json.loads(report_path.read_text(encoding="utf-8"))
                    if report_path.exists()
                    else {}
                )
                ready = next(
                    (e for e in report.get("events", []) if e["type"] == "fleet_ready"),
                    None,
                )
                if reset_id:
                    reset_event(
                        dict(
                            action="RESET",
                            command_id=reset_id,
                            status="completed" if ready else "failed",
                            next_run=run_id,
                            group_id=case.group_id,
                            initial_state=ready,
                            checkpoint_restored=ready.get("checkpoint_restored")
                            if ready
                            else None,
                        )
                    )
                if code:
                    reason = next(
                        (
                            e.get("reason")
                            for e in reversed(report.get("events", []))
                            if e["type"] == "error"
                        ),
                        None,
                    )
                    raise RuntimeError(reason or f"mission exit code {code}; see log")
                state.setdefault("scene_recovery_failures", {}).pop(case.group_id, None)
                cards = runner.draft_run(args.root, run_id, case)
                if report.get("status") == "reset_requested":
                    entry.update(
                        status="reset_requested",
                        reset_command_id=report["reset_request"]["command_id"],
                    )
                    state["pending_reset_group"] = case.group_id
                elif report.get("status") in {"review_completed", "review_incomplete"}:
                    entry.update(
                        status=report["status"],
                        review_outcome=report.get("bootstrap_outcome"),
                    )
                    state["pending_reset_group"] = None
                else:
                    entry["status"] = (
                        "completed"
                        if cards
                        else "no_usable_traces"
                        if report.get("people_results")
                        else "no_candidates"
                    )
                    state["pending_reset_group"] = None
                entry["cards"] = [c.memory_id for c in cards]
            except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
                if process and process.poll() is None:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                        capture_output=True,
                        check=False,
                    )
                    process.wait(timeout=15)
                entry.update(status="interrupted", error=type(exc).__name__)
                if reset_id:
                    reset_event(
                        dict(
                            action="RESET",
                            command_id=reset_id,
                            status="failed",
                            reason=type(exc).__name__,
                        )
                    )
                if isinstance(exc, KeyboardInterrupt):
                    raise
            except (OSError, ValueError, RuntimeError) as exc:
                entry.update(status="failed", error=str(exc))
                scene_failure = report.get("retryable_scene_failure", False)
                if scene_failure:
                    # A broken renderer cannot be fixed by sampling another point
                    # in the same instance. Reload our worker/UE, with a circuit
                    # breaker for persistent setup errors (not an episode limit).
                    scene_worker.close()
                    failures = state.setdefault("scene_recovery_failures", {})
                    failures[case.group_id] = failures.get(case.group_id, 0) + 1
                    entry["scene_recovery_requested"] = True
                    if failures[case.group_id] >= 3:
                        state.setdefault("blocked_groups", {})[case.group_id] = dict(
                            reason="scene_recovery_exhausted",
                            run_id=run_id,
                        )
                else:
                    state.setdefault("scene_recovery_failures", {}).pop(
                        case.group_id, None
                    )
                if report.get("retryable_sampling_failure"):
                    memory.sampling_failure(
                        case.group_id,
                        run_id,
                        entry.get("sampling_stratum"),
                        "no_valid_first_detection"
                        if any(
                            text in report.get("sampling_failure_reason", "")
                            for text in (
                                "no valid first person detection",
                                "no actual pose-supported",
                            )
                        )
                        else "requested_scene_initialization_failed",
                    )
                if (
                    not any(
                        e["type"] == "fleet_ready" for e in report.get("events", [])
                    )
                    and not report.get("retryable_sampling_failure")
                    and not scene_failure
                ):
                    state.setdefault("blocked_groups", {})[case.group_id] = dict(
                        reason="initialization_failed", run_id=run_id
                    )
            finally:
                memory.finish_attempt(case.group_id, run_id, entry["status"], cards)
                state["spent_wall_s"] = initial_spent + time.monotonic() - started
                save()
            print(
                f"Task {case.task_id}: {entry['status']}; draft cards {len(entry['cards'])}",
                flush=True,
            )
    except KeyboardInterrupt:
        state["stop_reason"] = "user_interrupt"
        raise
    finally:
        scene_worker.close()
        state["spent_wall_s"] = initial_spent + time.monotonic() - started
        save()
        ids = {i for e in state["entries"] for i in e["cards"]}
        cards = [
            TaskCard.model_validate_json(
                (args.root / "memory-drafts" / (i + ".json")).read_bytes()
            )
            for i in sorted(ids)
        ]
        (directory / "global-rule-drafts.json").write_text(
            json.dumps(rule_drafts(cards), indent=2), encoding="utf-8"
        )
        print(
            f"Session saved: {path}; stop reason {state['stop_reason']}. No formal memory release published.",
            flush=True,
        )
