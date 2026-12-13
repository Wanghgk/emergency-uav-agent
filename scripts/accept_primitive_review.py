"""Live acceptance from an archived observed pose, never hidden target coordinates."""

import argparse
import json
import math
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from backend.brain.primitive_planning import primitive_provider, review_loop
from backend.cerebellum.primitives import ReviewAdapter
from backend.cerebellum.visdrone import VisDronePersonDetector
from backend.simulation.basemap import capture_basemap
from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints
from backend.simulation.candidates import CandidateStore
from backend.simulation.esar_adapter import load_task
from backend.simulation.observation_collector import (
    compare_static_depth,
    load_observation,
)
from backend.simulation.primitive_runtime import Command, PrimitiveRuntime
from backend.simulation.rescue_search import Terrain
from backend.simulation.review_geometry import view_angle_deg
from backend.simulation.session import HOST, PORT, simulator
from scripts.run_fleet import anchor, configure, observe, position


def check_bootstrap_spacing(runtime, adapter, candidate, record):
    """Explicitly exercise the bootstrap-only guard inside the live test harness."""
    guard = BootstrapViewpoints(3, 0)
    adapter.bootstrap_viewpoints = guard
    adapter.seed_viewpoints(candidate["candidate_id"])
    sample = adapter.observe
    captured = []

    def counted_sample():
        item = sample()
        captured.append(item)
        return item

    adapter.observe = counted_sample

    def dispatch(action, args=None):
        return runtime.execute(
            Command(
                command_id=uuid4().hex,
                vehicle_id="Drone0",
                candidate_id=candidate["candidate_id"],
                based_on_observation=candidate["inspections"][-1],
                action=action,
                args=args or {},
                limits={"timeout_s": 30, "max_move_m": 8},
            )
        )

    near = dispatch("OBSERVE")
    if near["status"] != "failed" or not near.get("capture_skipped") or captured:
        raise RuntimeError(
            "nearby bootstrap capture was not blocked before camera access"
        )
    record(
        "bootstrap_near_capture_blocked",
        status="passed",
        capture_calls=0,
        capture_rejection=near["capture_rejection"],
    )

    current = adapter.current()
    previous = list(guard.positions.values())
    targets = [
        (current[0] + 7 * math.cos(angle), current[1] + 7 * math.sin(angle), current[2])
        for angle in (i * math.pi / 4 for i in range(8))
    ]

    def separation(target):
        return min(math.dist(target, p["position_ned_m"]) for p in previous)

    target = max(targets, key=separation)
    if separation(target) < guard.min_distance_m + 1:
        raise RuntimeError("no sufficiently separate nearby live test viewpoint")
    moved = dispatch(
        "MOVE_TO_VIEWPOINT", {"ned_m": target, "yaw_deg": 0, "pitch_deg": -74}
    )
    if moved["status"] != "success" or len(captured) != 1:
        raise RuntimeError(
            f"separate bootstrap viewpoint did not capture: {moved.get('reason')}"
        )
    actual = captured[0]["drone_ned_m"]
    if separation(actual) < guard.min_distance_m:
        raise RuntimeError("actual new capture position violated spacing")
    record(
        "bootstrap_separate_capture_allowed",
        status="passed",
        capture_calls=1,
        actual_position_ned_m=actual,
        min_previous_distance_m=separation(actual),
    )

    repeat = dispatch("OBSERVE")
    if (
        repeat["status"] != "failed"
        or not repeat.get("capture_skipped")
        or len(captured) != 1
    ):
        raise RuntimeError("repeated same-position capture bypassed guard")
    record(
        "bootstrap_repeat_capture_blocked",
        status="passed",
        capture_calls=1,
        capture_rejection=repeat["capture_rejection"],
    )
    cleanup = runtime.release_review(
        "Drone0", candidate["candidate_id"], "bootstrap spacing acceptance ended"
    )
    if cleanup["status"] != "success":
        raise RuntimeError("bootstrap spacing test cleanup failed")


def check_bootstrap_orbit(runtime, adapter, candidate, record):
    """Two real arc moves plus a scripted planner exercising complete history."""
    guard = BootstrapViewpoints(10, 20)
    adapter.bootstrap_viewpoints = guard
    adapter.seed_viewpoints(candidate["candidate_id"])
    focus = adapter.observed_focus(candidate["candidate_id"])
    if focus is None:
        raise RuntimeError("live orbit acceptance needs valid observed localization")
    previous = list(guard.positions.values())
    sample = adapter.observe
    captured = []

    def counted_sample():
        item = sample()
        captured.append(item)
        return item

    adapter.observe = counted_sample

    class ScriptedOrbitPlanner:
        name, last_request_bytes = "scripted-orbit-acceptance", 0

        def decide(self, context, images):
            turn = context["turn"]
            if len(context["review_history"]) != turn:
                raise RuntimeError("whole review history missing in real-scene context")
            if turn:
                for entry in context["review_history"]:
                    if not entry["result"].get("orbit_completed"):
                        raise RuntimeError(
                            "preceding orbit failed or was omitted from history"
                        )
                old_frame = context["review_history"][0]["input_context"][
                    "reference_frame"
                ]
                if old_frame not in {i["frame_id"] for i in images}:
                    raise RuntimeError("old image content missing from later decision")
                record(
                    "complete_cycle_context",
                    status="passed",
                    turn=turn,
                    history_steps=len(context["review_history"]),
                    image_count=len(images),
                )
            return Command(
                command_id=context["command_id"],
                vehicle_id="Drone0",
                candidate_id=candidate["candidate_id"],
                based_on_observation=context["reference_frame"],
                action="MOVE_TO_VIEWPOINT" if turn < 2 else "UPDATE_CANDIDATE",
                args={"orbit_delta_deg": 60}
                if turn < 2
                else {
                    "identity": "unresolved",
                    "reason": "geometry acceptance does not label identity",
                },
                limits={"timeout_s": 60, "max_move_m": 120} if turn < 2 else {},
                rationale="Acquire another target-centered sector while retaining the complete review context",
            )

    results = review_loop(
        runtime,
        ScriptedOrbitPlanner(),
        candidate["candidate_id"],
        max_turns=3,
        max_seconds=150,
    )
    if (
        len(results) != 3
        or any(r["status"] != "success" for r in results)
        or len(captured) != 2
    ):
        raise RuntimeError(
            f"live orbit cycle failed: {[(r['status'], r.get('reason')) for r in results]}"
        )
    for i, item in enumerate(captured):
        actual = item["drone_ned_m"]
        distance = min(math.dist(actual, p["position_ned_m"]) for p in previous)
        angle = min(
            view_angle_deg(actual, p["position_ned_m"], focus)
            for p in previous
            if candidate["candidate_id"] in p["candidate_ids"]
        )
        if distance < 10 or angle < 20:
            raise RuntimeError(
                "real orbit capture violated spacing or target-centered angle"
            )
        record(
            "bootstrap_orbit_sector",
            status="passed",
            sector=i + 1,
            orbit_delta_deg=60,
            path_length_m=results[i]["path_length_m"],
            segments=len(results[i]["completed_waypoints_ned_m"]),
            actual_position_ned_m=actual,
            min_previous_distance_m=distance,
            min_previous_view_angle_deg=angle,
        )
        previous.append(
            dict(position_ned_m=actual, candidate_ids=[candidate["candidate_id"]])
        )
    record(
        "bootstrap_orbit_cycle",
        status="passed",
        external_api_calls=0,
        captured_frames=len(captured),
        identity=candidate["identity"],
    )


def run(args):
    reference, _, _ = load_observation(args.observation)
    task, official_start, origin = load_task(
        args.esar, "task_data.json", reference.task_id
    )
    run_id = "acceptance-" + uuid4().hex
    directory = Path("data/primitive-runs") / run_id
    directory.mkdir(parents=True)
    summary = dict(
        schema_version=1,
        run_id=run_id,
        status="running",
        source_observation=reference.frame_id,
        task=task.model_dump(),
        checks=[],
        data_split="validation",
        official_target_access=False,
    )

    def record(check, **details):
        row = dict(check=check, **details)
        summary["checks"].append(row)
        (directory / "acceptance.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(row), flush=True)

    detector = VisDronePersonDetector(
        Path(".external/models/yolo11s-visdrone-person.onnx"),
    )
    try:
        with tempfile.TemporaryDirectory() as temp:
            settings = Path(temp) / "settings.json"
            fleet = {"Drone0": "scout", "Scout2": "scout", "Relay": "relay"}
            spawns = configure(
                args.esar / "settings/settings.json",
                settings,
                reference.drone_position,
                official_start,
                fleet,
            )
            with simulator(args.maps, settings, task) as (client, api):
                terrain = Terrain.read(
                    client, api, capture_basemap(client, api, task, Path("data/maps"))
                )
                offsets = {
                    name: anchor(client, name, spawn) for name, spawn in spawns.items()
                }
                # Only scenario initialization uses pose reset. Every tested move uses flight RPCs.
                targets = {
                    name: (
                        reference.drone_position[0],
                        reference.drone_position[1] + 10 * i,
                        reference.drone_position[2] - 12 * i,
                    )
                    for i, name in enumerate(fleet)
                }
                client.simPause(True)
                for name, target in targets.items():
                    local = [v - o for v, o in zip(target, offsets[name], strict=True)]
                    client.simSetVehiclePose(
                        api.Pose(api.Vector3r(*local), api.to_quaternion(0, 0, 0)),
                        True,
                        vehicle_name=name,
                    )
                    client.enableApiControl(True, vehicle_name=name)
                    if not client.armDisarm(True, vehicle_name=name):
                        raise RuntimeError("arming failed")
                    if fleet[name] == "scout":
                        client.simSetCameraPose(
                            "front_camera",
                            api.Pose(
                                api.Vector3r(0.5, 0, -0.1),
                                api.to_quaternion(math.radians(-74), 0, 0),
                            ),
                            vehicle_name=name,
                        )
                client.simPause(False)
                time.sleep(0.4)
                for name, target in targets.items():
                    client.moveToZAsync(
                        target[2] - offsets[name][2],
                        2,
                        timeout_sec=10,
                        vehicle_name=name,
                    ).get()

                def sample():
                    sensor = api.MultirotorClient(ip=HOST, port=PORT, timeout_value=8)
                    return observe(
                        sensor,
                        api,
                        task,
                        origin,
                        run_id,
                        detector,
                        "Drone0",
                        offsets["Drone0"],
                        retain_weak=True,
                    )

                first = sample()
                if not first.get("detections"):
                    raise RuntimeError(
                        "no real detector candidate at archived observed pose"
                    )
                store = CandidateStore()
                candidates = store.ingest(
                    first["frame_id"], first["detections"], observation=first
                )
                candidate = max(
                    candidates,
                    key=lambda c: max(e["confidence"] for e in c["evidence"]),
                )
                record(
                    "actual_candidate",
                    frame_id=first["frame_id"],
                    candidate_id=candidate["candidate_id"],
                    detections=len(first["detections"]),
                )
                control = api.MultirotorClient(ip=HOST, port=PORT, timeout_value=8)
                adapter = ReviewAdapter(
                    store,
                    sample,
                    client=control,
                    api=api,
                    vehicle="Drone0",
                    offset=offsets["Drone0"],
                    terrain=terrain,
                    detector=detector,
                    active_motion=True,
                    imaging=args.imaging,
                    collision_stamp=client.simGetCollisionInfo(
                        vehicle_name="Drone0"
                    ).time_stamp,
                )
                runtime = PrimitiveRuntime(directory / "Drone0", adapter)
                if args.api:
                    results = review_loop(
                        runtime,
                        primitive_provider("deepseek"),
                        candidate["candidate_id"],
                        max_turns=args.api_turns,
                        max_seconds=120,
                    )
                    actions = [
                        runtime.commands.get(r["command_id"], {}).get(
                            "action", "MODEL_DECISION_REJECTED"
                        )
                        for r in results
                    ]
                    record(
                        "DeepSeek_single_hit_review",
                        actions=actions,
                        statuses=[r["status"] for r in results],
                        state=runtime.states["Drone0"],
                        identity=candidate["identity"],
                    )
                    if not any(
                        a in actions
                        for a in (
                            "OBSERVE",
                            "AIM_CAMERA",
                            "MOVE_TO_VIEWPOINT",
                            "SCAN_LOCAL_REGION",
                        )
                    ):
                        raise RuntimeError(
                            "single-hit VLM review did not acquire new physical evidence"
                        )
                    if runtime.states["Drone0"] != "SEARCHING" or any(
                        r["status"] != "success" for r in results
                    ):
                        raise RuntimeError("single-hit VLM loop failed")

                def execute(action, arguments=None, limits=None):
                    frame = candidate.get("inspections", [first["frame_id"]])[-1]
                    result = runtime.execute(
                        Command(
                            command_id=uuid4().hex,
                            vehicle_id="Drone0",
                            candidate_id=candidate["candidate_id"],
                            based_on_observation=frame,
                            action=action,
                            args=arguments or {},
                            limits=limits or {},
                        )
                    )
                    record(
                        action,
                        status=result["status"],
                        reason=result["reason"],
                        frame_ids=[
                            o["frame_id"] for o in result.get("observations", [])
                        ],
                    )
                    if result["status"] != "success":
                        raise RuntimeError(f"{action}: {result['reason']}")
                    return result

                # Scout2 moves independently while Drone0 owns review; Relay keeps its hold target.
                other = api.MultirotorClient(ip=HOST, port=PORT, timeout_value=15)
                before_other = position(other, "Scout2", offsets["Scout2"])
                target_other = (before_other[0] + 8, before_other[1], before_other[2])
                local_other = [
                    v - o for v, o in zip(target_other, offsets["Scout2"], strict=True)
                ]
                with ThreadPoolExecutor(max_workers=1) as pool:
                    flight = pool.submit(
                        lambda: other.moveToPositionAsync(
                            *local_other, 2, timeout_sec=12, vehicle_name="Scout2"
                        ).get()
                    )
                    execute("OBSERVE", {"count": 2})
                    flight.result()
                other_delta = math.dist(
                    before_other, position(other, "Scout2", offsets["Scout2"])
                )
                if other_delta < 5:
                    raise RuntimeError("other scout did not continue during review")
                record("other_scout_continued", displacement_m=other_delta)
                execute("REQUEST_EVIDENCE")
                box = candidate["evidence"][-1]["bbox"]
                frame, rgb, _ = load_observation(
                    Path("data/observations")
                    / candidate.get("inspections", [first["frame_id"]])[-1]
                    / "observation.json"
                )
                # Recheck a valid original-image region; does not count as another physical frame.
                roi = [
                    max(0, int(box[0]) - 8),
                    max(0, int(box[1]) - 8),
                    min(rgb.width, math.ceil(box[2]) + 8),
                    min(rgb.height, math.ceil(box[3]) + 8),
                ]
                execute("RECHECK_REGION", {"roi": roi})
                execute("AIM_CAMERA", {"yaw_deg": 8, "pitch_deg": -74})
                execute(
                    "SCAN_LOCAL_REGION",
                    {"yaw_offsets_deg": [-8, 0, 8], "pitch_deg": -74},
                )
                execute(
                    "MOVE_TO_VIEWPOINT",
                    {
                        "offset_forward_right_up_m": [0, 3, 0],
                        "yaw_deg": 0,
                        "pitch_deg": -74,
                    },
                    {"timeout_s": 30, "max_move_m": 5},
                )
                if args.imaging:
                    previous = candidate["inspections"][-1]
                    result = execute("SET_IMAGING", {"fov_deg": 80})
                    new_frame = result["observations"][-1]["frame_id"]
                    a, _, ad = load_observation(
                        Path("data/observations") / previous / "observation.json"
                    )
                    b, _, bd = load_observation(
                        Path("data/observations") / new_frame / "observation.json"
                    )
                    record("FOV_geometry", **compare_static_depth(a, ad, b, bd))
                else:
                    record("SET_IMAGING", status="disabled_pending_geometry_validation")
                execute(
                    "UPDATE_CANDIDATE",
                    {
                        "identity": "unresolved",
                        "reason": "acceptance does not supply ground truth",
                    },
                )
                # An unresolved acceptance candidate must not pass the terminal exit gate.
                rejected_resume = runtime.execute(
                    Command(
                        command_id=uuid4().hex,
                        vehicle_id="Drone0",
                        candidate_id=candidate["candidate_id"],
                        based_on_observation=candidate["inspections"][-1],
                        action="RESUME_SEARCH",
                    )
                )
                if (
                    rejected_resume["status"] != "failed"
                    or "requires a completed review" not in rejected_resume["reason"]
                ):
                    raise RuntimeError(
                        "unresolved candidate passed the RESUME_SEARCH gate"
                    )
                record(
                    "unresolved_resume_rejected",
                    status="passed",
                    reason=rejected_resume["reason"],
                )
                cleanup = runtime.release_review(
                    "Drone0",
                    candidate["candidate_id"],
                    "acceptance finished with unresolved identity",
                )
                if cleanup["status"] != "success":
                    raise RuntimeError("incomplete review cleanup failed")
                record(
                    "incomplete_review_cleanup",
                    status="success",
                    resume_search_executed=False,
                )
                record("candidate_snapshot", candidates=store.results(origin))
                if args.check_bootstrap_spacing:
                    check_bootstrap_spacing(runtime, adapter, candidate, record)
                if args.check_bootstrap_orbit:
                    check_bootstrap_orbit(runtime, adapter, candidate, record)
                summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        (directory / "acceptance.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(str(directory / "acceptance.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--esar", type=Path, default=Path(".external/ESAR-pinned"))
    parser.add_argument("--maps", type=Path, default=Path(".external/ESARMaps_win"))
    parser.add_argument("--api", action="store_true")
    parser.add_argument("--api-turns", type=int, choices=range(2, 7), default=4)
    parser.add_argument("--imaging", action="store_true")
    parser.add_argument(
        "--check-bootstrap-spacing",
        action="store_true",
        help="Also exercise bootstrap position rejection and a separate real capture",
    )
    parser.add_argument(
        "--check-bootstrap-orbit",
        action="store_true",
        help="Exercise two real target orbit sectors and full-cycle history without external API calls",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
