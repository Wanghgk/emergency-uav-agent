"""Single-person, daylight bootstrap starting at a real first-detection checkpoint."""

import argparse
import json
import math
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from backend.brain.bootstrap_memory import BootstrapMemory
from backend.brain.primitive_planning import primitive_provider, review_loop
from backend.cerebellum.active_primitives import ActiveReviewAdapter
from backend.cerebellum.primitives import ReviewAdapter
from backend.cerebellum.visdrone import VisDronePersonDetector
from backend.simulation.basemap import capture_basemap
from backend.simulation.bootstrap_observer import observer_settings
from backend.simulation.bootstrap_viewpoints import BootstrapViewpoints
from backend.simulation.candidates import CandidateStore
from backend.simulation.esar_adapter import load_task
from backend.simulation.map_sampling import (
    SceneStateError,
    move_overview,
    prepare_atlas,
    select_region,
)
from backend.simulation.mission_manifest import write_manifest
from backend.simulation.nearfield import (
    checkpoint_candidates,
    choose_person_position,
    intended_detection,
    load_scene,
    place_person,
    remove_official_people,
    restore_view,
    write_checkpoint,
)
from backend.simulation.observation_collector import load_observation, vector
from backend.simulation.person_visibility import (
    detection_covers_body,
    person_mask,
    visible_body,
)
from backend.simulation.primitive_runtime import PrimitiveRuntime, ResetRequested
from backend.simulation.rescue_search import Terrain
from backend.simulation.session import simulator
from scripts.run_fleet import anchor, configure, observe


def initialize(client, api, args, task, scene, terrain, offset, sample):
    args.visibility_checks = []
    if getattr(args, "restore_checkpoint", False) and not args.checkpoint.is_file():
        raise ValueError(
            "RESET checkpoint missing; refusing to create a different episode"
        )
    checkpoint = (
        json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if args.checkpoint.exists()
        else None
    )
    fingerprint = scene.fingerprint(task.map_name)
    if checkpoint and (
        checkpoint.get("schema_version") != 1
        or checkpoint.get("scene_fingerprint") != fingerprint
    ):
        raise ValueError(
            "nearfield checkpoint configuration changed; use a new session"
        )
    removed = remove_official_people(client)
    previous_path = getattr(args, "previous_checkpoint", None)
    previous = (
        json.loads(previous_path.read_text(encoding="utf-8"))
        if previous_path and previous_path.is_file()
        else None
    )
    person = (
        tuple(checkpoint["private_person"]["position_ned_m"])
        if checkpoint
        else choose_person_position(
            scene,
            terrain,
            previous=(
                previous["private_person"]["position_ned_m"] if previous else None
            ),
        )
    )
    person_yaw = checkpoint["private_person"]["yaw_deg"] if checkpoint else 0
    name, actual_person = place_person(client, api, scene, person, person_yaw)
    time.sleep(0.3)
    if checkpoint:
        views = [
            (
                checkpoint["drone_position_ned_m"],
                checkpoint["camera_yaw_deg"],
                checkpoint["camera_pitch_deg"],
            )
        ]
    else:
        views = checkpoint_candidates(scene, person, terrain)
    for position, yaw, pitch in views:
        restore_view(
            client,
            api,
            offset,
            position,
            yaw,
            pitch,
            scene.fov_deg,
            checkpoint.get("drone_orientation_xyzw") if checkpoint else None,
            camera_mount=scene.camera_mount_ned_m,
        )
        for _ in range(3 if checkpoint else 1):
            visibility = None
            mask = None
            if scene.full_map:
                client.simPause(True)
                try:
                    mask = person_mask(client, api, name, scene.person_asset)
                    visibility = visible_body(mask)
                    item = sample()
                    args.visibility_checks.append(
                        dict(frame_id=item["frame_id"], **visibility)
                    )
                finally:
                    client.simPause(False)
                if not visibility["passed"]:
                    continue
                dimensions = item["camera_intrinsics"]
                if mask.shape != (dimensions["height"], dimensions["width"]):
                    raise ValueError("person visibility mask is not registered to RGB")
            else:
                item = sample()
            detection = intended_detection(
                item,
                person,
                min_confidence=0.4,
                require_pose=False,  # Current detector supplies boxes, not keypoints.
            )
            if detection is None:
                continue
            if mask is not None and not detection_covers_body(mask, detection["bbox"]):
                continue
            frame, _, _ = load_observation(
                Path("data/observations") / item["frame_id"] / "observation.json"
            )
            error = math.dist(frame.drone_position, position)
            if error > 1.5:
                raise RuntimeError(
                    "first-detection checkpoint aircraft pose readback failed"
                )
            if client.simListSceneObjects(".*[Ss]urvivor.*"):
                raise RuntimeError(
                    "original scenario people reappeared after vehicle reset"
                )
            restored_person = vector(client.simGetObjectPose(name).position)
            if (
                not all(map(math.isfinite, restored_person))
                or math.dist(restored_person, person) > 0.25
            ):
                raise RuntimeError(
                    "synthetic person changed while restoring the checkpoint"
                )
            if not checkpoint:
                checkpoint = dict(
                    schema_version=1,
                    scene_fingerprint=fingerprint,
                    map_id=task.map_name,
                    time_of_day=1200,
                    weather_id=0,
                    private_person=dict(
                        asset=scene.person_asset,
                        position_ned_m=actual_person,
                        yaw_deg=person_yaw,
                    ),
                    drone_position_ned_m=frame.drone_position,
                    drone_orientation_xyzw=frame.drone_orientation,
                    camera_yaw_deg=yaw,
                    camera_pitch_deg=pitch,
                    fov_deg=scene.fov_deg,
                    first_source_frame=item["frame_id"],
                    scene_setup=scene.model_dump(mode="json"),
                    base_scene_fingerprint=getattr(
                        args, "base_scene_fingerprint", None
                    ),
                    private_visibility=visibility,
                )
                write_checkpoint(args.checkpoint, checkpoint)
                restored = False
            else:
                restored = True
            return (
                item,
                detection,
                dict(
                    restored=restored,
                    position_error_m=math.dist(
                        frame.drone_position, checkpoint["drone_position_ned_m"]
                    ),
                    removed_official_people=removed,
                    person_actor=name,
                    first_observation=item["frame_id"],
                    visible_person_pixels=visibility["pixels"] if visibility else None,
                    visible_person_height_px=visibility["height_px"]
                    if visibility
                    else None,
                ),
            )
    raise RuntimeError(
        "no valid first person detection at the nearfield initial viewpoint; no model called"
    )


def public_review_context(alarm):
    return dict(
        mode="nearfield_first_detection",
        daylight=True,
        coarse_area={
            k: alarm[k] for k in ("north", "east", "half_width", "expected_people")
        },
        instructions="Start with pending identity at a first actual detection. Diagnose edge-of-frame, lost bearing, "
        "occlusion, target scale or insufficient independent evidence from actual images. Select the applicable "
        "camera/scan/FOV/translation/altitude/orbit action, with no default action preference. "
        "Diagnostic views may find the target again but do not count as independent confirmation. "
        "Coarse observed positions may guide pointing, never a reliable orbit center. "
        "Do not assume the candidate is human from this setup description.",
    )


def run(args, *, scene_host=None):
    if not args.prepare_only and args.bootstrap_memory is None:
        raise ValueError(
            "nearfield execution is exploration-only and requires bootstrap working memory"
        )
    task, _, origin = load_task(args.esar, "task_data.json", args.task_id)
    scene = load_scene(args.scene_config, task.map_name)
    args.base_scene_fingerprint = scene.fingerprint(task.map_name)
    task = task.model_copy(
        update=dict(
            prompt="Verify a visually observed candidate in a small daytime search area. Acquire independent evidence before concluding identity.",
            weather_id=0,
        )
    )
    run_id = args.run_id or uuid4().hex
    report_path = Path("data/missions") / (run_id + ".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        run_id=run_id,
        profile="nearfield-bootstrap",
        evaluation_protocol="synthetic_single_person",
        data_split="exploration",
        case_group=args.case_group,
        primitive_version=getattr(args, "primitive_version", 2),
        task=task.model_dump(),
        status="starting",
        phase="starting_scene",
        private_checkpoint_ref=str(args.checkpoint),
        alarm=dict(
            north=scene.center_ned_m[0],
            east=scene.center_ned_m[1],
            half_width=scene.area_half_width_m,
            expected_people=1,
            source="synthetic_coarse_setup_region",
        ),
        fleet={"Drone0": "scout"},
        events=[],
    )

    def event(kind, **details):
        report["events"].append(
            dict(type=kind, timestamp=datetime.now(UTC).isoformat(), **details)
        )
        write_manifest(report_path, report)
        print(json.dumps(dict(type=kind, **details)), flush=True)

    event("nearfield_start", time_of_day=1200)
    detector = (
        scene_host.detector
        if scene_host and scene_host.detector
        else VisDronePersonDetector(
            Path(".external/models/yolo11s-visdrone-person.onnx"),
        )
    )
    if scene_host:
        scene_host.detector = detector
    report.update(detector=detector.model_name, detector_version=detector.model_version)
    try:
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.json"
            spawns = configure(
                args.esar / "settings/settings.json",
                settings,
                scene.center_ned_m,
                scene.center_ned_m,
                {"Drone0": "scout"},
            )
            config = json.loads(settings.read_text(encoding="utf-8"))
            for capture_setting in config["Vehicles"]["Drone0"]["Cameras"][
                "front_camera"
            ]["CaptureSettings"]:
                capture_setting["FOV_Degrees"] = scene.fov_deg
            overview = config["ExternalCameras"]["terrain_overview"]
            for entry in overview["CaptureSettings"]:
                entry.update(Width=512, Height=512, OrthoWidth=180)
            if scene.full_map:
                config["Vehicles"]["Drone0"]["Cameras"]["front_camera"][
                    "CaptureSettings"
                ].append(
                    dict(ImageType=5, Width=640, Height=640, FOV_Degrees=scene.fov_deg)
                )
                config["OriginGeopoint"] = dict(
                    Latitude=47.641468, Longitude=-122.140165, Altitude=122
                )
                config["ExternalCameras"]["bootstrap_atlas"] = dict(
                    X=0,
                    Y=0,
                    Z=-2000,
                    Pitch=-90,
                    Roll=0,
                    Yaw=0,
                    CaptureSettings=[
                        dict(
                            ImageType=i,
                            Width=1024 if i == 0 else 256,
                            Height=1024 if i == 0 else 256,
                            ProjectionMode="orthographic",
                            OrthoWidth=scene.atlas_width_m,
                        )
                        for i in (0, 1, 5)
                    ],
                )
                config["ExternalCameras"]["bootstrap_placement"] = dict(
                    X=0,
                    Y=0,
                    Z=-500,
                    Pitch=-90,
                    Roll=0,
                    Yaw=0,
                    CaptureSettings=[
                        dict(
                            ImageType=i,
                            Width=256,
                            Height=256,
                            ProjectionMode="orthographic",
                            OrthoWidth=64,
                        )
                        for i in (1,)
                    ],
                )
            if getattr(args, "observer", False):
                config["ExternalCameras"]["bootstrap_observer"] = observer_settings(
                    scene.center_ned_m
                )
            settings.write_text(json.dumps(config), encoding="utf-8")
            scene_context = (
                scene_host.acquire(args.maps, settings, task)
                if scene_host
                else simulator(args.maps, settings, task)
            )
            with scene_context as (client, api):
                offset = anchor(client, "Drone0", spawns["Drone0"])
                report["phase"] = "sampling"
                event(
                    "scene_ready",
                    reused=bool(scene_host and scene_host.reused),
                    instance_id=scene_host.instance_id if scene_host else None,
                )
                if getattr(args, "observer", False):
                    event("observer_ready", offset_ned_m=list(offset))
                if scene.full_map:
                    if scene_host:
                        # Populate even when the first execution is a RESET: a
                        # later new episode still needs the original map atlas.
                        prepare_atlas(
                            client, api, origin, scene.strata, scene_host.sampling_atlas
                        )
                    saved = (
                        json.loads(args.checkpoint.read_text(encoding="utf-8"))
                        if args.checkpoint.is_file()
                        else None
                    )
                    if saved:
                        if (
                            saved.get("base_scene_fingerprint")
                            != args.base_scene_fingerprint
                        ):
                            raise ValueError(
                                "full-map checkpoint configuration changed; use a new session"
                            )
                        scene = type(scene).model_validate(saved["scene_setup"])
                    else:
                        previous_path = getattr(args, "previous_checkpoint", None)
                        previous_state = (
                            json.loads(previous_path.read_text(encoding="utf-8"))
                            if previous_path and previous_path.is_file()
                            else {}
                        )
                        previous_person = previous_state.get("private_person", {}).get(
                            "position_ned_m"
                        )
                        stratum, location, sampling = select_region(
                            client,
                            api,
                            origin,
                            scene.strata,
                            previous=previous_person,
                            desired=getattr(args, "sampling_stratum", None),
                            atlas_cache=scene_host.sampling_atlas
                            if scene_host
                            else None,
                        )
                        down = sampling.pop("ground_down_m")
                        scene = scene.model_copy(
                            update=dict(
                                center_ned_m=(
                                    round(location[0] / 60) * 60,
                                    round(location[1] / 60) * 60,
                                    down,
                                ),
                                fixed_person_ned_m=(*location[:2], down),
                                environment_stratum=stratum,
                                initial_bearings=tuple(
                                    (sampling.get("visibility_precheck") or {}).get(
                                        "bearings", scene.initial_bearings
                                    )
                                ),
                            )
                        )
                        report["private_sampling"] = dict(
                            **sampling,
                            stratum=stratum,
                            site_ned_m=list(location),
                            ground_down_m=down,
                        )
                        report["sampling_stratum"] = stratum
                        report["sampling_method"] = "full_map_stratified"
                    report["alarm"].update(
                        north=scene.center_ned_m[0], east=scene.center_ned_m[1]
                    )
                    report["sampling_stratum"] = scene.environment_stratum
                    move_overview(
                        client,
                        api,
                        (*scene.center_ned_m[:2], scene.center_ned_m[2] - 400),
                    )
                terrain = Terrain.read(
                    client,
                    api,
                    capture_basemap(
                        client,
                        api,
                        task,
                        args.checkpoint.parent / "terrain",
                        width_m=180,
                        resolution=512,
                    ),
                )

                def sample():
                    item = observe(
                        client,
                        api,
                        task,
                        origin,
                        run_id,
                        detector,
                        "Drone0",
                        offset,
                        retain_weak=True,
                    )
                    event("observation", **item)
                    return item

                report["phase"] = "acquiring_first_detection"
                event("first_detection_started")
                first, detection, ready = initialize(
                    client, api, args, task, scene, terrain, offset, sample
                )
                store = CandidateStore()
                candidates = store.ingest(
                    first["frame_id"], first["detections"], observation=first
                )
                candidate = next(
                    c
                    for c in candidates
                    if any(
                        tuple(e["bbox"]) == tuple(detection["bbox"])
                        for e in c["evidence"]
                    )
                )
                report["initialization"] = ready
                report["status"] = "running"
                report["phase"] = "reviewing"
                event(
                    "fleet_ready",
                    vehicles={"Drone0": first["drone_ned_m"]},
                    initialization="first_actual_detection",
                    checkpoint_restored=ready["restored"],
                    position_error_m=ready["position_error_m"],
                    candidate_id=candidate["candidate_id"],
                )
                if args.prepare_only:
                    report["status"] = "prepared"
                    report["phase"] = "prepared"
                    report["people_results"] = store.results(origin)
                    event(
                        "nearfield_prepared",
                        checkpoint=str(args.checkpoint),
                        restored=ready["restored"],
                        api_calls=0,
                    )
                    return report
                adapter_class = (
                    ActiveReviewAdapter
                    if getattr(args, "primitive_version", 2) == 2
                    else ReviewAdapter
                )
                adapter = adapter_class(
                    store,
                    sample,
                    client=client,
                    api=api,
                    vehicle="Drone0",
                    offset=offset,
                    terrain=terrain,
                    detector=detector,
                    active_motion=True,
                    imaging=args.primitive_imaging,
                    allow_reset=True,
                    camera_mount=scene.camera_mount_ned_m,
                    bootstrap_viewpoints=BootstrapViewpoints(
                        args.bootstrap_viewpoint_distance, args.bootstrap_view_angle
                    ),
                    collision_stamp=client.simGetCollisionInfo(
                        vehicle_name="Drone0"
                    ).time_stamp,
                )
                runtime = PrimitiveRuntime(
                    Path("data/primitive-runs") / run_id / "Drone0", adapter
                )
                try:
                    results = review_loop(
                        runtime,
                        primitive_provider(args.primitive_review),
                        candidate["candidate_id"],
                        max_turns=args.review_turns,
                        max_seconds=args.review_seconds,
                        bootstrap_memory=BootstrapMemory(args.bootstrap_memory),
                        case_group=args.case_group,
                        scenario_context=public_review_context(report["alarm"]),
                    )
                    resumed = next(
                        (
                            r
                            for r in reversed(results)
                            if r["status"] == "success"
                            and runtime.commands[r["command_id"]]["action"]
                            == "RESUME_SEARCH"
                        ),
                        None,
                    )
                    status = "review_completed" if resumed else "review_incomplete"
                    report.update(
                        status=status,
                        phase=status,
                        bootstrap_outcome=dict(
                            status=status,
                            candidate_id=candidate["candidate_id"],
                            identity=candidate["identity"],
                            command_id=resumed["command_id"] if resumed else None,
                            independently_verified=False,
                            reason=runtime.last_review_exit["reason"]
                            if not resumed
                            else "identity_resolved",
                            review_exit=runtime.last_review_exit,
                        ),
                    )
                    event("primitive_bootstrap_ended", **report["bootstrap_outcome"])
                except ResetRequested as exc:
                    report.update(
                        status="reset_requested",
                        phase="reset_requested",
                        reset_request=dict(
                            command_id=str(exc), scope="first_detection_checkpoint"
                        ),
                    )
                    event("primitive_reset_requested", **report["reset_request"])
                except (RuntimeError, ValueError, OSError) as exc:
                    report.update(
                        status="review_incomplete",
                        phase="review_incomplete",
                        bootstrap_outcome=dict(
                            status="review_incomplete",
                            reason=str(exc),
                            independently_verified=False,
                        ),
                    )
                    event("primitive_review_error", reason=str(exc))
                finally:
                    client.cancelLastTask(vehicle_name="Drone0")
                    client.hoverAsync(vehicle_name="Drone0")
                    report["people_results"] = store.results(origin)
                    event("primitive_summary", people_results=report["people_results"])
        return report
    except Exception as exc:
        failed_phase = report["phase"]
        report["status"] = "failed"
        report["phase"] = "failed"
        report["private_visibility_checks"] = getattr(args, "visibility_checks", [])
        if isinstance(exc, SceneStateError):
            report["retryable_scene_failure"] = True
        elif (
            scene.full_map
            and not getattr(args, "restore_checkpoint", False)
            and failed_phase in {"sampling", "acquiring_first_detection"}
            and isinstance(exc, (RuntimeError, ValueError))
        ):
            report["retryable_sampling_failure"] = True
            report["sampling_failure_reason"] = str(exc)
        event("error", reason=str(exc))
        raise


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--primitive-version", type=int, choices=[1, 2], default=2)
    parser.add_argument("--run-id")
    parser.add_argument("--case-group", required=True)
    parser.add_argument(
        "--scene-config",
        type=Path,
        default=Path("configs/primitive-nearfield-scenes.json"),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--restore-checkpoint",
        action="store_true",
        help="RESET: require the current episode checkpoint to exist",
    )
    parser.add_argument(
        "--previous-checkpoint",
        type=Path,
        help="Private previous episode checkpoint; new placement must differ",
    )
    parser.add_argument("--bootstrap-memory", type=Path)
    parser.add_argument(
        "--primitive-review",
        choices=["fixed", "vlm", "deepseek", "openrouter"],
        default="deepseek",
    )
    parser.add_argument(
        "--review-turns",
        type=int,
        default=0,
        help="0 disables action-count limit; time/API/image budgets still apply",
    )
    parser.add_argument("--review-seconds", type=float, default=240)
    parser.add_argument("--bootstrap-viewpoint-distance", type=float, default=10)
    parser.add_argument("--bootstrap-view-angle", type=float, default=20)
    parser.add_argument("--primitive-imaging", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--sampling-stratum",
        choices=["forest", "open", "rough"],
        help="Initializer-only environment stratum override",
    )
    parser.add_argument(
        "--observer",
        action="store_true",
        help="Enable independent UE spectator camera for web monitoring",
    )
    parser.add_argument("--esar", type=Path, default=Path(".external/ESAR-pinned"))
    parser.add_argument("--maps", type=Path, default=Path(".external/ESARMaps_win"))
    return parser


def main():
    run(argument_parser().parse_args())


if __name__ == "__main__":
    main()
